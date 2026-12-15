"""End-to-end SHUTrack v3 model: shared encoders + HCE + RSC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from shutrack.models.encoders import (
    AppearanceEncoder,
    EvidenceEncoder,
)
from shutrack.models.query_controller import QueryHCE, QueryRSC
from shutrack.training.defaults import MAINLINE_APPEARANCE_PROJ_DIM, MAINLINE_ARCHITECTURE_VARIANT
from shutrack.schema import (
    ARCHITECTURE_NAME,
    ARCHITECTURE_VERSION,
    COMPETITION_DIM,
    CONTEXT_SIZE,
    EVIDENCE_DIM,
    EVIDENCE_MOTION_INDICES,
    HISTORY_SIZE,
)


QUERY_SWITCHES = ("shared_gate", "cross_modal_masking", "mask_history", "identity_modulation")


@dataclass(frozen=True)
class ShutrackV2Config:
    reid_dim: int
    d_model: int = 128
    n_heads: int = 4
    hce_layers: int = 2
    ff_dim: int = 256
    dropout: float = 0.0
    appearance_proj_dim: int = MAINLINE_APPEARANCE_PROJ_DIM
    context_size: int = CONTEXT_SIZE
    competition_enabled: bool = True
    appearance_match_input: bool = False
    architecture_variant: str = MAINLINE_ARCHITECTURE_VARIANT

    # Ablation switches (2026-12-06 MOT17 seven-sequence study).
    shared_gate: bool = False          # one averaged gate value drives both branches
    cross_modal_masking: bool = False  # each query sees only its own current modality
    mask_history: bool = False         # hide the five real history events (null token only)
    identity_modulation: bool = False  # competition FiLM stays at identity

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShutrackV2Model(nn.Module):
    """HCE builds historical contexts; RSC produces the two gates."""

    def __init__(self, config: ShutrackV2Config) -> None:
        super().__init__()
        if int(config.context_size) != CONTEXT_SIZE:
            raise ValueError(
                f"SHUTrack requires context_size={CONTEXT_SIZE}, got "
                f"{config.context_size}"
            )
        if config.architecture_variant != MAINLINE_ARCHITECTURE_VARIANT:
            raise ValueError(f"Unsupported SHUTrack architecture_variant: {config.architecture_variant!r}")
        if config.appearance_match_input:
            raise ValueError("query_film_bilinear does not support appearance_match_input")
        self.config = config
        self.evidence_encoder = EvidenceEncoder(
            d_model=config.d_model, ff_dim=config.ff_dim
        )
        self.appearance_encoder = AppearanceEncoder(
            config.reid_dim,
            proj_dim=config.appearance_proj_dim,
            d_model=config.d_model,
            ff_dim=config.ff_dim,
        )
        self.event_fusion = nn.Sequential(
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.hce = QueryHCE(
            d_model=config.d_model, n_heads=config.n_heads,
            n_layers=config.hce_layers, ff_dim=config.ff_dim, dropout=config.dropout,
        )
        self.rsc = QueryRSC(
            d_model=config.d_model, competition_enabled=config.competition_enabled,
            shared_gate=config.shared_gate, identity_modulation=config.identity_modulation,
        )

    @property
    def architecture_name(self) -> str:
        return ARCHITECTURE_NAME

    @property
    def architecture_version(self) -> str:
        return ARCHITECTURE_VERSION

    @property
    def reid_dim(self) -> int:
        return int(self.config.reid_dim)

    @property
    def competition_enabled(self) -> bool:
        return bool(self.config.competition_enabled)

    def forward(
        self,
        history_evidence: torch.Tensor,
        history_track: torch.Tensor,
        history_detection: torch.Tensor,
        history_mask: torch.Tensor,
        history_has_detection: torch.Tensor,
        current_evidence: torch.Tensor,
        current_track: torch.Tensor,
        current_detection: torch.Tensor,
        current_competition: torch.Tensor,
        current_has_detection: torch.Tensor,
        history_reset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch_size = history_evidence.shape[0]
        expected = {
            "history_evidence": (batch_size, HISTORY_SIZE, EVIDENCE_DIM),
            "history_track": (batch_size, HISTORY_SIZE, self.reid_dim),
            "history_detection": (batch_size, HISTORY_SIZE, self.reid_dim),
            "history_mask": (batch_size, HISTORY_SIZE),
            "history_has_detection": (batch_size, HISTORY_SIZE),
            "current_evidence": (batch_size, EVIDENCE_DIM),
            "current_track": (batch_size, self.reid_dim),
            "current_detection": (batch_size, self.reid_dim),
            "current_competition": (batch_size, COMPETITION_DIM),
        }
        given = {
            "history_evidence": history_evidence,
            "history_track": history_track,
            "history_detection": history_detection,
            "history_mask": history_mask,
            "history_has_detection": history_has_detection,
            "current_evidence": current_evidence,
            "current_track": current_track,
            "current_detection": current_detection,
            "current_competition": current_competition,
        }
        for name, shape in expected.items():
            if tuple(given[name].shape) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {tuple(given[name].shape)}"
                )
        if current_has_detection.numel() != batch_size:
            raise ValueError(
                "current_has_detection must contain one flag per sample"
            )
        if self.config.mask_history:
            # QueryHCE always retains the null token.
            history_mask = torch.ones_like(history_mask)
        history_appearance = self.appearance_encoder(
            history_track.reshape(-1, self.reid_dim),
            history_detection.reshape(-1, self.reid_dim),
            history_has_detection.reshape(-1),
        ).reshape(batch_size, HISTORY_SIZE, self.config.d_model)
        history_events = self.event_fusion(torch.cat([
            self.evidence_encoder(history_evidence), history_appearance,
        ], dim=-1))
        current_appearance = self.appearance_encoder(
            current_track, current_detection, current_has_detection.reshape(-1).bool(),
        )
        # A missing current detection must not contribute appearance content.
        current_appearance = current_appearance.masked_fill(
            ~current_has_detection.reshape(-1, 1).bool(), 0.0,
        )
        if self.config.cross_modal_masking:
            # Each query sees only its own current modality. The appearance
            # query keeps the shared metadata evidence dims (confidence,
            # observation gap, has-detection) and masks the motion clues; the
            # motion query keeps the full evidence and masks the appearance
            # encoding. History, competition and both gate heads are shared.
            motion_evidence = self.evidence_encoder(current_evidence)
            shared_evidence = current_evidence.clone()
            shared_evidence[:, EVIDENCE_MOTION_INDICES] = 0.0
            shared_evidence = self.evidence_encoder(shared_evidence)
            motion_event = self.event_fusion(torch.cat(
                [motion_evidence, torch.zeros_like(current_appearance)], dim=-1))
            appearance_event = self.event_fusion(torch.cat(
                [shared_evidence, current_appearance], dim=-1))
            queries = self.rsc.make_queries_split(
                motion_event, appearance_event, current_competition,
            )
        else:
            current_event = self.event_fusion(torch.cat([
                self.evidence_encoder(current_evidence), current_appearance,
            ], dim=-1))
            queries = self.rsc.make_queries(current_event, current_competition)
        readouts = self.hce(history_events, history_mask, queries, history_reset)
        return self.rsc(queries, readouts)

    def parameter_report(self) -> dict[str, int]:
        counts = {
            "total": sum(p.numel() for p in self.parameters()),
            "hce": sum(p.numel() for p in self.hce.parameters()),
            "rsc": sum(p.numel() for p in self.rsc.parameters()),
            "evidence_encoder": sum(
                p.numel() for p in self.evidence_encoder.parameters()
            ),
            "appearance_encoder": sum(
                p.numel() for p in self.appearance_encoder.parameters()
            ),
        }
        counts["event_fusion"] = sum(p.numel() for p in self.event_fusion.parameters())
        counts["competition_encoder"] = 0
        counts["encoders"] = counts["evidence_encoder"] + counts["appearance_encoder"]
        return {key: int(value) for key, value in counts.items()}

    def contract(self) -> dict[str, Any]:
        return {
            "architecture": ARCHITECTURE_NAME,
            "architecture_version": ARCHITECTURE_VERSION,
            "model_config": self.config.as_dict(),
            "competition_enabled": self.competition_enabled,
            "parameter_counts": self.parameter_report(),
        }


__all__ = [
    "ShutrackV2Config",
    "ShutrackV2Model",
]
