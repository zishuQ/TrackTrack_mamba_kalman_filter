"""Functional checks for the 2026-12-06 MOT17 ablation switches."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from shutrack.models.shutrack import ShutrackV2Config, ShutrackV2Model  # noqa: E402
from shutrack.training.checkpoint import load_init_weights, model_from_config  # noqa: E402
from shutrack.training.loss import motion_endpoint_bce_loss  # noqa: E402


def _model(**flags):
    return ShutrackV2Model(ShutrackV2Config(
        reid_dim=8, d_model=32, n_heads=4, hce_layers=1, ff_dim=64,
        appearance_proj_dim=16, architecture_variant="query_film_bilinear",
        **flags,
    ))


def _inputs(seed=0, batch=4):
    generator = torch.Generator().manual_seed(seed)
    return {
        "history_evidence": torch.randn(batch, 5, 13, generator=generator),
        "history_track": torch.randn(batch, 5, 8, generator=generator),
        "history_detection": torch.randn(batch, 5, 8, generator=generator),
        "history_mask": torch.zeros(batch, 5, dtype=torch.bool),
        "history_has_detection": torch.ones(batch, 5),
        "current_evidence": torch.randn(batch, 13, generator=generator),
        "current_track": torch.randn(batch, 8, generator=generator),
        "current_detection": torch.randn(batch, 8, generator=generator),
        "current_competition": torch.randn(batch, 3, generator=generator),
        "current_has_detection": torch.ones(batch),
    }


def test_shared_gate_outputs_one_averaged_value_per_sample():
    model = _model(shared_gate=True).eval()
    with torch.no_grad():
        out = model(**_inputs())
    assert torch.equal(out["gate_logits"][:, 0], out["gate_logits"][:, 1])
    assert torch.equal(out["gates"][:, 0], out["gates"][:, 1])


def test_identity_modulation_ignores_competition_input():
    identity_model = _model(identity_modulation=True).eval()
    with torch.no_grad():
        for modulation in identity_model.rsc.modulations:
            modulation.weight.normal_()
    inputs_a = _inputs(batch=2)
    inputs_b = {**inputs_a, "current_competition": torch.zeros(2, 3)}
    with torch.no_grad():
        out_a = identity_model(**inputs_a)["gate_logits"]
        out_b = identity_model(**inputs_b)["gate_logits"]
    assert torch.equal(out_a, out_b)

    control = _model().eval()
    with torch.no_grad():
        for modulation in control.rsc.modulations:
            modulation.weight.normal_()
        control_a = control(**inputs_a)["gate_logits"]
        control_b = control(**inputs_b)["gate_logits"]
    assert not torch.allclose(control_a, control_b)


def test_mask_history_ignores_history_content():
    inputs_a = _inputs(seed=1, batch=2)
    inputs_b = {**inputs_a,
                "history_evidence": torch.zeros_like(inputs_a["history_evidence"]),
                "history_track": torch.zeros_like(inputs_a["history_track"]),
                "history_detection": torch.zeros_like(inputs_a["history_detection"])}
    masked_model = _model(mask_history=True).eval()
    with torch.no_grad():
        out_a = masked_model(**inputs_a)["gate_logits"]
        out_b = masked_model(**inputs_b)["gate_logits"]
    assert torch.equal(out_a, out_b)

    control = _model().eval()
    with torch.no_grad():
        control_a = control(**inputs_a)["gate_logits"]
        control_b = control(**inputs_b)["gate_logits"]
    assert not torch.allclose(control_a, control_b)


def test_cross_modal_masking_isolates_current_modalities():
    model = _model(cross_modal_masking=True).eval()
    base = _inputs(seed=2, batch=2)
    appearance_changed = {**base,
                          "current_track": base["current_track"] + 1.0,
                          "current_detection": base["current_detection"] - 1.0}
    motion_changed = {**base, "current_evidence": base["current_evidence"].clone()}
    motion_changed["current_evidence"][:, :10] += 2.0  # motion clue dims only
    with torch.no_grad():
        logits_base = model(**base)["gate_logits"]
        logits_appearance = model(**appearance_changed)["gate_logits"]
        logits_motion = model(**motion_changed)["gate_logits"]
    # Motion gate is blind to the current appearance encoding ...
    assert torch.equal(logits_base[:, 0], logits_appearance[:, 0])
    assert not torch.allclose(logits_base[:, 1], logits_appearance[:, 1])
    # ... and the appearance gate is blind to the current motion clues.
    assert torch.equal(logits_base[:, 1], logits_motion[:, 1])
    assert not torch.allclose(logits_base[:, 0], logits_motion[:, 0])


def test_motion_endpoint_bce_matches_manual_formula():
    row = torch.tensor([50.0, 50.0, 100.0, 100.0])
    gt = row.repeat(4, 1)
    perfect = row.clone()
    shifted = row + torch.tensor([40.0, 40.0, 0.0, 0.0])
    box0 = torch.stack([perfect, shifted, perfect, perfect])
    box1 = torch.stack([shifted, perfect, perfect, shifted])
    valid = torch.tensor([True, True, True, False])
    batch = {"pred_box_g0": box0, "pred_box_g1": box1,
             "gt_box_t1": gt, "motion_gt_valid": valid}
    logits = torch.tensor([[0.0], [2.0], [-1.0], [5.0]])
    outputs = {"gate_logits": logits}
    loss, _ = motion_endpoint_bce_loss(outputs, batch)
    labels = torch.tensor([0.0, 1.0, 0.5, 0.5])
    import torch.nn.functional as F
    manual = (F.binary_cross_entropy_with_logits(logits[:, 0], labels, reduction="none")
              + 0.1 * (torch.sigmoid(logits[:, 0]) - labels).square())[:3].mean()
    assert torch.allclose(loss, manual)

    # Harm weighting overrides only the events where the g=1 endpoint is worse.
    weighted_loss, weighted_components = motion_endpoint_bce_loss(
        outputs, batch, harm_weight=2.0)
    weights = torch.tensor([2.0, 1.0, 1.0])  # row 0 harmful, rows 1-2 not
    expected = ((F.binary_cross_entropy_with_logits(
        logits[:, 0], labels, reduction="none")
        + 0.1 * (torch.sigmoid(logits[:, 0]) - labels).square())[:3] * weights).sum() / weights.sum()
    assert torch.allclose(weighted_loss, expected)
    assert 0.0 <= float(weighted_components["harm_fraction"]) <= 1.0
    batch["motion_gt_valid"] = torch.tensor([True, False, False, False])
    fractional, _ = motion_endpoint_bce_loss(outputs, batch, harm_weight=0.5)
    single, _ = motion_endpoint_bce_loss(outputs, batch)
    torch.testing.assert_close(fractional, single)


def test_model_from_config_accepts_ablation_fields():
    model = _model(shared_gate=True, cross_modal_masking=True,
                   mask_history=True, identity_modulation=True)
    config = model.config.as_dict()
    restored = model_from_config(config)
    assert restored.config.shared_gate
    assert restored.config.cross_modal_masking
    assert restored.config.mask_history
    assert restored.config.identity_modulation

    # Checkpoints predating these switches use the same parameter layout.
    for key in ("shared_gate", "cross_modal_masking", "mask_history", "identity_modulation"):
        del config[key]
    original = model_from_config(config)
    assert original.config == _model().config
    load_init_weights(restored, original)
    assert torch.equal(restored.hce.null_memory, original.hce.null_memory)


def test_resume_rejects_a_different_query_mode_before_loading_data(tmp_path, monkeypatch):
    import train_supervision_groups as trainer

    args = trainer.build_parser().parse_args([
        "--group", "appearance_row_column", "--groups-root", str(tmp_path),
        "--dataset", "MOT20", "--resume", "--motion-loss-weight", "0.5",
    ])
    monkeypatch.setattr(trainer, "load_shutrack_checkpoint",
                        lambda *a, **kw: (_model(cross_modal_masking=True), {"training_config": {}}))
    with pytest.raises(ValueError, match="cross_modal_masking"):
        trainer.train(args.group, args)
