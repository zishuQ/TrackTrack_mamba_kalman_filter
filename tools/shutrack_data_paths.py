"""Repository-relative paths for the formal SHUTrack training replay."""

from pathlib import Path

FORMAL_REPLAY_PATHS = {
    "MOT17": Path("outputs/shutrack/train_data/MOT17/train"),
    "MOT20": Path("outputs/shutrack/train_data/MOT20/train"),
    "SportsMOT": Path("outputs/shutrack/train_data/SportsMOT/trainval"),
}


def same_replay_sequences(left: Path, right: Path, sequences: list[str]) -> bool:
    """Compare only the shards selected by the saved resume configuration."""
    return bool(sequences) and all(
        (left / name).resolve() == (right / name).resolve() for name in sequences
    )
