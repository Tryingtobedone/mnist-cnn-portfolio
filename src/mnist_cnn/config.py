"""Typed, centralized experiment configuration."""

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    validation_split: float = 0.0
    num_classes: int = 10
    image_shape: tuple[int, int, int] = (28, 28, 1)
    artifacts_dir: Path = Path("artifacts")

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if not 0.0 <= self.validation_split < 1.0:
            raise ValueError("validation_split must be in [0, 1)")
        if self.image_shape != (28, 28, 1):
            raise ValueError("this project expects MNIST images shaped (28, 28, 1)")

    def checkpoint_path(self, model_name: str) -> Path:
        return self.artifacts_dir / "checkpoints" / f"{model_name}.keras"

    def as_dict(self) -> dict:
        values = asdict(self)
        values["artifacts_dir"] = str(self.artifacts_dir)
        return values
