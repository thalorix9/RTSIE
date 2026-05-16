from __future__ import annotations

from dataclasses import dataclass


class Hook:
    def on_epoch_end(self, trainer, metrics: dict) -> None:  # pragma: no cover - extension point
        return None


@dataclass
class EarlyStopHook(Hook):
    patience: int = 10
    monitor: str = "psnr"

    def __post_init__(self) -> None:
        self.best_value: float | None = None
        self.bad_epochs = 0

    def on_epoch_end(self, trainer, metrics: dict) -> None:
        current = float(metrics.get(self.monitor, float("-inf")))
        if self.best_value is None or current > self.best_value:
            self.best_value = current
            self.bad_epochs = 0
            return
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            trainer.should_stop = True

