from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
import torch

from .amp import get_autocast, get_grad_scaler
from .checkpoint import save_checkpoint


@dataclass
class Trainer:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: object | None
    criterion: torch.nn.Module
    device: str = "cpu"
    amp_enabled: bool = False
    hooks: list = field(default_factory=list)
    output_dir: str | Path = "artifacts/checkpoints"
    log_interval: int = 10
    use_channels_last: bool = False
    non_blocking: bool = False
    checkpoint_metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model.to(self.device)
        if self.use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.scaler = get_grad_scaler(self.amp_enabled)
        self.should_stop = False
        self.was_interrupted = False
        self.interrupted_epoch = None

    def _checkpoint_state(self, epoch: int, best_psnr: float | None, interrupted: bool = False) -> dict:
        state = {
            "epoch": epoch,
            "best_psnr": best_psnr,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "interrupted": interrupted,
        }
        if self.scheduler is not None and hasattr(self.scheduler, "state_dict"):
            state["scheduler"] = self.scheduler.state_dict()
        if self.scaler is not None and hasattr(self.scaler, "state_dict"):
            state["scaler"] = self.scaler.state_dict()
        if self.checkpoint_metadata:
            state.update(self.checkpoint_metadata)
        return state

    def _move_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.to(self.device, non_blocking=self.non_blocking)
        if self.use_channels_last and tensor.ndim == 4:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        return tensor

    def _run_train_step(self, batch) -> dict[str, float]:
        inputs = self._move_tensor(batch["input"])
        targets = self._move_tensor(batch["target"])

        self.optimizer.zero_grad(set_to_none=True)
        with get_autocast(self.device, self.amp_enabled):
            predictions = self.model(inputs)
            loss_dict = self.criterion(predictions, targets)
            loss = loss_dict["loss"]

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scheduler is not None:
            self.scheduler.step()

        stats = {"loss": float(loss.item())}
        for key, value in loss_dict.items():
            if key == "loss":
                continue
            stats[key] = float(value.item())
        return stats

    def fit(
        self,
        train_loader,
        val_loader=None,
        num_epochs: int = 1,
        evaluator=None,
        max_train_steps: int | None = None,
        max_val_batches: int | None = None,
        initial_best_psnr: float | None = None,
        start_epoch: int = 0,
        val_interval: int = 1,
    ) -> list[dict]:
        history: list[dict] = []
        best_psnr = initial_best_psnr if initial_best_psnr is not None else float("-inf")
        current_epoch = start_epoch
        last_completed_epoch = start_epoch
        self.was_interrupted = False
        self.interrupted_epoch = None
        try:
            for local_epoch in range(1, num_epochs + 1):
                current_epoch = start_epoch + local_epoch
                metrics = {"epoch": current_epoch}
                print(f"[train] epoch {current_epoch}/{start_epoch + num_epochs} started", flush=True)
                if str(self.device).startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                metrics.update(self.train_epoch_limited(train_loader, max_steps=max_train_steps))
                should_validate = (
                    val_loader is not None
                    and evaluator is not None
                    and val_interval > 0
                    and (current_epoch % val_interval == 0 or local_epoch == num_epochs)
                )
                if should_validate:
                    print(f"[val] epoch {current_epoch}/{start_epoch + num_epochs} started", flush=True)
                    metrics.update(evaluator(self.model, val_loader, self.device, max_batches=max_val_batches))
                    if metrics.get("psnr", float("-inf")) > best_psnr:
                        best_psnr = metrics["psnr"]
                        save_checkpoint(
                            self._checkpoint_state(epoch=current_epoch, best_psnr=best_psnr),
                            Path(self.output_dir) / "best.pt",
                        )
                save_checkpoint(
                    self._checkpoint_state(epoch=current_epoch, best_psnr=best_psnr),
                    Path(self.output_dir) / "last.pt",
                )
                for hook in self.hooks:
                    hook.on_epoch_end(self, metrics)
                history.append(metrics)
                last_completed_epoch = current_epoch
                summary = ", ".join(
                    f"{key}={value:.4f}" for key, value in metrics.items() if isinstance(value, (int, float))
                )
                print(f"[epoch-summary] {summary}", flush=True)
                if self.should_stop:
                    break
        except KeyboardInterrupt:
            interrupt_path = Path(self.output_dir) / "interrupted.pt"
            interrupt_state = self._checkpoint_state(
                epoch=last_completed_epoch,
                best_psnr=best_psnr,
                interrupted=True,
            )
            interrupt_state["interrupted_epoch"] = current_epoch
            save_checkpoint(
                interrupt_state,
                interrupt_path,
            )
            save_checkpoint(
                interrupt_state,
                Path(self.output_dir) / "last.pt",
            )
            self.was_interrupted = True
            self.interrupted_epoch = current_epoch
            print(
                (
                    f"[interrupt] saved checkpoint -> {interrupt_path} "
                    f"resume_from_epoch={last_completed_epoch}"
                ),
                flush=True,
            )
        return history

    def train_epoch_limited(self, dataloader, max_steps: int | None = None) -> dict:
        self.model.train()
        total_loss = 0.0
        total_l1 = 0.0
        total_ssim = 0.0
        total_gradient = 0.0
        count = 0
        start_time = time.perf_counter()
        last_log_time = start_time
        effective_total = max_steps if max_steps is not None else len(dataloader)
        for step, batch in enumerate(dataloader, start=1):
            step_stats = self._run_train_step(batch)
            total_loss += step_stats["loss"]
            total_l1 += step_stats.get("l1", 0.0)
            total_ssim += step_stats.get("ssim", 0.0)
            total_gradient += step_stats.get("gradient", 0.0)
            count += 1
            should_log = step == 1 or step % self.log_interval == 0
            if max_steps is not None and step >= max_steps:
                should_log = True
            if should_log:
                now = time.perf_counter()
                elapsed = now - start_time
                step_time = now - last_log_time
                it_per_sec = self.log_interval / max(step_time, 1e-6) if step > 1 else 1.0 / max(elapsed, 1e-6)
                eta = max(effective_total - step, 0) / max(it_per_sec, 1e-6)
                progress = 100.0 * step / max(effective_total, 1)
                print(
                    (
                        f"[train-step] {step}/{effective_total} "
                        f"({progress:.1f}%) "
                        f"loss={step_stats['loss']:.4f} "
                        f"l1={step_stats.get('l1', 0.0):.4f} "
                        f"ssim={step_stats.get('ssim', 0.0):.4f} "
                        f"grad={step_stats.get('gradient', 0.0):.4f} "
                        f"it/s={it_per_sec:.2f} "
                        f"eta={eta:.1f}s"
                    ),
                    flush=True,
                )
                last_log_time = now
            if max_steps is not None and step >= max_steps:
                break
        total_time = time.perf_counter() - start_time
        return {
            "train_loss": total_loss / max(count, 1),
            "train_l1": total_l1 / max(count, 1),
            "train_ssim_loss": total_ssim / max(count, 1),
            "train_gradient_loss": total_gradient / max(count, 1),
            "train_steps": count,
            "train_seconds": total_time,
            "train_steps_per_second": count / max(total_time, 1e-6),
        }
