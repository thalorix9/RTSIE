from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.dataset import SISRDataset, filter_records, load_records  # noqa: E402
from data.quality import build_region_quality_map, select_top_quality_sample_ids  # noqa: E402
from data.sampler import build_weighted_sampler  # noqa: E402
from engine.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from engine.evaluator import evaluate  # noqa: E402
from engine.schedulers import build_warmup_cosine_scheduler  # noqa: E402
from engine.trainer import Trainer  # noqa: E402
from losses.combined import CombinedSISRLoss  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.io import read_json, write_json  # noqa: E402
from utils.runtime import (  # noqa: E402
    configure_cuda_runtime,
    load_valid_sample_ids,
    make_split,
    move_optimizer_state_to_device,
    resolve_image_mode,
    resolve_normalize_mode,
)
from utils.seed import set_seed  # noqa: E402


def _resolve_sampler(records, sampler_mode: str, sampler_strength: float):
    if not records:
        return None, False
    if sampler_mode == "uniform":
        return None, True
    if sampler_mode in {"mild", "weighted"}:
        return build_weighted_sampler(records, strength=sampler_strength), False
    raise ValueError(f"Unsupported sampler mode: {sampler_mode}")


def _build_dataloader(dataset, batch_size: int, num_workers: int, device: str, sampler=None, shuffle: bool = False, prefetch_factor: int = 2, persistent_workers: bool = False):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": device.startswith("cuda"),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
    return DataLoader(dataset, **kwargs)


def _merge_epoch_histories(existing_history: list[dict], new_history: list[dict]) -> list[dict]:
    merged: dict[int, dict] = {}
    for item in existing_history or []:
        epoch = item.get("epoch")
        if epoch is None:
            continue
        merged[int(epoch)] = item
    for item in new_history or []:
        epoch = item.get("epoch")
        if epoch is None:
            continue
        merged[int(epoch)] = item
    return [merged[epoch] for epoch in sorted(merged)]


def _upsert_phase_summary(phase_summaries: list[dict], phase_summary: dict) -> None:
    phase_name = phase_summary.get("phase")
    for index, existing in enumerate(phase_summaries):
        if existing.get("phase") != phase_name:
            continue
        phase_summary["history"] = _merge_epoch_histories(
            existing.get("history", []),
            phase_summary.get("history", []),
        )
        phase_summary["completed_epochs"] = max(
            int(existing.get("completed_epochs", 0) or 0),
            int(phase_summary.get("completed_epochs", 0) or 0),
            len(phase_summary["history"]),
        )
        phase_summaries[index] = phase_summary
        return
    phase_summaries.append(phase_summary)


def _select_overfit_records(records, count: int, seed: int):
    rng = random.Random(seed)
    records = list(records)
    rng.shuffle(records)
    return records[: min(count, len(records))]


def _save_phase_checkpoint(model, optimizer, output_dir: Path, phase_name: str, epoch: int, best_psnr: float | None) -> None:
    save_checkpoint(
        {
            "phase": phase_name,
            "epoch": epoch,
            "best_psnr": best_psnr,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        output_dir / f"{phase_name}_last.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(PROJECT_ROOT / "artifacts" / "indices" / "index.json"))
    parser.add_argument("--split", default=str(PROJECT_ROOT / "artifacts" / "indices" / "split_valid_ml1.json"))
    parser.add_argument("--validation-report", default=str(PROJECT_ROOT / "artifacts" / "reports" / "validation.json"))
    parser.add_argument("--dataset-name", default="MultiLayerImages-1")
    parser.add_argument("--curriculum-config", default=str(PROJECT_ROOT / "configs" / "train" / "three_stage_curriculum.json"))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rt_sie_lite_12m.yaml"))
    parser.add_argument("--optimizer-config", default=str(PROJECT_ROOT / "configs" / "train" / "optimizer.yaml"))
    parser.add_argument("--scheduler-config", default=str(PROJECT_ROOT / "configs" / "train" / "scheduler.yaml"))
    parser.add_argument("--dataset-config", default=str(PROJECT_ROOT / "configs" / "data" / "dataset.yaml"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-val-records", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--overfit-sample-count", type=int, default=0)
    parser.add_argument("--overfit-only", action="store_true")
    parser.add_argument("--history-out", default=str(PROJECT_ROOT / "artifacts" / "reports" / "curriculum_history.json"))
    args = parser.parse_args()

    model_cfg = load_config(args.model_config)
    opt_cfg = load_config(args.optimizer_config)
    scheduler_cfg = load_config(args.scheduler_config)
    data_cfg = load_config(args.dataset_config)
    curriculum_cfg = load_config(args.curriculum_config)
    image_mode = resolve_image_mode(model_cfg, data_cfg)
    normalize_mode = resolve_normalize_mode(data_cfg)

    set_seed(int(opt_cfg.get("seed", 42)))
    configure_cuda_runtime(args.device, args.matmul_precision, args.cudnn_benchmark)

    records = load_records(args.index)
    valid_sample_ids = load_valid_sample_ids(args.validation_report)
    records = filter_records(records, dataset_name=args.dataset_name, sample_ids=valid_sample_ids)
    region_ids = sorted({record.sample_id for record in records})
    split_cfg = make_split(
        region_ids,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=int(opt_cfg.get("seed", 42)),
    )
    write_json(split_cfg, args.split)

    quality_map = build_region_quality_map(records)
    high_quality_fraction = float(curriculum_cfg.get("high_quality_top_fraction", 0.4))
    high_quality_min_components = int(curriculum_cfg.get("high_quality_min_components", 1))
    train_sample_ids = set(split_cfg["train"])
    val_sample_ids = set(split_cfg["val"])
    hq_train_ids = select_top_quality_sample_ids(
        quality_map,
        train_sample_ids,
        top_fraction=high_quality_fraction,
        min_components=high_quality_min_components,
    )
    hq_val_ids = select_top_quality_sample_ids(
        quality_map,
        val_sample_ids,
        top_fraction=high_quality_fraction,
        min_components=high_quality_min_components,
    )

    full_train_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=train_sample_ids)
    full_val_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=val_sample_ids)
    hq_train_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=hq_train_ids)
    hq_val_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=hq_val_ids)

    if args.max_train_records is not None:
        full_train_records = full_train_records[: args.max_train_records]
        hq_train_records = hq_train_records[: args.max_train_records]
    if args.max_val_records is not None:
        full_val_records = full_val_records[: args.max_val_records]
        hq_val_records = hq_val_records[: args.max_val_records]

    model = build_model(**model_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 2e-4)),
        weight_decay=float(opt_cfg.get("weight_decay", 1e-4)),
    )

    resume_info = None
    global_best_psnr = None
    resume_phase_name = None
    resume_epoch = 0
    resume_scheduler_state = None
    resume_scaler_state = None
    if args.resume_checkpoint:
        checkpoint = load_checkpoint(args.resume_checkpoint, map_location=args.device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            move_optimizer_state_to_device(optimizer, args.device)
        global_best_psnr = checkpoint.get("best_psnr")
        resume_phase_name = checkpoint.get("phase")
        resume_epoch = int(checkpoint.get("epoch", 0) or 0)
        resume_scheduler_state = checkpoint.get("scheduler")
        resume_scaler_state = checkpoint.get("scaler")
        resume_info = {
            "checkpoint": str(args.resume_checkpoint),
            "epoch": checkpoint.get("epoch"),
            "best_psnr": checkpoint.get("best_psnr"),
            "phase": checkpoint.get("phase"),
        }
        print(
            f"[resume] checkpoint={args.resume_checkpoint} phase={checkpoint.get('phase')} "
            f"epoch={checkpoint.get('epoch')} best_psnr={checkpoint.get('best_psnr')}",
            flush=True,
        )

    default_num_workers = int(args.num_workers if args.num_workers is not None else opt_cfg.get("num_workers", 0))
    default_batch_size = int(args.batch_size or opt_cfg.get("batch_size", 4))

    phase_summaries: list[dict] = []
    if args.resume_checkpoint and Path(args.history_out).exists():
        existing_history = read_json(args.history_out)
        phase_summaries = list(existing_history.get("phases", []))
    run_interrupted = False
    output_dir = PROJECT_ROOT / "artifacts" / "checkpoints"

    phases = list(curriculum_cfg.get("phases", []))
    if args.overfit_only and phases:
        phases = [phases[0]]

    resume_consumed = resume_phase_name is None
    for phase_index, phase_cfg in enumerate(phases, start=1):
        phase_name = phase_cfg["name"]
        dataset_scope = phase_cfg.get("dataset_scope", "full")
        patch_size = int(phase_cfg.get("patch_size", data_cfg.get("patch_size", 384)))
        val_patch_size = int(phase_cfg.get("val_patch_size", patch_size))
        sampler_mode = phase_cfg.get("sampler_mode", "uniform")
        sampler_strength = float(phase_cfg.get("sampler_strength", 0.0))
        phase_epochs = int(phase_cfg.get("epochs", 1))

        if not resume_consumed:
            if phase_name != resume_phase_name:
                print(f"[resume-skip] skipping completed phase {phase_name}", flush=True)
                continue
            resume_consumed = True
            if resume_epoch >= phase_epochs:
                print(f"[resume-skip] phase {phase_name} already completed at epoch {resume_epoch}", flush=True)
                continue

        phase_train_records = hq_train_records if dataset_scope == "high_quality" else full_train_records
        phase_val_records = hq_val_records if dataset_scope == "high_quality" else full_val_records

        random_crop = True
        random_flip = True
        random_rotate_90 = True
        if args.overfit_sample_count > 0:
            phase_train_records = _select_overfit_records(
                phase_train_records,
                count=args.overfit_sample_count,
                seed=int(opt_cfg.get("seed", 42)),
            )
            phase_val_records = list(phase_train_records)
            sampler_mode = "uniform"
            sampler_strength = 0.0
            random_crop = False
            random_flip = False
            random_rotate_90 = False

        phase_batch_size = int(phase_cfg.get("batch_size", default_batch_size))
        phase_num_workers = int(phase_cfg.get("num_workers", default_num_workers))

        train_dataset = SISRDataset(
            phase_train_records,
            patch_size=patch_size,
            training=True,
            image_mode=image_mode,
            normalize_mode=normalize_mode,
            random_crop=random_crop,
            random_flip=random_flip,
            random_rotate_90=random_rotate_90,
        )
        val_dataset = SISRDataset(
            phase_val_records,
            patch_size=val_patch_size,
            training=False,
            image_mode=image_mode,
            normalize_mode=normalize_mode,
        )

        sampler, shuffle = _resolve_sampler(phase_train_records, sampler_mode, sampler_strength)
        train_loader = _build_dataloader(
            train_dataset,
            batch_size=phase_batch_size,
            num_workers=phase_num_workers,
            device=args.device,
            sampler=sampler,
            shuffle=shuffle,
            prefetch_factor=args.prefetch_factor,
            persistent_workers=args.persistent_workers,
        )
        val_loader = _build_dataloader(
            val_dataset,
            batch_size=1,
            num_workers=0,
            device=args.device,
            sampler=None,
            shuffle=False,
        ) if phase_val_records and not args.skip_val else None

        steps_per_epoch = len(train_loader)
        if args.max_train_steps is not None:
            steps_per_epoch = min(steps_per_epoch, args.max_train_steps)
        total_steps = max(steps_per_epoch * phase_epochs, 1)
        warmup_steps = min(total_steps - 1, max(0, args.warmup_epochs * steps_per_epoch))
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr=float(scheduler_cfg.get("eta_min", 1e-6)),
        )
        phase_start_epoch = 0
        if args.resume_checkpoint and phase_name == resume_phase_name:
            phase_start_epoch = resume_epoch
            if resume_scheduler_state is not None:
                scheduler.load_state_dict(resume_scheduler_state)
        criterion = CombinedSISRLoss(
            l1_weight=float(phase_cfg["loss"].get("l1_weight", 1.0)),
            ssim_weight=float(phase_cfg["loss"].get("ssim_weight", 0.0)),
            gradient_weight=float(phase_cfg["loss"].get("gradient_weight", 0.0)),
        )

        print(
            (
                f"[phase] {phase_index}/{len(phases)} name={phase_name} "
                f"scope={dataset_scope} patch={patch_size} val_patch={val_patch_size} "
                f"batch_size={phase_batch_size} num_workers={phase_num_workers} "
                f"epochs={phase_start_epoch}->{phase_epochs} sampler={sampler_mode} strength={sampler_strength:.2f} "
                f"train_images={len(phase_train_records)} val_images={len(phase_val_records)} "
                f"loss=(l1={criterion.l1_weight}, ssim={criterion.ssim_weight}, grad={criterion.gradient_weight}) "
                f"skip_val={args.skip_val} val_interval={args.val_interval}"
            ),
            flush=True,
        )
        if args.skip_val:
            print("[warn] validation disabled; best.pt will not be refreshed reliably, use last.pt", flush=True)
        elif args.val_interval > 1:
            print(f"[info] validation will run every {args.val_interval} epoch(s), plus the final epoch", flush=True)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=args.device,
            amp_enabled=bool(opt_cfg.get("amp", True)),
            output_dir=output_dir,
            log_interval=max(1, args.log_interval),
            use_channels_last=bool(args.channels_last),
            non_blocking=args.device.startswith("cuda"),
            checkpoint_metadata={"phase": phase_name},
        )
        if args.resume_checkpoint and phase_name == resume_phase_name and resume_scaler_state is not None:
            trainer.scaler.load_state_dict(resume_scaler_state)
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=max(phase_epochs - phase_start_epoch, 0),
            evaluator=evaluate if val_loader is not None else None,
            max_train_steps=args.max_train_steps,
            max_val_batches=args.max_val_batches,
            initial_best_psnr=global_best_psnr,
            start_epoch=phase_start_epoch,
            val_interval=max(1, int(args.val_interval)),
        )
        phase_interrupted = bool(getattr(trainer, "was_interrupted", False))
        completed_epochs = phase_start_epoch + len(history)
        if history:
            phase_best = max((row.get("psnr", float("-inf")) for row in history), default=float("-inf"))
            if phase_best != float("-inf"):
                global_best_psnr = phase_best if global_best_psnr is None else max(global_best_psnr, phase_best)
        if history and not phase_interrupted:
            _save_phase_checkpoint(
                model,
                optimizer,
                output_dir=output_dir,
                phase_name=phase_name,
                epoch=phase_epochs,
                best_psnr=global_best_psnr,
            )
        resume_phase_name = None
        resume_epoch = 0
        resume_scheduler_state = None
        resume_scaler_state = None

        _upsert_phase_summary(
            phase_summaries,
            {
                "phase": phase_name,
                "dataset_scope": dataset_scope,
                "patch_size": patch_size,
                "val_patch_size": val_patch_size,
                "batch_size": phase_batch_size,
                "num_workers": phase_num_workers,
                "sampler_mode": sampler_mode,
                "sampler_strength": sampler_strength,
                "epochs": phase_epochs,
                "completed_epochs": completed_epochs,
                "interrupted": phase_interrupted,
                "train_image_count": len(phase_train_records),
                "val_image_count": len(phase_val_records),
                "history": history,
            },
        )
        write_json(
            {
                "dataset_name": args.dataset_name,
                "valid_region_count": len(region_ids),
                "train_region_count": len(split_cfg["train"]),
                "val_region_count": len(split_cfg["val"]),
                "test_region_count": len(split_cfg["test"]),
                "high_quality_train_region_count": len(hq_train_ids),
                "high_quality_val_region_count": len(hq_val_ids),
                "runtime": {
                    "device": args.device,
                    "default_batch_size": default_batch_size,
                    "default_num_workers": default_num_workers,
                    "prefetch_factor": int(args.prefetch_factor) if default_num_workers > 0 else None,
                    "persistent_workers": bool(args.persistent_workers) if default_num_workers > 0 else False,
                    "channels_last": bool(args.channels_last),
                    "cudnn_benchmark": bool(args.cudnn_benchmark),
                    "log_interval": int(args.log_interval),
                    "skip_val": bool(args.skip_val),
                    "val_interval": int(args.val_interval),
                    "resume": resume_info,
                    "overfit_sample_count": int(args.overfit_sample_count),
                },
                "phases": phase_summaries,
            },
            args.history_out,
        )
        if phase_interrupted:
            run_interrupted = True
            print(
                f"[stop] interrupted during phase={phase_name} completed_epochs={completed_epochs}",
                flush=True,
            )
            break

    print(
        (
            f"[done] phases={len(phase_summaries)} best_psnr={global_best_psnr} "
            f"history={args.history_out} interrupted={run_interrupted}"
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
