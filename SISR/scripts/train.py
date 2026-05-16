from __future__ import annotations

import argparse
import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

PROJECT_ROOT = bootstrap()

from data.dataset import SISRDataset, filter_records, load_records  # noqa: E402
from data.sampler import build_weighted_sampler  # noqa: E402
from engine.checkpoint import load_checkpoint  # noqa: E402
from engine.evaluator import evaluate  # noqa: E402
from engine.trainer import Trainer  # noqa: E402
from losses.combined import CombinedSISRLoss  # noqa: E402
from models.registry import build_model  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.runtime import (  # noqa: E402
    configure_cuda_runtime,
    load_valid_sample_ids,
    make_split,
    move_optimizer_state_to_device,
    resolve_image_mode,
    resolve_normalize_mode,
)
from utils.seed import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(PROJECT_ROOT / "artifacts" / "indices" / "index.json"))
    parser.add_argument("--split", default=str(PROJECT_ROOT / "artifacts" / "indices" / "split_valid_ml1.json"))
    parser.add_argument("--validation-report", default=str(PROJECT_ROOT / "artifacts" / "reports" / "validation.json"))
    parser.add_argument("--dataset-name", default="MultiLayerImages-1")
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs" / "model" / "rt_sie_lite_12m.yaml"))
    parser.add_argument("--optimizer-config", default=str(PROJECT_ROOT / "configs" / "train" / "optimizer.yaml"))
    parser.add_argument("--loss-config", default=str(PROJECT_ROOT / "configs" / "train" / "loss.yaml"))
    parser.add_argument("--dataset-config", default=str(PROJECT_ROOT / "configs" / "data" / "dataset.yaml"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--val-patch-size", type=int, default=384)
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-val-records", type=int, default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--history-out", default=str(PROJECT_ROOT / "artifacts" / "reports" / "train_history.json"))
    args = parser.parse_args()

    model_cfg = load_config(args.model_config)
    opt_cfg = load_config(args.optimizer_config)
    loss_cfg = load_config(args.loss_config)
    data_cfg = load_config(args.dataset_config)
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

    train_sample_ids = set(split_cfg["train"])
    val_sample_ids = set(split_cfg["val"])
    train_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=train_sample_ids)
    val_records = filter_records(records, dataset_name=args.dataset_name, sample_ids=val_sample_ids)
    if args.max_train_records is not None:
        train_records = train_records[: args.max_train_records]
    if args.max_val_records is not None:
        val_records = val_records[: args.max_val_records]

    train_dataset = SISRDataset(
        train_records,
        patch_size=args.patch_size or data_cfg.get("patch_size", 384),
        training=True,
        image_mode=image_mode,
        normalize_mode=normalize_mode,
    )
    val_dataset = SISRDataset(
        val_records,
        patch_size=args.val_patch_size,
        training=False,
        image_mode=image_mode,
        normalize_mode=normalize_mode,
    )
    num_workers = int(args.num_workers if args.num_workers is not None else opt_cfg.get("num_workers", 0))
    batch_size = int(args.batch_size or opt_cfg.get("batch_size", 4))
    train_loader_kwargs = {
        "batch_size": batch_size,
        "sampler": build_weighted_sampler(train_records) if train_records else None,
        "shuffle": not bool(train_records),
        "num_workers": num_workers,
        "pin_memory": args.device.startswith("cuda"),
    }
    if num_workers > 0:
        train_loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        train_loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)
    train_loader = DataLoader(
        train_dataset,
        **train_loader_kwargs,
    )
    val_loader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": 0,
        "pin_memory": args.device.startswith("cuda"),
    }
    val_loader = DataLoader(val_dataset, **val_loader_kwargs) if val_records and not args.skip_val else None

    model = build_model(**model_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 2e-4)),
        weight_decay=float(opt_cfg.get("weight_decay", 1e-4)),
    )
    resume_info = None
    if args.resume_checkpoint:
        checkpoint = load_checkpoint(args.resume_checkpoint, map_location=args.device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            move_optimizer_state_to_device(optimizer, args.device)
        resume_info = {
            "checkpoint": str(args.resume_checkpoint),
            "epoch": checkpoint.get("epoch"),
            "best_psnr": checkpoint.get("best_psnr"),
        }
        print(
            f"[resume] checkpoint={args.resume_checkpoint} epoch={checkpoint.get('epoch')} "
            f"best_psnr={checkpoint.get('best_psnr')}",
            flush=True,
        )
    criterion = CombinedSISRLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.2)),
        gradient_weight=float(loss_cfg.get("gradient_weight", 0.05)),
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        criterion=criterion,
        device=args.device,
        amp_enabled=bool(opt_cfg.get("amp", True)),
        output_dir=PROJECT_ROOT / "artifacts" / "checkpoints",
        log_interval=max(1, args.log_interval),
        use_channels_last=bool(args.channels_last),
        non_blocking=args.device.startswith("cuda"),
    )
    print(
        (
            "[train-config] "
            f"device={args.device} batch_size={batch_size} num_workers={num_workers} "
            f"prefetch_factor={(args.prefetch_factor if num_workers > 0 else 'n/a')} "
            f"persistent_workers={(args.persistent_workers if num_workers > 0 else False)} "
            f"channels_last={args.channels_last} cudnn_benchmark={args.cudnn_benchmark} "
            f"skip_val={args.skip_val} val_interval={args.val_interval}"
        ),
        flush=True,
    )
    if args.skip_val:
        print("[warn] validation disabled; best.pt will not be refreshed reliably, use last.pt", flush=True)
    elif args.val_interval > 1:
        print(f"[info] validation will run every {args.val_interval} epoch(s), plus the final epoch", flush=True)
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=int(args.num_epochs or opt_cfg.get("num_epochs", 5)),
        evaluator=evaluate if val_loader is not None else None,
        max_train_steps=args.max_train_steps,
        max_val_batches=args.max_val_batches,
        initial_best_psnr=(resume_info.get("best_psnr") if resume_info is not None else None),
        val_interval=max(1, int(args.val_interval)),
    )
    write_json(
        {
            "dataset_name": args.dataset_name,
            "valid_region_count": len(region_ids),
            "train_region_count": len(split_cfg["train"]),
            "val_region_count": len(split_cfg["val"]),
            "test_region_count": len(split_cfg["test"]),
            "train_image_count": len(train_records),
            "val_image_count": len(val_records),
            "runtime": {
                "device": args.device,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "prefetch_factor": int(args.prefetch_factor) if num_workers > 0 else None,
                "persistent_workers": bool(args.persistent_workers) if num_workers > 0 else False,
                "channels_last": bool(args.channels_last),
                "cudnn_benchmark": bool(args.cudnn_benchmark),
                "log_interval": int(args.log_interval),
                "skip_val": bool(args.skip_val),
                "val_interval": int(args.val_interval),
                "resume": resume_info,
            },
            "history": history,
        },
        args.history_out,
    )
    print(history[-1] if history else {"status": "no_training"})


if __name__ == "__main__":
    main()
