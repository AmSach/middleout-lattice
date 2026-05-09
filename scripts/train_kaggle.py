from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import prepare_training_data
from scripts.train import ByteDataset, collate_fn
from middleout_lattice.neural import ByteTransformer, ModelConfig, save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaggle training for MiddleOut Lattice")
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/checkpoints"))
    parser.add_argument("--model-config", choices=["tiny", "small", "medium", "large"], default="tiny")
    parser.add_argument("--data-profile", choices=["fast", "balanced", "full"], default="balanced")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--skip-prepare", action="store_true")
    return parser.parse_args()


def make_model(model_config: str, seq_len: int) -> ByteTransformer:
    cfg = {
        "tiny": ModelConfig.tiny(),
        "small": ModelConfig.small(),
        "medium": ModelConfig.medium(),
        "large": ModelConfig.large(),
    }[model_config]
    cfg.context_len = seq_len
    return ByteTransformer(cfg)


def profile_kwargs(profile: str) -> dict:
    if profile == "fast":
        return {
            "gutenberg": False,
            "gutenberg_count": 0,
            "code": False,
            "include_json": False,
            "web": False,
            "configs": False,
            "markdown": False,
            "logs": True,
            "binary": True,
            "synthetic": True,
            "synthetic_count": 300,
            "tinyshakespeare": True,
        }
    if profile == "balanced":
        return {
            "gutenberg": False,
            "gutenberg_count": 0,
            "code": False,
            "include_json": True,
            "web": False,
            "configs": False,
            "markdown": False,
            "logs": True,
            "binary": True,
            "synthetic": True,
            "synthetic_count": 1000,
            "tinyshakespeare": True,
        }
    return {
        "gutenberg": True,
        "gutenberg_count": 1000,
        "code": True,
        "include_json": True,
        "web": True,
        "configs": True,
        "markdown": True,
        "logs": True,
        "binary": True,
        "synthetic": True,
        "synthetic_count": 2000,
        "tinyshakespeare": True,
    }


def prepare_all_data(args: argparse.Namespace) -> None:
    kwargs = profile_kwargs(args.data_profile)
    prepare_training_data(data_dir=args.data_dir, **kwargs)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_model = args.output_dir / "model.pt"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    if not args.skip_prepare:
        prepare_all_data(args)
    elif not any(args.data_dir.rglob("*")):
        raise RuntimeError("--skip-prepare was set but the data directory is empty")

    model = make_model(args.model_config, args.seq_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    dataset = ByteDataset(args.data_dir, seq_len=args.seq_len)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warmup = min(500, max(50, args.max_steps // 10))
        if step < warmup:
            return max(1e-8, step / max(1, warmup))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    actual_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    step = 0
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, actual_model.config.vocab_size), y.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            step += 1
            running_loss += loss.item()
            seen += 1
            avg_loss = running_loss / seen
            ppl = math.exp(min(avg_loss, 10))

            print(
                f"epoch={epoch} step={step} loss={avg_loss:.4f} "
                f"ppl={ppl:.2f} lr={optimizer.param_groups[0]['lr']:.2e}"
            )

            if step % args.save_every == 0:
                ckpt = args.output_dir / f"checkpoint_step_{step}.pt"
                save_model(model, str(ckpt))
                shutil.copy2(ckpt, final_model)
                print(f"saved {ckpt}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                best = args.output_dir / "best_model.pt"
                save_model(model, str(best))
                shutil.copy2(best, final_model)

            if step >= args.max_steps:
                break

        epoch_ckpt = args.output_dir / f"checkpoint_epoch_{epoch}.pt"
        save_model(model, str(epoch_ckpt))
        shutil.copy2(epoch_ckpt, final_model)
        print(f"saved {epoch_ckpt}")

        if step >= args.max_steps:
            break

    print(f"done best_loss={best_loss:.4f}")
    print(f"final model: {final_model}")
    print(f"checkpoints: {args.output_dir}")


if __name__ == "__main__":
    main()
