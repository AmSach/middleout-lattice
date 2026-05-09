from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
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
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--code-limit", type=int, default=8)
    parser.add_argument("--shard-size-mb", type=int, default=32)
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


def distributed_state() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")

    return dist.get_rank(), dist.get_world_size(), local_rank


def profile_kwargs(profile: str, code_limit: int, shard_size_mb: int) -> dict:
    common = {
        "build_shards": True,
        "shard_size_mb": shard_size_mb,
        "code_limit": code_limit,
    }
    if profile == "fast":
        return {
            **common,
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
            **common,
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
        **common,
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
    kwargs = profile_kwargs(args.data_profile, args.code_limit, args.shard_size_mb)
    prepare_training_data(data_dir=args.data_dir, **kwargs)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def save_checkpoint_on_rank0(rank: int, model: torch.nn.Module, path: Path) -> None:
    if rank != 0:
        return
    save_model(unwrap_model(model), str(path))


def barrier_if_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = distributed_state()
    is_rank0 = rank == 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_model = args.output_dir / "model.pt"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    data_empty = not any(args.data_dir.rglob("*"))
    if args.skip_prepare and data_empty:
        raise RuntimeError("--skip-prepare was set but the data directory is empty")

    if world_size > 1:
        if is_rank0 and not args.skip_prepare:
            prepare_all_data(args)
        barrier_if_distributed(world_size)
    elif not args.skip_prepare:
        prepare_all_data(args)

    model = make_model(args.model_config, args.seq_len)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    model.to(device)

    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)

    local_batch_size = max(1, args.batch_size // max(1, world_size))
    if is_rank0:
        print(f"DDP: world_size={world_size} local_rank={local_rank}")
        print(f"Batch size per rank: {local_batch_size} (global {local_batch_size * world_size})")

    dataset = ByteDataset(args.data_dir, seq_len=args.seq_len)
    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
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

    actual_model = unwrap_model(model)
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

            log_loss = loss.detach()
            if world_size > 1:
                dist.all_reduce(log_loss, op=dist.ReduceOp.SUM)
                log_loss /= world_size

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            step += 1
            running_loss += log_loss.item()
            seen += 1
            avg_loss = running_loss / seen
            ppl = math.exp(min(avg_loss, 10))

            if is_rank0:
                print(
                    f"epoch={epoch} step={step} loss={avg_loss:.4f} "
                    f"ppl={ppl:.2f} lr={optimizer.param_groups[0]['lr']:.2e}"
                )

                if step % args.save_every == 0:
                    ckpt = args.output_dir / f"checkpoint_step_{step}.pt"
                    save_checkpoint_on_rank0(rank, model, ckpt)
                    shutil.copy2(ckpt, final_model)
                    print(f"saved {ckpt}")

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best = args.output_dir / "best_model.pt"
                    save_checkpoint_on_rank0(rank, model, best)
                    shutil.copy2(best, final_model)

            if step >= args.max_steps:
                break

        if is_rank0:
            epoch_ckpt = args.output_dir / f"checkpoint_epoch_{epoch}.pt"
            save_checkpoint_on_rank0(rank, model, epoch_ckpt)
            shutil.copy2(epoch_ckpt, final_model)
            print(f"saved {epoch_ckpt}")

        barrier_if_distributed(world_size)

        if step >= args.max_steps:
            break

    if is_rank0:
        print(f"done best_loss={best_loss:.4f}")
        print(f"final model: {final_model}")
        print(f"checkpoints: {args.output_dir}")

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
