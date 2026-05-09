#!/usr/bin/env python3
"""Clean Kaggle trainer: DDP on 2 GPUs, shard-based data, fast startup."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from middleout_lattice.neural import ByteTransformer, ModelConfig, save_model


PROFILE_SETTINGS = {
    "fast": {"shards": 4, "kinds": ["text", "code", "json", "csv", "log", "bin"], "weights": [5, 5, 2, 2, 2, 1]},
    "balanced": {"shards": 8, "kinds": ["text", "code", "json", "csv", "xml", "yaml", "toml", "ini", "html", "css", "js", "ts", "md", "log", "sql", "bin"], "weights": [6, 5, 3, 3, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 1]},
    "full": {"shards": 12, "kinds": ["text", "code", "json", "csv", "xml", "yaml", "toml", "ini", "html", "css", "js", "ts", "md", "log", "sql", "bin"], "weights": [6, 6, 4, 4, 3, 3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 1]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaggle training for MiddleOut Lattice")
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/checkpoints"))
    parser.add_argument("--model-config", choices=["tiny", "small", "medium", "large"], default="small")
    parser.add_argument("--data-profile", choices=["fast", "balanced", "full"], default="balanced")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--shard-size-mb", type=int, default=16)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    return parser.parse_args()


def init_distributed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", init_method="env://")
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    return rank, world_size, local_rank


def is_main(rank: int) -> bool:
    return rank == 0


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def make_model(model_config: str, seq_len: int) -> ByteTransformer:
    cfg = {
        "tiny": ModelConfig.tiny(),
        "small": ModelConfig.small(),
        "medium": ModelConfig.medium(),
        "large": ModelConfig.large(),
    }[model_config]
    cfg.context_len = seq_len
    return ByteTransformer(cfg)


def sample_payload(kind: str, idx: int) -> tuple[str, bytes]:
    rng = random.Random((idx + 1) * 911 + len(kind) * 17)
    n = idx + 1

    if kind == "text":
        words = ["the", "and", "of", "to", "in", "a", "is", "for", "with", "data", "model", "compress", "entropy", "byte", "stream", "token", "cache", "shard"]
        text = " ".join(rng.choice(words) for _ in range(240))
        return f"text_{n}.txt", text.encode()

    if kind == "code":
        code = f'''def function_{n}(value):
    total = 0
    for i in range(64):
        if i % 2 == 0:
            total += value * i
        else:
            total -= value // (i + 1)
    return total

class Node{n}:
    def __init__(self, value):
        self.value = value
        self.items = [j for j in range(value)]

    def score(self):
        return sum(self.items) + {rng.randint(1, 9)}
'''
        return f"code_{n}.py", code.encode()

    if kind == "json":
        data = {
            "id": n,
            "name": f"item_{n}",
            "values": [rng.randint(0, 100) for _ in range(32)],
            "nested": {"a": rng.random(), "b": rng.choice(["foo", "bar", "baz"]), "c": [{"x": j, "y": j * 2} for j in range(8)]},
        }
        return f"data_{n}.json", json.dumps(data, indent=2).encode()

    if kind == "csv":
        rows = ["id,name,value,category,timestamp"]
        for j in range(48):
            rows.append(f"{j},item_{j},{rng.randint(0, 1000)},{rng.choice(['A', 'B', 'C'])},2026-01-{rng.randint(1,28):02d}")
        return f"data_{n}.csv", "\n".join(rows).encode()

    if kind == "xml":
        values = "\n".join(f"      <value>{rng.randint(0, 100)}</value>" for _ in range(16))
        xml = f"""<root>
  <item id=\"{n}\">
    <name>item_{n}</name>
    <values>
{values}
    </values>
  </item>
</root>
"""
        return f"data_{n}.xml", xml.encode()

    if kind == "yaml":
        values = "\n".join(f"      - val{j}: {rng.randint(0, 100)}" for j in range(8))
        yaml = f"""version: "1.0"
config:
  id: {n}
  name: item_{n}
  settings:
    enabled: {rng.choice(['true', 'false'])}
    count: {rng.randint(1, 100)}
    values:
{values}
"""
        return f"config_{n}.yaml", yaml.encode()

    if kind == "toml":
        toml = f"""[database]
server = "192.168.{rng.randint(1,255)}.{rng.randint(1,255)}"
port = {rng.randint(1024, 65535)}
name = "db_{n}"

[cache]
enabled = {rng.choice(['true', 'false'])}
ttl = {rng.randint(60, 3600)}

[[items]]
id = {n}
name = "item_{n}"
"""
        return f"config_{n}.toml", toml.encode()

    if kind == "ini":
        ini = f"""[section_{n}]
key1 = value_{n}
key2 = {rng.randint(1, 100)}
key3 = {rng.choice(['true', 'false'])}

[database]
host = localhost
port = {rng.randint(1024, 65535)}
"""
        return f"config_{n}.ini", ini.encode()

    if kind == "html":
        items = "\n".join(f"            <li>Item {j}</li>" for j in range(10))
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Page {n}</title>
</head>
<body>
    <h1>Item {n}</h1>
    <div class=\"container\">
        <p>Content for item {n}</p>
        <ul>
{items}
        </ul>
    </div>
</body>
</html>
"""
        return f"page_{n}.html", html.encode()

    if kind == "css":
        css = f""".container-{n} {{
    width: {rng.randint(100, 1000)}px;
    height: {rng.randint(100, 800)}px;
    background-color: #{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x};
    margin: {rng.randint(0, 50)}px;
    padding: {rng.randint(0, 20)}px;
}}

.item-{n} {{
    display: flex;
    flex-direction: {rng.choice(['row', 'column'])};
    justify-content: {rng.choice(['center', 'flex-start', 'flex-end'])};
}}
"""
        return f"style_{n}.css", css.encode()

    if kind == "js":
        js = f"""export function reduce{n}(values) {{
  let total = 0;
  for (const value of values) {{
    total += value * {rng.randint(1, 5)};
  }}
  return total;
}}
"""
        return f"script_{n}.js", js.encode()

    if kind == "ts":
        ts = f"""export type Item{n} = {{
  id: number;
  name: string;
  score: number;
}};

export function makeItem{n}(id: number): Item{n} {{
  return {{ id, name: `item-${{id}}`, score: id * {rng.randint(2, 9)} }};
}}
"""
        return f"script_{n}.ts", ts.encode()

    if kind == "md":
        md = f"""# Document {n}

- item one
- item two
- item three

This markdown sample trains structure, punctuation, and repetition.
"""
        return f"doc_{n}.md", md.encode()

    if kind == "log":
        log = "\n".join(
            f"2026-05-09T11:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z service-{rng.randint(1,12)} level={rng.choice(['INFO','WARN','ERROR','DEBUG'])} request_id={rng.randint(1000,9999)} status={rng.choice([200,201,400,404,500])}"
            for _ in range(64)
        )
        return f"log_{n}.log", log.encode()

    if kind == "sql":
        inserts = ",\n".join(f"({j}, 'user_{j}', {rng.randint(0, 1000)})" for j in range(12))
        sql = f"""CREATE TABLE users_{n} (
    id INTEGER PRIMARY KEY,
    name TEXT,
    score INTEGER
);

INSERT INTO users_{n} (id, name, score) VALUES
{inserts};

SELECT * FROM users_{n} WHERE score > {rng.randint(10, 100)};
"""
        return f"query_{n}.sql", sql.encode()

    if kind == "bin":
        prefix = bytes([n % 256]) * 256
        middle = bytes(rng.getrandbits(8) for _ in range(512))
        suffix = bytes([rng.randint(0, 255) for _ in range(256)])
        return f"blob_{n}.bin", prefix + middle + suffix

    raise ValueError(kind)


def build_corpus_shards(data_dir: Path, profile: str, shard_size_mb: int, rebuild: bool = False) -> Path:
    shard_dir = data_dir / "train_shards"
    if rebuild and shard_dir.exists():
        shutil.rmtree(shard_dir)

    existing = sorted(shard_dir.glob("shard_*.bin"))
    if existing:
        return shard_dir

    settings = PROFILE_SETTINGS[profile]
    shard_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = max(1, shard_size_mb) * 1024 * 1024
    kinds = settings["kinds"]
    weights = settings["weights"]

    manifest = {"profile": profile, "shards": settings["shards"], "shard_size_mb": shard_size_mb, "kinds": kinds}
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    rng = random.Random(12345)
    for shard_idx in range(settings["shards"]):
        buf = bytearray()
        sample_idx = 0
        while len(buf) < target_bytes:
            kind = rng.choices(kinds, weights=weights, k=1)[0]
            name, payload = sample_payload(kind, shard_idx * 100_000 + sample_idx)
            header = f"<<<FILE kind={kind} name={name} size={len(payload)}>>>\n".encode()
            buf.extend(header)
            buf.extend(payload)
            buf.extend(b"\n")
            sample_idx += 1
        (shard_dir / f"shard_{shard_idx:05d}.bin").write_bytes(bytes(buf))

    return shard_dir


class ShardByteDataset(IterableDataset):
    def __init__(self, shard_dir: Path, seq_len: int, shuffle: bool = True):
        self.shard_paths = sorted(shard_dir.glob("shard_*.bin"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shards found in {shard_dir}")
        self.seq_len = seq_len
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        paths = list(self.shard_paths)
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            paths = paths[rank::world_size]
        worker = get_worker_info()
        if worker is not None:
            paths = paths[worker.id::worker.num_workers]
        if self.shuffle:
            random.shuffle(paths)

        buffer = bytearray()
        for path in paths:
            try:
                buffer.extend(path.read_bytes())
            except Exception:
                continue
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                del buffer[: self.seq_len]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y


def maybe_prepare_data(args: argparse.Namespace, rank: int, world_size: int) -> Path:
    shard_dir = args.data_dir / "train_shards"
    exists = any(shard_dir.glob("shard_*.bin"))
    if args.skip_prepare and not exists:
        raise RuntimeError("--skip-prepare was set but no shards exist")

    if world_size > 1:
        if is_main(rank) and (args.rebuild_data or not exists) and not args.skip_prepare:
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, rebuild=args.rebuild_data)
        if dist.is_initialized():
            dist.barrier()
    else:
        if (args.rebuild_data or not exists) and not args.skip_prepare:
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, rebuild=args.rebuild_data)

    return shard_dir


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    main_rank = is_main(rank)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_model = args.output_dir / "model.pt"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    shard_dir = maybe_prepare_data(args, rank, world_size)

    if main_rank:
        print(f"DDP world_size={world_size} model={args.model_config} profile={args.data_profile}")
        print(f"Corpus: {shard_dir}")

    model = make_model(args.model_config, args.seq_len)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    model.to(device)

    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)

    local_batch = max(1, args.batch_size // max(1, world_size))
    if main_rank:
        print(f"Global batch={args.batch_size} local batch={local_batch} seq_len={args.seq_len}")

    dataset = ShardByteDataset(shard_dir, seq_len=args.seq_len, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=local_batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warmup = min(500, max(50, args.max_steps // 10))
        if step < warmup:
            return max(1e-8, step / max(1, warmup))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    actual_model = unwrap(model)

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
            if world_size > 1 and dist.is_initialized():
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

            if main_rank:
                print(f"epoch={epoch} step={step} loss={avg_loss:.4f} ppl={ppl:.2f} lr={optimizer.param_groups[0]['lr']:.2e}")

                if step % args.save_every == 0:
                    ckpt = args.output_dir / f"checkpoint_step_{step}.pt"
                    save_model(unwrap(model), str(ckpt))
                    shutil.copy2(ckpt, final_model)
                    print(f"saved {ckpt}")

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best = args.output_dir / "best_model.pt"
                    save_model(unwrap(model), str(best))
                    shutil.copy2(best, final_model)

            if step >= args.max_steps:
                break

        if main_rank:
            epoch_ckpt = args.output_dir / f"checkpoint_epoch_{epoch}.pt"
            save_model(unwrap(model), str(epoch_ckpt))
            shutil.copy2(epoch_ckpt, final_model)
            print(f"saved {epoch_ckpt}")

        if step >= args.max_steps:
            break

    if main_rank:
        print(f"done best_loss={best_loss:.4f}")
        print(f"final model: {final_model}")
        print(f"checkpoints: {args.output_dir}")

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
