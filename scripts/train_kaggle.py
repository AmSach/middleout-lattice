#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import lzma
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from middleout_lattice.neural import ByteTransformer, ModelConfig, load_model, save_model


PROFILE_SETTINGS = {
    "fast": {
        "shards": 4,
        "weights": [10, 8, 4, 3, 2, 1],
        "kinds": ["text", "code", "json", "csv", "log", "bin"],
    },
    "balanced": {
        "shards": 8,
        "weights": [10, 9, 5, 5, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 2],
        "kinds": [
            "text",
            "code",
            "json",
            "csv",
            "xml",
            "yaml",
            "toml",
            "ini",
            "html",
            "css",
            "js",
            "ts",
            "md",
            "log",
            "sql",
            "bin",
        ],
    },
    "neural": {
        "shards": 16,
        "weights": [14, 14, 8, 8, 6, 6, 6, 6, 5, 4, 4, 4, 6, 5, 4, 1, 2, 2, 1, 1, 3],
        "kinds": [
            "text",
            "code",
            "json",
            "csv",
            "xml",
            "yaml",
            "toml",
            "ini",
            "html",
            "css",
            "js",
            "ts",
            "md",
            "log",
            "sql",
            "bin",
            "rst",
            "sh",
            "docker",
            "make",
            "unicode",
        ],
    },
    "full": {
        "shards": 12,
        "weights": [10, 9, 5, 5, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 2, 2, 2, 1, 1, 3],
        "kinds": [
            "text",
            "code",
            "json",
            "csv",
            "xml",
            "yaml",
            "toml",
            "ini",
            "html",
            "css",
            "js",
            "ts",
            "md",
            "log",
            "sql",
            "bin",
            "rst",
            "sh",
            "docker",
            "make",
            "unicode",
        ],
    },
}
NEURAL_SEED_SOURCES = {
    "pdf": [
        ("sample-empty.pdf", "https://samplelib.com/pdf/sample-empty.pdf"),
        ("sample1.pdf", "https://samplelib.com/pdf/sample1.pdf"),
        ("sample5.pdf", "https://samplelib.com/pdf/sample5.pdf"),
        ("sample-table.pdf", "https://samplelib.com/pdf/sample-table.pdf"),
        ("sample-form.pdf", "https://samplelib.com/pdf/sample-form.pdf"),
    ],
    "excel": [
        ("sample-empty.xls", "https://samplelib.com/xls/sample-empty.xls"),
        ("sample-simple-1.xls", "https://samplelib.com/xls/sample-simple-1.xls"),
        ("sample-simple-2.xls", "https://samplelib.com/xls/sample-simple-2.xls"),
        ("sample-heavy-1.xls", "https://samplelib.com/xls/sample-heavy-1.xls"),
        ("sample-1-sheet.xlsx", "https://raw.githubusercontent.com/frictionlessdata/datasets/main/files/excel/sample-1-sheet.xlsx"),
    ],
    "images": [
        ("sample-red-1x1.png", "https://samplelib.com/png/sample-red-1x1.png"),
        ("sample-alpha-circle-400x300.png", "https://samplelib.com/png/sample-alpha-circle-400x300.png"),
        ("sample-alpha-gradient-400x300.png", "https://samplelib.com/png/sample-alpha-gradient-400x300.png"),
        ("sample-blue-100x75.png", "https://samplelib.com/png/sample-blue-100x75.png"),
        ("sample-green-100x75.png", "https://samplelib.com/png/sample-green-100x75.png"),
    ],
    "videos": [
        ("sample-5s.mp4", "https://samplelib.com/mp4/sample-5s.mp4"),
        ("sample-10s-360p.mp4", "https://samplelib.com/mp4/sample-10s-360p.mp4"),
        ("sample-5s.webm", "https://samplelib.com/webm/sample-5s.webm"),
        ("sample-10s-360p.webm", "https://samplelib.com/webm/sample-10s-360p.webm"),
    ],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kaggle all-in-one trainer for MiddleOut Lattice")
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/middleout-runs/data"))
    p.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/middleout-runs/output"))
    p.add_argument("--release-dir", type=Path, default=Path("/kaggle/working/middleout-runs/release"))
    p.add_argument("--extra-data-dir", type=Path, default=None)
    p.add_argument("--download-neural-sources", action="store_true", default=True)
    p.add_argument("--no-download-neural-sources", action="store_false", dest="download_neural_sources")
    p.add_argument("--model-config", choices=["tiny", "small", "medium"], default="medium")
    p.add_argument("--data-profile", choices=list(PROFILE_SETTINGS.keys()), default="neural")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--best-window", type=int, default=200)
    p.add_argument("--best-min-steps", type=int, default=200)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--shard-size-mb", type=int, default=32)
    p.add_argument("--sample-stride", type=int, default=0)
    p.add_argument("--rebuild-data", action="store_true")
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--auto-launch-ddp", action="store_true", default=True)
    p.add_argument("--no-auto-launch-ddp", action="store_false", dest="auto_launch_ddp")
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--no-compile", action="store_false", dest="compile")
    return p.parse_args()


def is_distributed_env() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def maybe_auto_launch(args: argparse.Namespace) -> None:
    if not args.auto_launch_ddp:
        return
    if is_distributed_env():
        return
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count < 2:
        return
    env = os.environ.copy()
    env["MIDDLEOUT_KAGGLE_LAUNCHED"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={gpu_count}",
        str(Path(__file__).resolve()),
    ] + _args_to_cli(args)
    raise SystemExit(subprocess.call(cmd, env=env, cwd=str(ROOT)))


def _args_to_cli(args: argparse.Namespace) -> list[str]:
    cli: list[str] = []
    for key, value in vars(args).items():
        if key in {"auto_launch_ddp"}:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cli.append(flag)
        elif value is not None:
            cli.extend([flag, str(value)])
    return cli


def init_distributed() -> tuple[int, int, int, bool]:
    if not is_distributed_env():
        return 0, 1, 0, False
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")
    return dist.get_rank(), dist.get_world_size(), local_rank, True


def main_rank(rank: int) -> bool:
    return rank == 0


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "module"):
        model = model.module
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def amp_dtype() -> torch.dtype | None:
    if not torch.cuda.is_available():
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    return torch.float16


def amp_context(dtype: torch.dtype | None):
    if dtype is None or not torch.cuda.is_available():
        return contextlib.nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return torch.cuda.amp.autocast(dtype=dtype)


def make_model(model_config: str, seq_len: int) -> ByteTransformer:
    cfg = {
        "tiny": ModelConfig.tiny(),
        "small": ModelConfig.small(),
        "medium": ModelConfig.medium(),
    }[model_config]
    cfg.context_len = seq_len
    return ByteTransformer(cfg)


def seed_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    exts = {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".ini", ".html", ".css", ".js", ".ts", ".sql", ".sh", ".rst", ".txt", ".csv", ".xml"}
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if "/.git/" in str(path) or "/Trash/" in str(path) or "/__pycache__/" in str(path):
            continue
        if path.suffix.lower() in exts:
            files.append(path)
    return sorted(files)[:256]


def download_neural_sources(data_dir: Path) -> list[Path]:
    neural_dir = data_dir / "neural_sources"
    neural_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    def download_one(item: tuple[str, str]) -> Path | None:
        filename, url = item
        target = neural_dir / filename
        if target.exists():
            return target
        try:
            urllib.request.urlretrieve(url, target)
            return target
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(download_one, item) for group in NEURAL_SEED_SOURCES.values() for item in group]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                downloaded.append(result)
    return downloaded


def sample_payload(kind: str, idx: int) -> tuple[str, bytes]:
    rng = random.Random(1337 + idx * 19 + len(kind) * 41)
    n = idx + 1

    if kind == "text":
        words = [
            "the",
            "and",
            "of",
            "to",
            "in",
            "a",
            "is",
            "for",
            "with",
            "data",
            "model",
            "compress",
            "entropy",
            "byte",
            "stream",
            "token",
            "cache",
            "shard",
            "rank",
            "loss",
            "sequence",
            "attention",
            "checkpoint",
            "lossless",
            "context",
            "throughput",
        ]
        text = " ".join(rng.choice(words) for _ in range(1024))
        return f"text_{n}.txt", text.encode()

    if kind == "pdf":
        payload = bytes(rng.getrandbits(8) for _ in range(4096))
        return f"doc_{n}.pdf", b"%PDF-1.7\n" + payload

    if kind == "code":
        code = f'''def function_{n}(value):
    total = 0
    for i in range(256):
        if i % 2 == 0:
            total += value * i
        elif i % 3 == 0:
            total -= value // (i + 1)
        else:
            total += (value ^ i) & 255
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
            "values": [rng.randint(0, 100) for _ in range(128)],
            "nested": {
                "a": rng.random(),
                "b": rng.choice(["foo", "bar", "baz", "qux"]),
                "c": [{"x": j, "y": j * 2, "z": rng.randint(0, 10)} for j in range(32)],
            },
        }
        return f"data_{n}.json", json.dumps(data, indent=2).encode()

    if kind == "csv":
        rows = ["id,name,value,category,timestamp"]
        for j in range(192):
            rows.append(
                f"{j},item_{j},{rng.randint(0, 1000)},{rng.choice(['A', 'B', 'C'])},"
                f"2026-01-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:00Z"
            )
        return f"data_{n}.csv", "\n".join(rows).encode()

    if kind == "xml":
        values = "\n".join(f"      <value>{rng.randint(0, 100)}</value>" for _ in range(48))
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
        values = "\n".join(f"      - val{j}: {rng.randint(0, 100)}" for j in range(24))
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
        items = "\n".join(f"            <li>Item {j}</li>" for j in range(40))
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
- item four
- item five

This markdown sample trains structure, punctuation, and repetition.

| col A | col B | col C |
| --- | --- | --- |
| one | two | three |
| four | five | six |
"""
        return f"doc_{n}.md", md.encode()

    if kind == "log":
        log = "\n".join(
            f"2026-05-09T11:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z service-{rng.randint(1,12)} "
            f"level={rng.choice(['INFO','WARN','ERROR','DEBUG'])} request_id={rng.randint(1000,9999)} "
            f"status={rng.choice([200,201,400,404,500])} latency_ms={rng.randint(1,1000)}"
            for _ in range(256)
        )
        return f"log_{n}.log", log.encode()

    if kind == "sql":
        inserts = ",\n".join(f"({j}, 'user_{j}', {rng.randint(0, 1000)})" for j in range(48))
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
        prefix = bytes([n % 256]) * 1024
        middle = bytes(rng.getrandbits(8) for _ in range(4096))
        suffix = bytes([rng.randint(0, 255) for _ in range(1024)])
        return f"blob_{n}.bin", prefix + middle + suffix

    if kind == "rst":
        rst = f"""Document {n}
===========

* item 1
* item 2
* item 3

.. note::
   Synthetic reStructuredText for compression training.
"""
        return f"doc_{n}.rst", rst.encode()

    if kind == "sh":
        sh = f"""#!/usr/bin/env bash
set -euo pipefail
value={n}
for i in $(seq 1 64); do
  if (( i % 2 == 0 )); then
    echo "$value:$i:even"
  else
    echo "$value:$i:odd"
  fi
done
"""
        return f"script_{n}.sh", sh.encode()

    if kind == "docker":
        docker = f"""FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
CMD [\"python\", \"app.py\"]
"""
        return f"Dockerfile_{n}", docker.encode()

    if kind == "make":
        make = f"""all: build test

build:
	@echo building {n}

test:
	@echo testing {n}
"""
        return f"Makefile_{n}", make.encode()

    if kind == "unicode":
        text = "\n".join(
            [
                f"emoji_{n}: 😀 😁 😂 🤖 🧠 🚀",
                f"math_{n}: ∑ ∏ ∫ √ ∞ ≈",
                f"scripts_{n}: α β γ δ λ μ π",
                f"text_{n}: résumé naïve jalapeño façade coöperate",
            ]
            * 64
        )
        return f"unicode_{n}.txt", text.encode("utf-8")

    raise ValueError(kind)


def collect_seed_payloads(extra_roots: list[Path], rich_files: list[Path] | None = None) -> list[bytes]:
    payloads: list[bytes] = []
    for root in extra_roots:
        for path in seed_files(root):
            try:
                payloads.append(path.read_bytes())
            except Exception:
                continue
    for file_path in rich_files or []:
        try:
            payloads.append(file_path.read_bytes())
        except Exception:
            continue
    return payloads


def build_corpus_shards(data_dir: Path, profile: str, shard_size_mb: int, rebuild: bool, extra_roots: list[Path], rich_files: list[Path] | None = None) -> Path:
    shard_dir = data_dir / "train_shards"
    if rebuild and shard_dir.exists():
        shutil.rmtree(shard_dir)
    existing = sorted(shard_dir.glob("shard_*.bin"))
    if existing:
        return shard_dir

    settings = PROFILE_SETTINGS[profile]
    shard_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = max(1, shard_size_mb) * 1024 * 1024
    seed_payloads = collect_seed_payloads(extra_roots, rich_files=rich_files)
    if not seed_payloads:
        seed_payloads = [b"middleout lattice\n" * 256]

    manifest = {
        "profile": profile,
        "shards": settings["shards"],
        "shard_size_mb": shard_size_mb,
        "extra_roots": [str(p) for p in extra_roots],
        "rich_files": [str(p) for p in (rich_files or [])],
        "seed_files": len(seed_payloads),
        "kinds": settings["kinds"],
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    rng = random.Random(12345)
    for shard_idx in range(settings["shards"]):
        buf = bytearray()
        sample_idx = 0
        while len(buf) < target_bytes:
            kind = rng.choices(settings["kinds"], weights=settings["weights"], k=1)[0]
            if seed_payloads and rng.random() < 0.45:
                payload = rng.choice(seed_payloads)
                name = f"seed_{sample_idx}.bin"
            else:
                name, payload = sample_payload(kind, shard_idx * 100_000 + sample_idx)
            header = f"<<<FILE kind={kind} name={name} size={len(payload)}>>>\n".encode()
            buf.extend(header)
            buf.extend(payload)
            buf.extend(b"\n")
            sample_idx += 1
        (shard_dir / f"shard_{shard_idx:05d}.bin").write_bytes(bytes(buf))

    return shard_dir


class ShardByteDataset(IterableDataset):
    def __init__(self, shard_dir: Path, seq_len: int, sample_stride: int = 0, shuffle: bool = True):
        self.shard_paths = sorted(shard_dir.glob("shard_*.bin"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shards found in {shard_dir}")
        self.seq_len = seq_len
        self.sample_stride = sample_stride or max(1, seq_len // 2)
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
                del buffer[: self.sample_stride]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y


def maybe_prepare_data(args: argparse.Namespace, rank: int, world_size: int) -> Path:
    shard_dir = args.data_dir / "train_shards"
    exists = any(shard_dir.glob("shard_*.bin"))
    if args.skip_prepare and not exists:
        raise RuntimeError("--skip-prepare was set but no shards exist")
    rich_files: list[Path] = []
    if world_size > 1:
        if main_rank(rank) and (args.rebuild_data or not exists) and not args.skip_prepare:
            extra_roots = [ROOT]
            if args.extra_data_dir:
                extra_roots.append(args.extra_data_dir)
            if args.download_neural_sources:
                rich_files = download_neural_sources(args.data_dir)
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, args.rebuild_data, extra_roots, rich_files=rich_files)
        if dist.is_initialized():
            dist.barrier()
    else:
        if (args.rebuild_data or not exists) and not args.skip_prepare:
            extra_roots = [ROOT]
            if args.extra_data_dir:
                extra_roots.append(args.extra_data_dir)
            if args.download_neural_sources:
                rich_files = download_neural_sources(args.data_dir)
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, args.rebuild_data, extra_roots, rich_files=rich_files)
    return shard_dir


def train_loop(args: argparse.Namespace) -> Path:
    rank, world_size, local_rank, distributed = init_distributed()
    mm = main_rank(rank)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)
    final_model = args.output_dir / "model.pt"
    best_model = args.output_dir / "best_model.pt"
    amp = amp_dtype()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    shard_dir = maybe_prepare_data(args, rank, world_size)

    if mm:
        print(f"DDP world_size={world_size} local_rank={local_rank} amp={amp}")
        print(f"Data: {shard_dir}")

    model = make_model(args.model_config, args.seq_len)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)  # type: ignore[assignment]
        except Exception as exc:
            if mm:
                print(f"compile skipped: {exc}")

    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)

    local_batch = max(1, args.batch_size)
    if mm:
        print(f"batch_size_per_gpu={local_batch} grad_accum={args.grad_accum_steps} seq_len={args.seq_len}")

    dataset = ShardByteDataset(shard_dir, seq_len=args.seq_len, sample_stride=args.sample_stride, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=local_batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warmup = min(1000, max(50, args.max_steps // 10))
        if step < warmup:
            return max(1e-8, step / max(1, warmup))
        progress = min(1.0, (step - warmup) / max(1, args.max_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp == torch.float16))
    actual_model = unwrap(model)

    step = 0
    best_loss = float("inf")
    history: deque[float] = deque(maxlen=max(1, args.best_window))

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        seen = 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with amp_context(amp):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, actual_model.config.vocab_size), y.reshape(-1)) / args.grad_accum_steps
            scaler.scale(loss).backward()

            if (seen + 1) % args.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

                step += 1
                loss_value = float(loss.detach().cpu()) * args.grad_accum_steps
                running += loss_value
                history.append(loss_value)
                avg_loss = running / max(1, step)
                rolling_loss = sum(history) / len(history)
                ppl = math.exp(min(rolling_loss, 10))

                if mm:
                    print(f"epoch={epoch} step={step} loss={avg_loss:.4f} roll={rolling_loss:.4f} ppl={ppl:.2f} lr={optimizer.param_groups[0]['lr']:.2e}")

                if rolling_loss < best_loss and step >= args.best_min_steps:
                    best_loss = rolling_loss
                    save_model(unwrap(model), str(best_model))
                    if mm:
                        print(f"saved best_model.pt")

                if step % args.save_every == 0 and mm:
                    ckpt = args.output_dir / f"checkpoint_step_{step}.pt"
                    save_model(unwrap(model), str(ckpt))
                    print(f"saved {ckpt}")

                if step >= args.max_steps:
                    break

            seen += 1

        if mm:
            epoch_ckpt = args.output_dir / f"checkpoint_epoch_{epoch}.pt"
            save_model(unwrap(model), str(epoch_ckpt))
            print(f"saved {epoch_ckpt}")

        if step >= args.max_steps:
            break

    if mm:
        save_model(unwrap(model), str(final_model))
        print(f"done best_loss={best_loss:.4f}")
        print(f"final model: {final_model}")
        print(f"best model: {best_model}")

    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return best_model if best_model.exists() else final_model


def export_onnx(model_path: Path, output_path: Path, context_len: int) -> Path:
    model = load_model(str(model_path), device="cpu")
    model.eval()
    dummy = torch.randint(0, 256, (1, context_len), dtype=torch.long)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 1: "seq"}, "output": {0: "batch", 1: "seq"}},
        opset_version=17,
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )
    return output_path


def try_fast_benchmark(model_pt: Path, model_onnx: Path, samples: dict[str, bytes], context_len: int) -> dict:
    try:
        from middleout_lattice.fast_inference import FastCompressor
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    rows = []
    try:
        pt = FastCompressor(model_pt, backend="pytorch", device="cpu", context_len=context_len, chunk_size=128)
        onnx = FastCompressor(model_onnx, backend="onnx", device="cpu", context_len=context_len, chunk_size=128)
    except Exception as exc:
        return {"available": False, "error": f"failed to load compressors: {exc}"}

    for name, data in samples.items():
        for label, compressor in [("pt", pt), ("onnx", onnx)]:
            start = time.perf_counter()
            compressed = compressor.compress(data)
            ctime = time.perf_counter() - start
            start = time.perf_counter()
            restored = compressor.decompress(compressed)
            dtime = time.perf_counter() - start
            rows.append(
                {
                    "sample": name,
                    "backend": label,
                    "orig": len(data),
                    "comp": len(compressed),
                    "ratio": len(data) / max(1, len(compressed)),
                    "compress_s": ctime,
                    "decompress_s": dtime,
                    "compress_mb_s": len(data) / max(ctime, 1e-9) / 1e6,
                    "decompress_mb_s": len(data) / max(dtime, 1e-9) / 1e6,
                    "roundtrip": restored == data,
                }
            )
        for label, fn_c, fn_d in [
            ("bz2", lambda d: __import__("bz2").compress(d, compresslevel=9), __import__("bz2").decompress),
            ("gzip", lambda d: gzip.compress(d, compresslevel=9), gzip.decompress),
            ("xz", lambda d: lzma.compress(d, preset=9), lzma.decompress),
        ]:
            start = time.perf_counter()
            compressed = fn_c(data)
            ctime = time.perf_counter() - start
            start = time.perf_counter()
            restored = fn_d(compressed)
            dtime = time.perf_counter() - start
            rows.append(
                {
                    "sample": name,
                    "backend": label,
                    "orig": len(data),
                    "comp": len(compressed),
                    "ratio": len(data) / max(1, len(compressed)),
                    "compress_s": ctime,
                    "decompress_s": dtime,
                    "compress_mb_s": len(data) / max(ctime, 1e-9) / 1e6,
                    "decompress_mb_s": len(data) / max(dtime, 1e-9) / 1e6,
                    "roundtrip": restored == data,
                }
            )

    summary: dict[str, dict[str, object]] = {}
    for backend in ["pt", "onnx", "bz2", "gzip", "xz"]:
        rr = [r for r in rows if r["backend"] == backend]
        if not rr:
            continue
        summary[backend] = {
            "ratio": sum(r["orig"] for r in rr) / max(1, sum(r["comp"] for r in rr)),
            "compress_mb_s": sum(r["orig"] for r in rr) / max(1e-9, sum(r["compress_s"] for r in rr)) / 1e6,
            "decompress_mb_s": sum(r["orig"] for r in rr) / max(1e-9, sum(r["decompress_s"] for r in rr)) / 1e6,
            "ok": all(r["roundtrip"] for r in rr),
        }

    return {"available": True, "rows": rows, "summary": summary}


def export_release(best_model: Path, args: argparse.Namespace) -> Path:
    export_dir = args.release_dir / f"middleout-release-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    export_dir.mkdir(parents=True, exist_ok=True)
    model_pt = export_dir / "model.pt"
    model_onnx = export_dir / "model.onnx"
    shutil.copy2(best_model, model_pt)
    export_onnx(model_pt, model_onnx, args.seq_len)

    model = load_model(str(model_pt), device="cpu")
    metadata = {
        "name": "middleout-lattice-neural",
        "created": datetime.utcnow().isoformat(),
        "model_config": {
            "vocab_size": model.config.vocab_size,
            "context_len": model.config.context_len,
            "embed_dim": model.config.embed_dim,
            "n_layers": model.config.n_layers,
            "n_heads": model.config.n_heads,
            "ff_dim": model.config.ff_dim,
        },
        "params_count": model.count_params(),
        "training": {
            "model_config": args.model_config,
            "data_profile": args.data_profile,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "lr": args.lr,
        },
    }

    sample_text = (ROOT / "README.md").read_bytes() if (ROOT / "README.md").exists() else b"middleout lattice\n" * 128
    sample_code = (ROOT / "scripts" / "train_kaggle.py").read_bytes()
    sample_mixed = sample_text[:8192] + sample_code[:8192]
    samples = {"text": sample_text[:32768], "code": sample_code[:32768], "mixed": sample_mixed[:32768]}
    benchmark = try_fast_benchmark(model_pt, model_onnx, samples, args.seq_len)
    metadata["benchmark"] = benchmark
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (export_dir / "README.md").write_text(
        "# MiddleOut Lattice Release\n\n"
        f"- model: `{model_pt.name}`\n"
        f"- onnx: `{model_onnx.name}`\n"
        f"- seq_len: {args.seq_len}\n"
        f"- data_profile: {args.data_profile}\n"
    )

    archive_path = args.release_dir / f"middleout-release-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(export_dir, arcname=export_dir.name)
    return archive_path


def run(args: argparse.Namespace) -> None:
    best_model = train_loop(args)
    if not best_model.exists():
        best_model = args.output_dir / "model.pt"
    archive = export_release(best_model, args)
    if main_rank(int(os.environ.get("RANK", "0"))):
        print(f"release archive: {archive}")
        print(f"downloadable folder: {archive.parent}")


def main() -> None:
    args = parse_args()
    if os.environ.get("MIDDLEOUT_KAGGLE_LAUNCHED") != "1":
        maybe_auto_launch(args)
    run(args)


if __name__ == "__main__":
    main()
