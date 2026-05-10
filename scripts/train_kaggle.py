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
import time
from collections import deque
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
        "weights": [8, 6, 3, 2, 2, 1, 2, 2, 2, 1, 1],
        "kinds": ["text", "code", "json", "csv", "log", "bin", "pdf", "xlsx", "png", "mp4", "webm"],
    },
    "balanced": {
        "shards": 8,
        "weights": [8, 7, 4, 4, 3, 3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 1, 2, 2, 2, 1, 1],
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
            "pdf",
            "xlsx",
            "png",
            "mp4",
            "webm",
        ],
    },
    "full": {
        "shards": 12,
        "weights": [10, 9, 5, 5, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 2, 2, 2, 1, 1, 3, 3, 3, 3, 2, 2],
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
            "pdf",
            "xlsx",
            "png",
            "mp4",
            "webm",
        ],
    },
}

DEFAULT_SEED_ROOTS = [Path("/kaggle/input"), Path("/kaggle/working"), ROOT]
SUPPORTED_SEED_EXTS = {
    ".py",
    ".md",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".sql",
    ".sh",
    ".rst",
    ".txt",
    ".csv",
    ".xml",
    ".pdf",
    ".xlsx",
    ".xls",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".webm",
    ".mov",
    ".avi",
    ".mkv",
    ".wav",
    ".flac",
    ".docx",
    ".pptx",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Neural-only Kaggle trainer for MiddleOut Lattice")
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/middleout-runs/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/middleout-runs/output"))
    parser.add_argument("--release-dir", type=Path, default=Path("/kaggle/working/middleout-runs/release"))
    parser.add_argument("--seed-root", action="append", type=Path, default=[], help="Extra root to scan for seed files; can be passed multiple times.")
    parser.add_argument("--model-config", choices=["tiny", "small", "medium", "large"], default="medium")
    parser.add_argument("--data-profile", choices=list(PROFILE_SETTINGS.keys()), default="full")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=12000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--best-window", type=int, default=200)
    parser.add_argument("--best-min-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--shard-size-mb", type=int, default=16)
    parser.add_argument("--sample-stride", type=int, default=0)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--auto-launch-ddp", action="store_true", default=True)
    parser.add_argument("--no-auto-launch-ddp", action="store_false", dest="auto_launch_ddp")
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--no-compile", action="store_false", dest="compile")
    return parser.parse_args()


def is_distributed_env() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def maybe_auto_launch(args: argparse.Namespace) -> None:
    if not args.auto_launch_ddp or is_distributed_env():
        return
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count < 2:
        return
    gpu_count = min(gpu_count, 2)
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
        if key == "auto_launch_ddp":
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cli.append(flag)
        elif value is not None:
            if isinstance(value, list):
                for item in value:
                    cli.extend([flag, str(item)])
            else:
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
        "large": ModelConfig.large(),
    }[model_config]
    cfg.context_len = seq_len
    cfg.checkpoint_layers = True
    return ByteTransformer(cfg)


def seed_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if "/.git/" in str(path) or "/Trash/" in str(path) or "/__pycache__/" in str(path):
            continue
        if path.suffix.lower() in SUPPORTED_SEED_EXTS:
            files.append(path)
    return sorted(files)[:256]


def collect_seed_payloads(roots: list[Path]) -> list[bytes]:
    payloads: list[bytes] = []
    for root in roots:
        for path in seed_files(root):
            try:
                payloads.append(path.read_bytes())
            except Exception:
                continue
    return payloads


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
        body = [
            b"%PDF-1.7\n",
            f"{n} 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".encode(),
            f"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n".encode(),
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n".encode(),
            b"stream\n",
            bytes(rng.getrandbits(8) for _ in range(1024)),
            b"\nendstream\nendobj\ntrailer << /Root 1 0 R >>\nstartxref\n123\n%%EOF\n",
        ]
        return f"doc_{n}.pdf", b"".join(body)

    if kind == "xlsx":
        xml = f"""<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<worksheet><sheetData><row r=\"1\"><c t=\"str\"><v>item_{n}</v></c></row></sheetData></worksheet>\n"""
        payload = b"PK\x03\x04" + xml.encode() + b"[Content_Types].xmlxl/workbook.xmlxl/worksheets/sheet1.xml"
        return f"sheet_{n}.xlsx", payload

    if kind == "png":
        payload = bytearray(b"\x89PNG\r\n\x1a\n")
        payload.extend(b"IHDR")
        payload.extend((rng.randint(64, 512)).to_bytes(4, "big"))
        payload.extend((rng.randint(64, 512)).to_bytes(4, "big"))
        payload.extend(b"\x08\x06\x00\x00\x00")
        payload.extend(b"IDAT")
        payload.extend(bytes(rng.getrandbits(8) for _ in range(2048)))
        payload.extend(b"IEND")
        return f"image_{n}.png", bytes(payload)

    if kind == "mp4":
        payload = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(rng.getrandbits(8) for _ in range(4096))
        return f"video_{n}.mp4", payload

    if kind == "webm":
        payload = b"\x1A\x45\xDF\xA3" + bytes(rng.getrandbits(8) for _ in range(4096))
        return f"video_{n}.webm", payload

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
        xml = f"""<root>\n  <item id=\"{n}\">\n    <name>item_{n}</name>\n    <values>\n{values}\n    </values>\n  </item>\n</root>\n"""
        return f"data_{n}.xml", xml.encode()

    if kind == "yaml":
        values = "\n".join(f"      - val{j}: {rng.randint(0, 100)}" for j in range(24))
        yaml = f"""version: \"1.0\"\nconfig:\n  id: {n}\n  name: item_{n}\n  settings:\n    enabled: {rng.choice(['true', 'false'])}\n    count: {rng.randint(1, 100)}\n    values:\n{values}\n"""
        return f"config_{n}.yaml", yaml.encode()

    if kind == "toml":
        toml = f"""[database]\nserver = \"192.168.{rng.randint(1,255)}.{rng.randint(1,255)}\"\nport = {rng.randint(1024, 65535)}\nname = \"db_{n}\"\n\n[cache]\nenabled = {rng.choice(['true', 'false'])}\nttl = {rng.randint(60, 3600)}\n\n[[items]]\nid = {n}\nname = \"item_{n}\"\n"""
        return f"config_{n}.toml", toml.encode()

    if kind == "ini":
        ini = f"""[section_{n}]\nkey1 = value_{n}\nkey2 = {rng.randint(1, 100)}\nkey3 = {rng.choice(['true', 'false'])}\n\n[database]\nhost = localhost\nport = {rng.randint(1024, 65535)}\n"""
        return f"config_{n}.ini", ini.encode()

    if kind == "html":
        items = "\n".join(f"            <li>Item {j}</li>" for j in range(40))
        html = f"""<!DOCTYPE html>\n<html>\n<head>\n    <title>Page {n}</title>\n</head>\n<body>\n    <h1>Item {n}</h1>\n    <div class=\"container\">\n        <p>Content for item {n}</p>\n        <ul>\n{items}\n        </ul>\n    </div>\n</body>\n</html>\n"""
        return f"page_{n}.html", html.encode()

    if kind == "css":
        css = f""".container-{n} {{\n    width: {rng.randint(100, 1000)}px;\n    height: {rng.randint(100, 800)}px;\n    background-color: #{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x};\n    margin: {rng.randint(0, 50)}px;\n    padding: {rng.randint(0, 20)}px;\n}}\n\n.item-{n} {{\n    display: flex;\n    flex-direction: {rng.choice(['row', 'column'])};\n    justify-content: {rng.choice(['center', 'flex-start', 'flex-end'])};\n}}\n"""
        return f"style_{n}.css", css.encode()

    if kind == "js":
        js = f"""export function reduce{n}(values) {{\n  let total = 0;\n  for (const value of values) {{\n    total += value * {rng.randint(1, 5)};\n  }}\n  return total;\n}}\n"""
        return f"script_{n}.js", js.encode()

    if kind == "ts":
        ts = f"""export type Item{n} = {{\n  id: number;\n  name: string;\n  score: number;\n}};\n\nexport function makeItem{n}(id: number): Item{n} {{\n  return {{ id, name: `item-${{id}}`, score: id * {rng.randint(2, 9)} }};\n}}\n"""
        return f"script_{n}.ts", ts.encode()

    if kind == "md":
        md = f"""# Document {n}\n\n- item one\n- item two\n- item three\n- item four\n- item five\n\nThis markdown sample trains structure, punctuation, and repetition.\n\n| col A | col B | col C |\n| --- | --- | --- |\n| one | two | three |\n| four | five | six |\n"""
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
        sql = f"""CREATE TABLE users_{n} (\n    id INTEGER PRIMARY KEY,\n    name TEXT,\n    score INTEGER\n);\n\nINSERT INTO users_{n} (id, name, score) VALUES\n{inserts};\n\nSELECT * FROM users_{n} WHERE score > {rng.randint(10, 100)};\n"""
        return f"query_{n}.sql", sql.encode()

    if kind == "bin":
        prefix = bytes([n % 256]) * 1024
        middle = bytes(rng.getrandbits(8) for _ in range(4096))
        suffix = bytes([rng.randint(0, 255) for _ in range(1024)])
        return f"blob_{n}.bin", prefix + middle + suffix

    if kind == "rst":
        rst = f"""Document {n}\n===========\n\n* item 1\n* item 2\n* item 3\n\n.. note::\n   Synthetic reStructuredText for compression training.\n"""
        return f"doc_{n}.rst", rst.encode()

    if kind == "sh":
        sh = f"""#!/usr/bin/env bash\nset -euo pipefail\nvalue={n}\nfor i in $(seq 1 64); do\n  if (( i % 2 == 0 )); then\n    echo \"$value:$i:even\"\n  else\n    echo \"$value:$i:odd\"\n  fi\ndone\n"""
        return f"script_{n}.sh", sh.encode()

    if kind == "docker":
        docker = f"""FROM python:3.12-slim\nWORKDIR /app\nCOPY . /app\nRUN pip install --no-cache-dir -r requirements.txt\nCMD [\"python\", \"app.py\"]\n"""
        return f"Dockerfile_{n}", docker.encode()

    if kind == "make":
        make = f"""all: build test\n\nbuild:\n\t@echo building {n}\n\ntest:\n\t@echo testing {n}\n"""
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


def build_corpus_shards(data_dir: Path, profile: str, shard_size_mb: int, rebuild: bool, seed_roots: list[Path]) -> Path:
    shard_dir = data_dir / "train_shards"
    if rebuild and shard_dir.exists():
        shutil.rmtree(shard_dir)
    if any(shard_dir.glob("shard_*.bin")):
        return shard_dir

    settings = PROFILE_SETTINGS[profile]
    shard_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = max(1, shard_size_mb) * 1024 * 1024
    seed_payloads = collect_seed_payloads(seed_roots)
    if not seed_payloads:
        seed_payloads = [b"middleout lattice\n" * 256]

    manifest = {
        "profile": profile,
        "shards": settings["shards"],
        "shard_size_mb": shard_size_mb,
        "seed_files": len(seed_payloads),
        "seed_roots": [str(p) for p in seed_roots],
        "kinds": settings["kinds"],
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    rng = random.Random(12345)
    for shard_idx in range(settings["shards"]):
        buf = bytearray()
        sample_idx = 0
        while len(buf) < target_bytes:
            kind = rng.choices(settings["kinds"], weights=settings["weights"], k=1)[0]
            if seed_payloads and rng.random() < 0.65:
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
        worker = get_worker_info()
        if worker is not None:
            paths = paths[worker.id::worker.num_workers]
        while True:
            if dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                ranked = paths[rank::world_size] or paths
            else:
                ranked = paths
            if self.shuffle:
                random.shuffle(ranked)

            for path in ranked:
                try:
                    buffer = bytearray(path.read_bytes())
                except Exception:
                    continue
                cursor = 0
                while cursor + self.seq_len + 1 <= len(buffer):
                    chunk = buffer[cursor : cursor + self.seq_len + 1]
                    cursor += self.sample_stride
                    if cursor <= 0:
                        cursor = self.seq_len // 2 or 1
                    x = torch.tensor(chunk[:-1], dtype=torch.long)
                    y = torch.tensor(chunk[1:], dtype=torch.long)
                    yield x, y


def maybe_prepare_data(args: argparse.Namespace, rank: int, world_size: int) -> Path:
    shard_dir = args.data_dir / "train_shards"
    exists = any(shard_dir.glob("shard_*.bin"))
    if args.skip_prepare and not exists:
        raise RuntimeError("--skip-prepare was set but no shards exist")

    seed_roots = [ROOT, *args.seed_root]
    if world_size > 1:
        if main_rank(rank) and (args.rebuild_data or not exists) and not args.skip_prepare:
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, args.rebuild_data, seed_roots)
        if dist.is_initialized():
            dist.barrier()
    else:
        if (args.rebuild_data or not exists) and not args.skip_prepare:
            build_corpus_shards(args.data_dir, args.data_profile, args.shard_size_mb, args.rebuild_data, seed_roots)
    return shard_dir


def train_loop(args: argparse.Namespace) -> Path:
    rank, world_size, local_rank, distributed = init_distributed()
    main = main_rank(rank)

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

    if main:
        print(f"DDP world_size={world_size} local_rank={local_rank} amp={amp}")
        print(f"Data: {shard_dir}")

    model = make_model(args.model_config, args.seq_len)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)  # type: ignore[assignment]
        except Exception as exc:
            if main:
                print(f"compile skipped: {exc}")

    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=False, **ddp_kwargs)

    local_batch = max(1, args.batch_size)
    if main:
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

                if main:
                    print(f"epoch={epoch} step={step} loss={avg_loss:.4f} roll={rolling_loss:.4f} ppl={ppl:.2f} lr={optimizer.param_groups[0]['lr']:.2e}")

                if rolling_loss < best_loss and step >= args.best_min_steps:
                    best_loss = rolling_loss
                    save_model(unwrap(model), str(best_model))
                    if main:
                        print("saved best_model.pt")

                if step % args.save_every == 0 and main:
                    ckpt = args.output_dir / f"checkpoint_step_{step}.pt"
                    save_model(unwrap(model), str(ckpt))
                    print(f"saved {ckpt}")

                if step >= args.max_steps:
                    break

            seen += 1

        if main:
            epoch_ckpt = args.output_dir / f"checkpoint_epoch_{epoch}.pt"
            save_model(unwrap(model), str(epoch_ckpt))
            print(f"saved {epoch_ckpt}")

        if step >= args.max_steps:
            break

    if main:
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
            "checkpoint_layers": getattr(model.config, "checkpoint_layers", False),
        },
        "params_count": model.count_params(),
        "training": {
            "neural_only": True,
            "chunked_parallel": True,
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
    metadata["benchmark"] = try_fast_benchmark(model_pt, model_onnx, samples, args.seq_len)

    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (export_dir / "README.md").write_text(
        "# MiddleOut Lattice Release\n\n"
        f"- model: `{model_pt.name}`\n"
        f"- onnx: `{model_onnx.name}`\n"
        f"- seq_len: {args.seq_len}\n"
        f"- data_profile: {args.data_profile}\n"
        f"- mode: neural-only\n"
        f"- training: chunked parallel prefix-context codec\n"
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
