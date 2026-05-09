"""
Training script for neural compression model.
Optimized for Lightning AI GPUs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

try:
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
    from lightning.pytorch.loggers import TensorBoardLogger
    LIGHTNING_AVAILABLE = True
except ImportError:
    LIGHTNING_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import ByteTransformer, ModelConfig, save_model, load_model, count_parameters


@dataclass
class TrainingConfig:
    data_dir: Path
    output: Path
    model_config: str = "medium"
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    warmup_steps: int = 1000
    max_steps: int = -1
    grad_accum: int = 1
    seq_len: int = -1  # Auto-set from model config
    checkpoint_every: int = 1000
    resume: Optional[Path] = None
    device: str = "cuda"
    use_multi_gpu: bool = True  # Auto-detect and use all GPUs
    
    def model_config_obj(self) -> ModelConfig:
        if self.model_config == "small":
            return ModelConfig.small()
        elif self.model_config == "medium":
            return ModelConfig.medium()
        elif self.model_config == "large":
            return ModelConfig.large()
        else:
            raise ValueError(f"Unknown model config: {self.model_config}")
    
    def get_seq_len(self) -> int:
        """Auto-adjust seq_len from model config if not set."""
        if self.seq_len > 0:
            return self.seq_len
        return self.model_config_obj().context_len
    
    def auto_batch_size(self) -> int:
        """Auto-adjust batch size based on available GPU memory."""
        if not torch.cuda.is_available():
            return self.batch_size
        
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        num_gpus = torch.cuda.device_count()
        
        if self.model_config == "small":
            base_per_gb = 4
        elif self.model_config == "medium":
            base_per_gb = 2
        else:
            base_per_gb = 1
        
        total_batch = int(gpu_mem * base_per_gb * num_gpus)
        return max(1, min(total_batch, self.batch_size))


class ByteDataset(IterableDataset):
    def __init__(
        self,
        data_dir: Path,
        seq_len: int = 2048,
        buffer_size: int = 100000,
        shuffle_files: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.buffer_size = buffer_size
        self.shuffle_files = shuffle_files
        self.files = self._find_files()
    
    def _find_files(self) -> list[Path]:
        shard_dir = self.data_dir / "train_shards"
        shard_files = sorted(shard_dir.glob("shard_*.txt"))
        if shard_files:
            return shard_files
        files = []
        for ext in ["*.txt", "*.md", "*.json", "*.py", "*.js", "*.ts", "*.html", "*.css", "*.c", "*.cpp", "*.h", "*.java", "*.go", "*.rs", "*.sh"]:
            files.extend(self.data_dir.rglob(ext))
        return sorted(files)
    
    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.shuffle_files:
            random.shuffle(self.files)
        
        worker = torch.utils.data.get_worker_info()
        files = self.files
        if worker is not None and len(files) > 1:
            files = files[worker.id::worker.num_workers]
        
        buffer = []
        for file_path in files:
            try:
                data = file_path.read_bytes()
                buffer.extend(data)
                
                while len(buffer) >= self.seq_len + 1:
                    chunk = buffer[:self.seq_len + 1]
                    buffer = buffer[self.seq_len:]
                    x = torch.tensor(chunk[:-1], dtype=torch.long)
                    y = torch.tensor(chunk[1:], dtype=torch.long)
                    yield x, y
            except Exception as e:
                print(f"Warning: failed to read {file_path}: {e}")
                continue
        
        while len(buffer) >= self.seq_len + 1:
            chunk = buffer[:self.seq_len + 1]
            buffer = buffer[self.seq_len:]
            x = torch.tensor(chunk[:-1], dtype=torch.long)
            y = torch.tensor(chunk[1:], dtype=torch.long)
            yield x, y


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def train_epoch(
    model: ByteTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    config: TrainingConfig,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    device = config.device
    
    total_loss = 0.0
    num_batches = 0
    
    actual_model = model.module if isinstance(model, nn.DataParallel) else model
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (x, y) in enumerate(pbar):
        x, y = x.to(device), y.to(device)
        
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, actual_model.config.vocab_size), y.view(-1))
        
        loss = loss / config.grad_accum
        loss.backward()
        
        if (batch_idx + 1) % config.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            global_step += 1
            total_loss += loss.item() * config.grad_accum
            num_batches += 1
            
            perplexity = math.exp(min(total_loss / num_batches, 10))
            pbar.set_postfix(loss=total_loss / num_batches, ppl=perplexity, lr=optimizer.param_groups[0]["lr"])
            
            if global_step % config.checkpoint_every == 0:
                checkpoint_path = config.output.parent / f"checkpoint_step_{global_step}.pt"
                save_model(model, str(checkpoint_path))
                print(f"\nSaved checkpoint to {checkpoint_path}")
        
        if config.max_steps > 0 and global_step >= config.max_steps:
            break
    
    return total_loss / max(1, num_batches), global_step


def train(config: TrainingConfig) -> None:
    print(f"Training config: {config}")
    
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPUs available: {num_gpus}x {gpu_name} ({gpu_mem:.1f} GB each)")
        
        auto_batch = config.auto_batch_size()
        if auto_batch != config.batch_size:
            print(f"Auto-adjusted batch size: {config.batch_size} → {auto_batch}")
            config.batch_size = auto_batch
    
    model_cfg = config.model_config_obj()
    
    seq_len = config.get_seq_len()
    if seq_len != config.seq_len:
        print(f"Auto-adjusted seq_len: {config.seq_len} → {seq_len} (model context_len)")
        config.seq_len = seq_len
    
    print(f"Model config: {model_cfg}")
    print(f"Estimated params: {model_cfg.params_count():,}")
    
    model = ByteTransformer(model_cfg)
    
    if torch.cuda.is_available() and torch.cuda.device_count() > 1 and config.use_multi_gpu:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    
    model.to(device)
    
    print(f"Actual params: {count_parameters(model):,}")
    
    if config.resume and config.resume.exists():
        print(f"Resuming from {config.resume}")
        model = load_model(str(config.resume), device=str(device))
    
    dataset = ByteDataset(config.data_dir, seq_len=config.seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01, betas=(0.9, 0.95))
    
    def lr_lambda(step: int) -> float:
        if step < config.warmup_steps:
            return step / max(1, config.warmup_steps)
        return 1.0
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    config.output.parent.mkdir(parents=True, exist_ok=True)
    
    global_step = 0
    best_loss = float("inf")
    
    for epoch in range(1, config.epochs + 1):
        avg_loss, global_step = train_epoch(
            model, dataloader, optimizer, scheduler, epoch, config, global_step
        )
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_model(model, str(config.output))
            print(f"Saved best model to {config.output} (loss: {avg_loss:.4f})")
        
        checkpoint_path = config.output.parent / f"checkpoint_epoch_{epoch}.pt"
        save_model(model, str(checkpoint_path))
        print(f"Saved epoch checkpoint to {checkpoint_path}")
        
        if config.max_steps > 0 and global_step >= config.max_steps:
            print(f"Reached max steps ({config.max_steps}), stopping")
            break
    
    print(f"Training complete. Best loss: {best_loss:.4f}")
    print(f"Model saved to: {config.output}")


def download_gutenberg(data_dir: Path, count: int = 1000) -> None:
    import subprocess
    
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {count} books from Project Gutenberg...")
    
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/karpathy/char-rnn.git", "/tmp/char-rnn"],
            capture_output=True, text=True
        )
        
        input_path = Path("/tmp/char-rnn/data/tinyshakespeare/input.txt")
        if input_path.exists():
            data = input_path.read_text()
            out_path = data_dir / "tinyshakespeare.txt"
            out_path.write_text(data)
            print(f"Saved tinyshakespeare to {out_path}")
    except Exception as e:
        print(f"Warning: {e}")
    
    print("Downloading from Project Gutenberg mirror...")
    
    base_url = "https://www.gutenberg.org/files/"
    
    books = [
        (11, "alice_in_wonderland.txt"),
        (74, "sherlock_holmes.txt"),
        (98, "tale_of_two_cities.txt"),
        (1342, "pride_and_prejudice.txt"),
        (1661, "sherlock_complete.txt"),
        (2701, "moby_dick.txt"),
        (35, "time_machine.txt"),
        (84, "frankenstein.txt"),
        (1080, "great_expectations.txt"),
        (1184, "count_of_monte_cristo.txt"),
        (1400, "great_gatsby.txt"),
        (1952, "yellow_wallpaper.txt"),
        (2542, "red_badge_of_courage.txt"),
        (3176, "call_of_wild.txt"),
        (46, "jungle_book.txt"),
        (730, "lion_witch_wardrobe.txt"),
        (1268, "art_of_war.txt"),
        (120, "metamorphosis.txt"),
        (1490, "beowulf.txt"),
        (815, "odyssey.txt"),
    ][:count]
    
    for book_id, filename in tqdm(books, desc="Downloading"):
        try:
            url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
            out_path = data_dir / filename
            if out_path.exists():
                continue
            
            urllib.request.urlretrieve(url, str(out_path))
            time.sleep(0.5)
        except Exception as e:
            print(f"Warning: failed to download {book_id}: {e}")
    
    print(f"Downloaded {len(books)} books to {data_dir}")


def prepare_data(data_dir: Path, gutenberg: bool = False, gutenberg_count: int = 1000) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    
    if gutenberg:
        download_gutenberg(data_dir, gutenberg_count)
    
    sample_code = '''
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)

class Node:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None
    
    def insert(self, value):
        if value < self.value:
            if self.left is None:
                self.left = Node(value)
            else:
                self.left.insert(value)
        else:
            if self.right is None:
                self.right = Node(value)
            else:
                self.right.insert(value)

def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1

async def fetch_data(url):
    import aiohttp
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()

# Example JSON data
config = {
    "model": {
        "layers": 8,
        "hidden_size": 512,
        "attention_heads": 8
    },
    "training": {
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 100
    }
}
'''
    
    code_dir = data_dir / "code"
    code_dir.mkdir(exist_ok=True)
    for i in range(100):
        (code_dir / f"sample_{i}.py").write_text(sample_code * (i + 1))
    
    print(f"Prepared data in {data_dir}")
    print(f"Total files: {sum(1 for _ in data_dir.rglob('*') if _.is_file())}")


def benchmark_model(model_path: Path, test_dir: Path) -> dict:
    import bz2
    import gzip
    import lzma
    
    model = load_model(str(model_path), device="cpu")
    model.eval()
    
    from middleout_lattice.neural_codec import compress_with_model, decompress_with_model
    
    results = []
    
    for test_file in sorted(test_dir.rglob("*")):
        if not test_file.is_file():
            continue
        
        data = test_file.read_bytes()
        if len(data) == 0:
            continue
        
        print(f"Benchmarking {test_file.name} ({len(data):,} bytes)...")
        
        row = {
            "file": test_file.name,
            "original_bytes": len(data),
        }
        
        try:
            compressed = compress_with_model(model, data)
            decompressed = decompress_with_model(model, compressed)
            row["neural_bytes"] = len(compressed)
            row["neural_ratio"] = round(len(data) / len(compressed), 4)
            row["neural_ok"] = data == decompressed
        except Exception as e:
            row["neural_error"] = str(e)
        
        row["bz2_bytes"] = len(bz2.compress(data, compresslevel=9))
        row["bz2_ratio"] = round(len(data) / row["bz2_bytes"], 4)
        
        row["gzip_bytes"] = len(gzip.compress(data, compresslevel=9))
        row["gzip_ratio"] = round(len(data) / row["gzip_bytes"], 4)
        
        row["xz_bytes"] = len(lzma.compress(data, preset=9))
        row["xz_ratio"] = round(len(data) / row["xz_bytes"], 4)
        
        results.append(row)
    
    if results:
        print("\n" + "=" * 80)
        print("RESULTS SUMMARY")
        print("=" * 80)
        print(f"{'File':<30} {'Original':>10} {'Neural':>10} {'bz2':>10} {'gzip':>10} {'xz':>10}")
        print("-" * 80)
        for row in results:
            print(f"{row['file']:<30} {row['original_bytes']:>10,} {row.get('neural_bytes', 'N/A'):>10} {row['bz2_bytes']:>10} {row['gzip_bytes']:>10} {row['xz_bytes']:>10}")
        
        totals = {
            "original_bytes": sum(r["original_bytes"] for r in results),
            "neural_bytes": sum(r.get("neural_bytes", r["original_bytes"]) for r in results),
            "bz2_bytes": sum(r["bz2_bytes"] for r in results),
            "gzip_bytes": sum(r["gzip_bytes"] for r in results),
            "xz_bytes": sum(r["xz_bytes"] for r in results),
        }
        print("-" * 80)
        print(f"{'TOTAL':<30} {totals['original_bytes']:>10,} {totals['neural_bytes']:>10,} {totals['bz2_bytes']:>10} {totals['gzip_bytes']:>10} {totals['xz_bytes']:>10}")
        print(f"{'RATIO':<30} {'':<10} {totals['original_bytes']/totals['neural_bytes']:>10.2f} {totals['original_bytes']/totals['bz2_bytes']:>10.2f} {totals['original_bytes']/totals['gzip_bytes']:>10.2f} {totals['original_bytes']/totals['xz_bytes']:>10.2f}")
    
    return {"results": results, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description="Train neural compression model")
    parser.add_argument("--prepare-data", action="store_true", help="Prepare training data")
    parser.add_argument("--train", action="store_true", help="Train model")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark model")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Data directory")
    parser.add_argument("--output", type=Path, default=Path("./checkpoints/model.pt"), help="Output model path")
    parser.add_argument("--model-config", choices=["small", "medium", "large"], default="medium", help="Model size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--resume", type=Path, help="Resume from checkpoint")
    parser.add_argument("--gutenberg", action="store_true", help="Download Gutenberg books")
    parser.add_argument("--gutenberg-count", type=int, default=1000, help="Number of Gutenberg books")
    parser.add_argument("--test-dir", type=Path, help="Test directory for benchmarking")
    
    args = parser.parse_args()
    
    if args.prepare_data:
        prepare_data(args.data_dir, gutenberg=args.gutenberg, gutenberg_count=args.gutenberg_count)
    elif args.train:
        config = TrainingConfig(
            data_dir=args.data_dir,
            output=args.output,
            model_config=args.model_config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seq_len=args.seq_len,
            grad_accum=args.grad_accum,
            device=args.device,
            resume=args.resume,
        )
        train(config)
    elif args.benchmark:
        if not args.output.exists():
            print(f"Model not found: {args.output}")
            return
        if not args.test_dir:
            print("Please specify --test-dir for benchmarking")
            return
        benchmark_model(args.output, args.test_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
