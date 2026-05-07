#!/usr/bin/env python3
"""
Lightning AI training script for neural compression model.

Usage on Lightning AI:
1. Create a Studio with A100/H100 GPU
2. Upload this repo or clone it
3. Run: python scripts/train_lightning.py

The script will:
- Download training data (Gutenberg books)
- Train the model
- Save checkpoints
- Output the final model path
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.train import prepare_data, train, TrainingConfig, benchmark_model


def main():
    parser = argparse.ArgumentParser(description="Lightning AI training for neural compression")
    parser.add_argument("--data-dir", type=Path, default=Path("/home/workspace/data"))
    parser.add_argument("--output", type=Path, default=Path("/home/workspace/checkpoints/model.pt"))
    parser.add_argument("--model-config", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gutenberg-count", type=int, default=3000)
    parser.add_argument("--skip-prepare", action="store_true", help="Skip data preparation")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark after training")
    parser.add_argument("--test-dir", type=Path, help="Test directory for benchmarking")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LIGHTNING AI NEURAL COMPRESSION TRAINING")
    print("=" * 60)
    print(f"Data dir: {args.data_dir}")
    print(f"Output: {args.output}")
    print(f"Model config: {args.model_config}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Gutenberg count: {args.gutenberg_count}")
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)
    
    # Step 1: Prepare data
    if not args.skip_prepare:
        print("\n[Step 1/3] Preparing training data...")
        prepare_data(args.data_dir, gutenberg=True, gutenberg_count=args.gutenberg_count)
    else:
        print("\n[Step 1/3] Skipping data preparation (--skip-prepare)")
    
    # Step 2: Train
    print("\n[Step 2/3] Training model...")
    config = TrainingConfig(
        data_dir=args.data_dir,
        output=args.output,
        model_config=args.model_config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=3e-4,
        warmup_steps=500,
        checkpoint_every=500,
        device="cuda",
    )
    train(config)
    
    # Step 3: Benchmark (optional)
    if args.benchmark and args.test_dir:
        print("\n[Step 3/3] Benchmarking...")
        benchmark_model(args.output, args.test_dir)
    else:
        print("\n[Step 3/3] Skipping benchmark")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved to: {args.output}")
    print(f"Model size: {args.output.stat().st_size / 1e6:.1f} MB")
    
    # Print instructions
    print("\nTo download the model:")
    print("1. Right-click on the file in the Lightning file browser")
    print("2. Select 'Download'")
    print("\nTo use the model:")
    print("```python")
    print("from middleout_lattice.neural import load_model")
    print("from middleout_lattice.neural_codec import compress_with_model")
    print("")
    print("model = load_model('model.pt', device='cuda')")
    print("compressed = compress_with_model(model, data)")
    print("```")


if __name__ == "__main__":
    main()
