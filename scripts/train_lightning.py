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


def get_default_output():
    """Get default output path based on environment."""
    script_dir = Path(__file__).parent.parent.resolve()
    return script_dir / "checkpoints" / "model.pt"


def get_default_data_dir():
    """Get default data directory based on environment."""
    script_dir = Path(__file__).parent.parent.resolve()
    return script_dir / "data"


def main():
    parser = argparse.ArgumentParser(description="Lightning AI training for neural compression")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-config", choices=["tiny", "small", "medium", "large"], default="large")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gutenberg-count", type=int, default=5000)
    parser.add_argument("--include-code", action="store_true", default=False, help="Include code datasets")
    parser.add_argument("--include-json", action="store_true", default=False, help="Include JSON datasets")
    parser.add_argument("--include-synthetic", action="store_true", default=True, help="Include synthetic data")
    parser.add_argument("--synthetic-count", type=int, default=2000, help="Number of synthetic files")
    parser.add_argument("--skip-prepare", action="store_true", help="Skip data preparation")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark after training")
    parser.add_argument("--test-dir", type=Path, help="Test directory for benchmarking")
    
    args = parser.parse_args()
    
    # Set defaults based on current directory
    if args.data_dir is None:
        args.data_dir = get_default_data_dir()
    if args.output is None:
        args.output = get_default_output()
    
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
        
        # Use enhanced data preparation
        import subprocess
        import sys
        
        cmd = [
            sys.executable,
            str(Path(__file__).parent / "prepare_data.py"),
            "--data-dir", str(args.data_dir),
            "--gutenberg-count", str(args.gutenberg_count),
        ]
        
        # Add code/json/synthetic data
        if args.include_code:
            cmd.append("--code")
        if args.include_json:
            cmd.append("--json")
        if args.include_synthetic:
            cmd.extend(["--synthetic", "--synthetic-count", str(args.synthetic_count)])
        
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print("Warning: Data preparation had issues, continuing...")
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
