#!/usr/bin/env python3
"""
Export weights and create release-ready model package.

This script:
1. Loads a trained model
2. Validates it works correctly
3. Creates a release package with model + metadata
4. Generates benchmark results vs traditional compressors
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import json
import lzma
import os
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

sys = __import__('sys')
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import ByteTransformer, ModelConfig, load_model
from middleout_lattice.neural_codec import compress_with_model, decompress_with_model


@dataclass
class ReleaseMetadata:
    name: str
    version: str
    created: str
    model_config: dict
    params_count: int
    compression_benchmarks: list[dict]
    license: str = "MIT"
    author: str = "MiddleOut Lattice Contributors"
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "created": self.created,
            "model_config": self.model_config,
            "params_count": self.params_count,
            "compression_benchmarks": self.compression_benchmarks,
            "license": self.license,
            "author": self.author,
        }


def validate_model(model: ByteTransformer) -> bool:
    """Validate model works correctly with roundtrip compression."""
    test_data = b"Hello, World! This is a test of the neural compression model." * 100
    
    try:
        compressed = compress_with_model(model, test_data)
        decompressed = decompress_with_model(model, compressed)
        return test_data == decompressed
    except Exception as e:
        print(f"Validation failed: {e}")
        return False


def benchmark_compressors(model: ByteTransformer, test_data: bytes) -> dict:
    """Compare neural model vs traditional compressors."""
    results = {}
    
    # Neural
    try:
        neural_compressed = compress_with_model(model, test_data)
        neural_decompressed = decompress_with_model(model, neural_compressed)
        results["neural"] = {
            "original_bytes": len(test_data),
            "compressed_bytes": len(neural_compressed),
            "ratio": round(len(test_data) / len(neural_compressed), 4),
            "roundtrip_ok": test_data == neural_decompressed,
        }
    except Exception as e:
        results["neural"] = {"error": str(e)}
    
    # bz2
    bz2_compressed = bz2.compress(test_data, compresslevel=9)
    results["bz2"] = {
        "original_bytes": len(test_data),
        "compressed_bytes": len(bz2_compressed),
        "ratio": round(len(test_data) / len(bz2_compressed), 4),
        "roundtrip_ok": bz2.decompress(bz2_compressed) == test_data,
    }
    
    # gzip
    gzip_compressed = gzip.compress(test_data, compresslevel=9)
    results["gzip"] = {
        "original_bytes": len(test_data),
        "compressed_bytes": len(gzip_compressed),
        "ratio": round(len(test_data) / len(gzip_compressed), 4),
        "roundtrip_ok": gzip.decompress(gzip_compressed) == test_data,
    }
    
    # xz/lzma
    xz_compressed = lzma.compress(test_data, preset=9)
    results["xz"] = {
        "original_bytes": len(test_data),
        "compressed_bytes": len(xz_compressed),
        "ratio": round(len(test_data) / len(xz_compressed), 4),
        "roundtrip_ok": lzma.decompress(xz_compressed) == test_data,
    }
    
    return results


def create_release_package(
    model_path: Path,
    output_dir: Path,
    version: str = "0.2.0",
    test_files: list[Path] | None = None,
) -> Path:
    """Create a release-ready package."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = load_model(str(model_path), device="cpu")
    model.eval()
    
    # Validate
    print("Validating model...")
    if not validate_model(model):
        raise RuntimeError("Model validation failed!")
    print("✓ Model validation passed")
    
    # Get model info
    params_count = model.count_params()
    config = model.config
    
    print(f"Model parameters: {params_count:,}")
    print(f"Context length: {config.context_len}")
    print(f"Embedding dimension: {config.embed_dim}")
    print(f"Layers: {config.n_layers}")
    print(f"Heads: {config.n_heads}")
    
    # Run benchmarks
    benchmarks = []
    
    # Default test data
    test_data_samples = {
        "text": b"The quick brown fox jumps over the lazy dog. " * 500,
        "code": b"def hello_world():\n    print('Hello, World!')\n" * 200,
        "json": b'{"key": "value", "number": 123, "nested": {"a": 1, "b": 2}}\n' * 200,
        "mixed": b"Text and code mixed together.\ndef function(): pass\n" * 150,
    }
    
    for name, data in test_data_samples.items():
        print(f"Benchmarking {name}...")
        result = benchmark_compressors(model, data)
        benchmarks.append({
            "data_type": name,
            "data_size": len(data),
            **{k: v.get("ratio", 0) for k, v in result.items() if "ratio" in v},
        })
    
    # Benchmark provided test files
    if test_files:
        for test_file in test_files:
            if test_file.exists():
                print(f"Benchmarking {test_file.name}...")
                data = test_file.read_bytes()
                result = benchmark_compressors(model, data)
                benchmarks.append({
                    "data_type": test_file.suffix,
                    "file_name": test_file.name,
                    "data_size": len(data),
                    **{k: v.get("ratio", 0) for k, v in result.items() if "ratio" in v},
                })
    
    # Create metadata
    metadata = ReleaseMetadata(
        name="middleout-lattice-neural",
        version=version,
        created=datetime.utcnow().isoformat(),
        model_config={
            "vocab_size": config.vocab_size,
            "context_len": config.context_len,
            "embed_dim": config.embed_dim,
            "n_layers": config.n_layers,
            "n_heads": config.n_heads,
            "ff_dim": config.ff_dim,
        },
        params_count=params_count,
        compression_benchmarks=benchmarks,
    )
    
    # Copy model to output
    model_output = output_dir / "model.pt"
    shutil.copy2(model_path, model_output)
    
    # Write metadata
    metadata_output = output_dir / "metadata.json"
    metadata_output.write_text(json.dumps(metadata.to_dict(), indent=2))
    
    # Write README
    readme = f"""# MiddleOut Lattice Neural Compression Model

## Model Information

- **Version**: {version}
- **Parameters**: {params_count:,}
- **Context Length**: {config.context_len}
- **Embedding Dimension**: {config.embed_dim}
- **Layers**: {config.n_layers}
- **Attention Heads**: {config.n_heads}

## Usage

```python
from middleout_lattice.neural import load_model
from middleout_lattice.neural_codec import compress_with_model, decompress_with_model

# Load model
model = load_model('model.pt', device='cuda')
model.eval()

# Compress data
compressed = compress_with_model(model, data)

# Decompress
decompressed = decompress_with_model(model, compressed)

assert data == decompressed  # Lossless!
```

## Benchmarks

| Data Type | Neural | bz2 | gzip | xz |
|-----------|--------|-----|------|-----|
"""
    for b in benchmarks:
        readme += f"| {b.get('data_type', 'unknown')} | {b.get('neural', 0):.2f}x | {b.get('bz2', 0):.2f}x | {b.get('gzip', 0):.2f}x | {b.get('xz', 0):.2f}x |\n"
    
    (output_dir / "README.md").write_text(readme)
    
    # Create archive
    archive_path = output_dir.parent / f"middleout-lattice-model-v{version}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(output_dir, arcname=f"middleout-lattice-model-v{version}")
    
    print(f"\n✓ Release package created: {archive_path}")
    print(f"  Model: {model_output} ({model_output.stat().st_size / 1e6:.1f} MB)")
    print(f"  Metadata: {metadata_output}")
    print(f"  README: {output_dir / 'README.md'}")
    
    return archive_path


def main():
    parser = argparse.ArgumentParser(description="Export weights and create release package")
    parser.add_argument("--model", type=Path, required=True, help="Path to trained model")
    parser.add_argument("--output", type=Path, default=Path("./release"), help="Output directory")
    parser.add_argument("--version", default="0.2.0", help="Version string")
    parser.add_argument("--test-file", action="append", type=Path, help="Test files for benchmarking")
    
    args = parser.parse_args()
    
    create_release_package(
        model_path=args.model,
        output_dir=args.output,
        version=args.version,
        test_files=args.test_file,
    )


if __name__ == "__main__":
    main()
