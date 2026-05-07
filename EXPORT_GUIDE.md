# Export and Release Guide

After training on Lightning AI, follow these steps to export weights and prepare for release.

## Step 1: Download Trained Model

From Lightning AI, download your `model.pt` file.

## Step 2: Export Weights Locally

```bash
cd middleout-lattice

# Export with benchmarking
python scripts/export_weights.py \
    --model ./checkpoints/model.pt \
    --output ./release \
    --version 0.2.0 \
    --test-file ./test_data/code.py \
    --test-file ./test_data/text.txt
```

This creates:
- `release/model.pt` - The model weights
- `release/metadata.json` - Model info and benchmarks
- `release/README.md` - Usage instructions
- `middleout-lattice-model-v0.2.0.tar.gz` - Release archive

## Step 3: Share with Zo

Provide Zo with:
1. The trained model file (`model.pt`)
2. The release archive (`middleout-lattice-model-v0.2.0.tar.gz`)
3. Training metadata (epochs, data size, final loss)

Zo will then:
1. Validate the model
2. Create PyPI package
2. Write documentation
3. Prepare GitHub release
4. Create demo page

## Model Validation Checklist

Before sharing, verify:
- [ ] Model loads without errors
- [ ] Compression roundtrip is lossless
- [ ] Compression ratio beats bz2 on test data
- [ ] Model size is reasonable (<500MB)
- [ ] Benchmark results are documented

## Example Validation Script

```python
from middleout_lattice.neural import load_model
from middleout_lattice.neural_codec import compress_with_model, decompress_with_model

# Load model
model = load_model("model.pt", device="cuda")
model.eval()

# Test
data = b"Test data" * 1000
compressed = compress_with_model(model, data)
decompressed = decompress_with_model(model, compressed)

assert data == decompressed, "Roundtrip failed!"
print(f"Compression ratio: {len(data) / len(compressed):.2f}x")
```

## Release Package Structure

```
middleout-lattice-model-v0.2.0/
├── model.pt           # Trained weights
├── metadata.json      # Model info
├── README.md          # Usage guide
└── LICENSE            # MIT
```

## metadata.json Format

```json
{
  "name": "middleout-lattice-neural",
  "version": "0.2.0",
  "created": "2025-05-08T...",
  "model_config": {
    "vocab_size": 256,
    "context_len": 2048,
    "embed_dim": 384,
    "n_layers": 8,
    "n_heads": 6,
    "ff_dim": 1536
  },
  "params_count": 25000000,
  "compression_benchmarks": [
    {
      "data_type": "text",
      "data_size": 100000,
      "neural": 4.5,
      "bz2": 3.2,
      "gzip": 2.8,
      "xz": 3.0
    }
  ]
}
```
