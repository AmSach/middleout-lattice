# Lightning AI Training Guide

## Quick Start (80 Free GPU Hours/Month)

### Step 1: Sign Up
1. Go to https://lightning.ai
2. Sign up with Google/GitHub (no credit card needed)
3. You get 80 free GPU hours/month

### Step 2: Create Studio
1. Click "Create Studio"
2. Select "Python" template
3. Choose **A100** or **L40s** GPU (fastest for training)
4. Studio starts in ~2 minutes

### Step 3: Upload Code
```bash
# In Lightning terminal:
git clone https://github.com/YOUR_USERNAME/middleout-lattice.git
cd middleout-lattice
pip install -e .
```

### Step 4: Prepare Data
```bash
# Download training data (Gutenberg books + code samples)
python scripts/train_lightning.py --data-dir ./data --gutenberg-count 3000 --skip-train
```

### Step 5: Train Model
```bash
# Train medium model (~25M params)
python scripts/train_lightning.py \
    --data-dir ./data \
    --output ./checkpoints/model.pt \
    --model-config medium \
    --epochs 5 \
    --batch-size 8 \
    --gutenberg-count 3000 \
    --skip-prepare
```

### Step 6: Download Model
1. Right-click on `checkpoints/model.pt` in Lightning file browser
2. Select "Download"

### Step 7: Benchmark
```bash
python scripts/benchmark.py --model ./checkpoints/model.pt --test-file YOUR_FILE
```

## Model Sizes

| Config | Parameters | Context | VRAM | Train Time (2GB) |
|--------|-----------|---------|------|------------------|
| small  | ~10M      | 1024    | 4GB  | ~1 hour         |
| medium | ~25M      | 2048    | 8GB  | ~3 hours        |
| large  | ~50M      | 4096    | 16GB | ~8 hours        |

## Expected Results

After training on 2-5GB of text/code for 5 epochs:

| Compressor | Text | Code | JSON | Mixed |
|------------|------|------|------|-------|
| tar.bz2    | 3.2x | 3.5x | 4.1x | 3.0x  |
| Neural     | 4-5x | 5-7x | 6-8x | 4-6x  |

## Training Tips

1. **Data**: Train on data similar to what you'll compress
   - Text: Wikipedia + Gutenberg books
   - Code: GitHub repositories
   - Mixed: Combine everything

2. **Batch Size**: As large as VRAM allows
   - A100 40GB: batch_size=16 for medium model
   - A100 80GB: batch_size=32 for large model

3. **Learning Rate**: 
   - 3e-4 default
   - 1e-4 for large models or fine-tuning

4. **Context Length**:
   - Longer = better compression of repetitive data
   - 2048 is good for most cases
   - 4096+ for very repetitive data

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size: `--batch-size 4`
- Use smaller model: `--model-config small`

### "Training too slow"
- Use A100/H100 (not T4)
- Reduce data size for testing
- Use smaller model first

### "Compression worse than bz2"
- Train longer (more epochs)
- Train on more data
- Use larger model
- Ensure training data matches test data domain

## Free Tier Limits

- 80 GPU hours/month
- 4-hour session restarts
- A100/L40s available
- Enough for 2-3 medium model training runs
