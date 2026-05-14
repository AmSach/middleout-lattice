import argparse
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
PROJECT_ROOT = Path(__file__).parent.parent

from middleout_lattice.neural import ByteTransformer, ModelConfig, save_model
from middleout_lattice.transforms import fast_bwt, mtf_encode, rle_encode
from middleout_lattice.bpe import SimpleBPE

def load_and_preprocess_data(data_dir, use_bwt=True, vocab_size=4096, context_len=256):
    print("Step 1: Reading and Preprocessing Data...")
    raw_data = bytearray()
    
    for root, _, files in os.walk(data_dir):
        for file in files:
            path = os.path.join(root, file)
            try:
                with open(path, "rb") as f:
                    file_data = f.read()
                    if use_bwt and len(file_data) > 0:
                        # Apply BWT, MTF, and RLE
                        bwt_data, _ = fast_bwt(file_data)
                        mtf_data = mtf_encode(bwt_data)
                        rle_data = rle_encode(mtf_data)
                        raw_data.extend(rle_data)
                    else:
                        raw_data.extend(file_data)
            except Exception as e:
                print(f"  Skipped {path}: {e}")
                
    data_bytes = bytes(raw_data)
    print(f"Total raw bytes processed: {len(data_bytes)}")
    
    print(f"Step 2: Training BPE Tokenizer (Vocab size: {vocab_size})...")
    tokenizer = SimpleBPE(vocab_size=vocab_size)
    # We train on a subset if data is too large to save time
    train_subset = data_bytes[:1000000] if len(data_bytes) > 1000000 else data_bytes
    tokenizer.train(train_subset)
    tokenizer.save(str(PROJECT_ROOT / "bpe_tokenizer.json"))
    
    print("Step 3: Tokenizing full dataset (Parallelized)...")
    from multiprocessing import Pool
    chunk_size = 100000
    chunks = [data_bytes[i:i+chunk_size] for i in range(0, len(data_bytes), chunk_size)]
    print(f"  Split dataset into {len(chunks)} chunks for parallel tokenization.")
    
    with Pool() as p:
        tokens_list = p.map(tokenizer.encode, chunks)
    
    tokens = [t for sublist in tokens_list for t in sublist]
    print(f"Reduced {len(data_bytes)} bytes to {len(tokens)} tokens ({(len(tokens)/len(data_bytes))*100:.1f}%)")
    
    # Memory safety: Truncate tokens if dataset is too large
    if len(tokens) > 2000000:
        print("Dataset is very large! Truncating to 2,000,000 tokens to prevent Out of Memory (OOM) errors.")
        tokens = tokens[:2000000]
    
    # Create windows
    print("Step 4: Creating memory-mapped Tensor dataset...")
    x_data, y_data = [], []
    for i in range(0, len(tokens) - context_len, context_len):
        chunk = tokens[i : i + context_len + 1]
        x_data.append(chunk[:-1])
        y_data.append(chunk[1:])
        
    x_tensor = torch.tensor(x_data, dtype=torch.long)
    y_tensor = torch.tensor(y_data, dtype=torch.long)
    
    return TensorDataset(x_tensor, y_tensor), tokenizer

def main():
    parser = argparse.ArgumentParser(description="Ultra-Fast Training with BWT & BPE")
    parser.add_argument("data_dir", type=str, help="Directory containing files")
    parser.add_argument("-o", "--output", type=str, default=str(PROJECT_ROOT / "ultra_model.pt"), help="Path to save tuned model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64, help="Massive batch size for speed")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--vocab_size", type=int, default=1024, help="BPE vocabulary size")
    parser.add_argument("--no_bwt", action="store_true", help="Disable BWT transform")
    
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device}")
    
    dataset, tokenizer = load_and_preprocess_data(
        args.data_dir, 
        use_bwt=not args.no_bwt, 
        vocab_size=args.vocab_size
    )
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=0)
    
    print("Step 5: Initializing new Architecture for BPE...")
    config = ModelConfig(
        vocab_size=args.vocab_size,
        context_len=256,
        embed_dim=256,
        n_layers=4,
        n_heads=4,
        ff_dim=1024
    )
    model = ByteTransformer(config).to(device)
    
    # High Speed PyTorch 2.0 Optimizations
    if hasattr(torch, "compile") and device == "cuda" and os.name != "nt":
        print("Compiling model for extreme speed (Torch 2.x)...")
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"Compilation failed, falling back to eager: {e}")
    elif os.name == "nt":
        print("Skipping torch.compile on Windows (Triton not natively supported).")
            
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    
    print("\n=== Starting Ultra-Fast Training ===")
    model.train()
    
    for epoch in range(args.epochs):
        total_loss = 0
        start_t = time.perf_counter()
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            # Automatic Mixed Precision (AMP) for 2x Speed
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits.view(-1, args.vocab_size), y.view(-1))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits.view(-1, args.vocab_size), y.view(-1))
                loss.backward()
                optimizer.step()
                
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        elapsed = time.perf_counter() - start_t
        print(f"Epoch {epoch+1} completed in {elapsed:.1f}s | Avg Loss: {total_loss/len(dataloader):.4f}")
        
    import torch.nn.utils.prune as prune
    print("Applying Magnitude Pruning (50% sparsity)...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=0.5)
            prune.remove(module, 'weight')
            
    print("Applying INT8 Dynamic Quantization...")
    model.eval()
    model.to("cpu")
    quantized_model = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    
    print(f"Saving ultra-optimized model to {args.output}...")
    save_model(quantized_model, args.output)
    print("Done! You are now equipped with BPE Tokenization + BWT + AMP + INT8 Quantization + Pruning.")

if __name__ == "__main__":
    main()
