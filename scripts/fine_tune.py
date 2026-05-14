import argparse
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Add parent directory to path to find middleout_lattice
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import ByteTransformer, load_model

def download_kaggle_dataset(dataset_slug, download_dir):
    print(f"Attempting to download Kaggle dataset: {dataset_slug}")
    try:
        import kaggle
        os.makedirs(download_dir, exist_ok=True)
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset_slug, path=download_dir, unzip=True)
        print("[OK] Dataset downloaded and unzipped successfully.")
    except ImportError:
        print("Error: The 'kaggle' python package is not installed.")
        print("Please run: C:\\Python312\\python.exe -m pip install kaggle")
        sys.exit(1)
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        print("Make sure you have your 'kaggle.json' token placed in ~/.kaggle/")
        sys.exit(1)

class BinaryDataset(Dataset):
    def __init__(self, data_dir, context_len=512):
        self.context_len = context_len
        self.data = []
        
        for root, _, files in os.walk(data_dir):
            for file in files:
                path = os.path.join(root, file)
                try:
                    with open(path, "rb") as f:
                        file_data = f.read()
                        if len(file_data) >= context_len:
                            # Split file into chunks
                            for i in range(0, len(file_data) - context_len + 1, context_len):
                                self.data.append(file_data[i : i + context_len])
                        else:
                            # Pad small files with zeros
                            padded = file_data + b'\x00' * (context_len - len(file_data))
                            self.data.append(padded)
                except Exception as e:
                    print(f"Skipping {path}: {e}")
                    
        print(f"Loaded {len(self.data)} chunks of size {context_len}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        # Convert bytes to long tensor
        x = torch.tensor(list(chunk[:-1]), dtype=torch.long)
        y = torch.tensor(list(chunk[1:]), dtype=torch.long)
        return x, y

def main():
    parser = argparse.ArgumentParser(description="Fine-tune the model on your data")
    parser.add_argument("data_dir", type=str, help="Directory containing files to train on")
    parser.add_argument("-m", "--model", type=str, default="best_model.pt", help="Path to base model")
    parser.add_argument("-o", "--output", type=str, default="best_model_tuned.pt", help="Path to save tuned model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--compress_target", type=str, help="Path to a file to compress immediately after training")
    parser.add_argument("--kaggle_dataset", type=str, help="Kaggle dataset slug (e.g., 'rtatman/english-word-frequency')")
    
    args = parser.parse_args()
    
    # Handle Kaggle download if requested
    if args.kaggle_dataset:
        download_kaggle_dataset(args.kaggle_dataset, args.data_dir)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device=device)
    model.to(device)
    model.train()
    
    dataset = BinaryDataset(args.data_dir, context_len=model.config.context_len)
    if len(dataset) == 0:
        print("No valid data found.")
        return
        
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(args.epochs):
        total_loss = 0
        # Add tqdm progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            
            loss = criterion(logits.view(-1, 256), y.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        print(f"Epoch {epoch+1}/{args.epochs}, Avg Loss: {total_loss/len(dataloader):.4f}")
        
        # Frequent Backup: Save model after every epoch
        backup_path = f"{args.output}.backup_epoch_{epoch+1}"
        torch.save(model.state_dict(), backup_path)
        print(f"Backup saved to {backup_path}")
        
    print(f"Saving final tuned model to {args.output}...")
    torch.save(model.state_dict(), args.output)
    print("Done!")
    
    # Direct Workflow: Compress a file immediately after training if requested
    if args.compress_target:
        print(f"\n=== Starting Direct Compression Workflow ===")
        print(f"Compressing {args.compress_target} using the newly tuned model...")
        
        from adaptive_compressor import OrderNAdaptiveCompressor
        
        # We need to initialize the compressor with the tuned model
        # Since OrderNAdaptiveCompressor loads from path, we use the final saved output
        compressor = OrderNAdaptiveCompressor(args.output, backend="pytorch", device=device)
        
        with open(args.compress_target, "rb") as f:
            target_data = f.read()
            
        start_t = time.perf_counter()
        compressed_data = compressor.compress(target_data)
        elapsed = time.perf_counter() - start_t
        
        out_path = args.compress_target + ".topol_adaptive"
        with open(out_path, "wb") as f:
            f.write(compressed_data)
            
        print(f"[OK] Compressed file saved to {out_path}")
        print(f"  Original Size: {len(target_data)} bytes")
        print(f"  Compressed Size: {len(compressed_data)} bytes")
        print(f"  Ratio: {len(target_data)/len(compressed_data):.2f}x")
        print(f"  Time: {elapsed:.2f}s")

if __name__ == "__main__":
    main()
