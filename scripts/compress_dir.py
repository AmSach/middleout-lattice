import os
import sys
import argparse
from pathlib import Path
import torch

# Ensure we can import from middleout_lattice
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import load_model
from middleout_lattice.neural_codec import compress_file

def main():
    parser = argparse.ArgumentParser(description="Compress directory using Neural Codec")
    parser.add_argument("dir_path", type=str, help="Directory to compress")
    parser.add_argument("--model", type=str, default="ultra_model.pt", help="Path to model")
    args = parser.parse_args()
    
    dir_path = Path(args.dir_path)
    if not dir_path.exists():
        print(f"Error: Directory {dir_path} does not exist.")
        sys.exit(1)
        
    model_path = Path(args.model)
    if not model_path.exists():
        # Try finding it in project root
        model_path = Path(__file__).parent.parent / args.model
        
    print(f"Loading model from {model_path}...")
    try:
        model = load_model(str(model_path), device="cuda" if torch.cuda.is_available() else "cpu")
    except Exception as e:
        print(f"Failed to load model on GPU, trying CPU. Error: {e}")
        model = load_model(str(model_path), device="cpu")
        
    print(f"Compressing files in {dir_path}...")
    
    for root, _, files in os.walk(dir_path):
        for file in files:
            if file.endswith(".neuc") or file == model_path.name:
                continue
            file_path = Path(root) / file
            print(f"Compressing {file_path}...")
            try:
                target = compress_file(model, file_path)
                print(f"  -> Saved to {target}")
            except Exception as e:
                print(f"  Failed to compress {file_path}: {e}")

if __name__ == "__main__":
    main()
