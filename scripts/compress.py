import argparse
import sys
from pathlib import Path
from middleout_lattice.fast_inference import FastCompressor

def main():
    parser = argparse.ArgumentParser(description="Neural Compression CLI")
    parser.add_argument("mode", choices=["compress", "decompress"], help="Mode of operation")
    parser.add_argument("input", type=str, help="Input file path")
    parser.add_argument("-o", "--output", type=str, help="Output file path (default: input + .neuc)")
    parser.add_argument("-m", "--model", type=str, default="best_model.pt", help="Path to the neural model")
    
    args = parser.parse_args()
    
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: {in_path} does not exist.")
        sys.exit(1)
        
    if args.output:
        out_path = Path(args.output)
    else:
        if args.mode == "compress":
            out_path = in_path.with_suffix(in_path.suffix + ".neuc")
        else:
            if in_path.suffix == ".neuc":
                out_path = in_path.with_suffix("")
            else:
                out_path = in_path.with_suffix(".decompressed")
                
    print(f"Loading model from {args.model}...")
    compressor = FastCompressor(args.model, backend="pytorch", device="cpu")
    
    with open(in_path, "rb") as f:
        data = f.read()
        
    print(f"Processing {len(data)} bytes...")
    if args.mode == "compress":
        result = compressor.compress(data)
    else:
        result = compressor.decompress(data)
        
    with open(out_path, "wb") as f:
        f.write(result)
        
    print(f"Saved {len(result)} bytes to {out_path}")

if __name__ == "__main__":
    main()
