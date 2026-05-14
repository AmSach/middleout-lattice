import argparse
import os
import sys
from pathlib import Path
import torch

# Add parent directory to path to find middleout_lattice
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import load_model

def quantize_model(input_path: str, output_path: str):
    print(f"Loading model from {input_path}...")
    # Load model on CPU
    model = load_model(input_path, device="cpu")
    model.eval()
    
    # We apply dynamic quantization to the Linear layers
    # This converts float32 weights to int8 weights dynamically during inference
    print("Applying Dynamic INT8 Quantization...")
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {torch.nn.Linear}, 
        dtype=torch.qint8
    )
    
    # Save the quantized model
    print(f"Saving quantized model to {output_path}...")
    torch.save(quantized_model.state_dict(), output_path)
    
    # Compare sizes
    orig_size = os.path.getsize(input_path) / (1024 * 1024)
    new_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[OK] Quantization complete!")
    print(f"  Original Size : {orig_size:.2f} MB")
    print(f"  Quantized Size: {new_size:.2f} MB")
    print(f"  Reduction     : {(1 - new_size/orig_size)*100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize Neural Compressor Model to INT8")
    parser.add_argument("input", type=str, help="Path to the trained .pt model")
    parser.add_argument("-o", "--output", type=str, help="Path to save the quantized model (default: input_8bit.pt)")
    
    args = parser.parse_args()
    
    if args.output:
        out_path = args.output
    else:
        in_path = Path(args.input)
        out_path = str(in_path.with_name(f"{in_path.stem}_8bit{in_path.suffix}"))
        
    quantize_model(args.input, out_path)
