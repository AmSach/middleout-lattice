"""
Neural compression codec using transformer predictions + range coding.
"""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from range_coder import RangeEncoder, RangeDecoder

MAGIC = b"NEUC2"


def _probs_to_cumfreq(probs: np.ndarray, scale: int = 65536) -> list[int]:
    """Convert probabilities to cumulative frequencies for range coding."""
    # Scale probabilities to integers
    freqs = (probs * scale).astype(int)
    freqs = freqs.clip(1)  # Ensure minimum frequency of 1
    
    # Compute cumulative frequencies
    cumFreq = [0]
    for f in freqs:
        cumFreq.append(cumFreq[-1] + int(f))
    
    return cumFreq


def compress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256
) -> bytes:
    """
    Compress data using a probability function.
    
    Args:
        probs_fn: Function that takes context bytes and returns probability distribution (256,)
        data: Data to compress
        context_len: Maximum context length
    
    Returns:
        Compressed data
    """
    # Create temp file for range coder
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name
    
    try:
        encoder = RangeEncoder(tmp_path)
        
        context = bytearray()
        
        for i, byte in enumerate(data):
            # Get context for prediction
            ctx = bytes(context[-context_len:]) if context else b""
            
            # Get probability distribution
            probs = probs_fn(ctx)
            
            # Convert to cumulative frequencies
            cumFreq = _probs_to_cumfreq(probs)
            
            # Encode the byte
            encoder.encode([byte], cumFreq)
            
            context.append(byte)
        
        encoder.close()
        
        # Read compressed data
        with open(tmp_path, 'rb') as f:
            compressed = f.read()
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    # Pack header: original length
    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed


def decompress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256
) -> bytes:
    """
    Decompress data using a probability function.
    
    Args:
        probs_fn: Function that takes context bytes and returns probability distribution (256,)
        data: Compressed data
        context_len: Maximum context length
    
    Returns:
        Decompressed data
    """
    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")
    
    original_len = struct.unpack("<I", data[len(MAGIC):len(MAGIC)+4])[0]
    compressed = data[len(MAGIC)+4:]
    
    # Create temp file for range coder
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name
    
    try:
        # Write compressed data to temp file
        with open(tmp_path, 'wb') as f:
            f.write(compressed)
        
        decoder = RangeDecoder(tmp_path)
        
        context = bytearray()
        output = bytearray()
        
        for _ in range(original_len):
            # Get context for prediction
            ctx = bytes(context[-context_len:]) if context else b""
            
            # Get probability distribution
            probs = probs_fn(ctx)
            
            # Convert to cumulative frequencies
            cumFreq = _probs_to_cumfreq(probs)
            
            # Decode the byte
            byte = decoder.decode(1, cumFreq)[0]
            
            output.append(byte)
            context.append(byte)
        
        decoder.close()
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    return bytes(output)


def compress_with_model(model, data: bytes, context_len: int = 256) -> bytes:
    """Compress data using neural model predictions + range coding."""
    model.eval()
    device = next(model.parameters()).device
    
    # Create temp file for range coder
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name
    
    try:
        encoder = RangeEncoder(tmp_path)
        
        context = []
        
        with torch.no_grad():
            for i, byte in enumerate(data):
                if len(context) >= context_len:
                    idx = torch.tensor([context[-context_len:]], dtype=torch.long, device=device)
                elif context:
                    idx = torch.tensor([context], dtype=torch.long, device=device)
                else:
                    idx = torch.zeros(1, 1, dtype=torch.long, device=device)
                
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).cpu().numpy()
                
                # Convert to cumulative frequencies
                cumFreq = _probs_to_cumfreq(probs)
                
                # Encode the byte
                encoder.encode([byte], cumFreq)
                
                context.append(byte)
        
        encoder.close()
        
        # Read compressed data
        with open(tmp_path, 'rb') as f:
            compressed = f.read()
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    # Pack header: original length
    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed


def decompress_with_model(model, data: bytes, context_len: int = 256) -> bytes:
    """Decompress data using neural model predictions + range decoding."""
    model.eval()
    device = next(model.parameters()).device
    
    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")
    
    original_len = struct.unpack("<I", data[len(MAGIC):len(MAGIC)+4])[0]
    compressed = data[len(MAGIC)+4:]
    
    # Create temp file for range coder
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name
    
    try:
        # Write compressed data to temp file
        with open(tmp_path, 'wb') as f:
            f.write(compressed)
        
        decoder = RangeDecoder(tmp_path)
        
        context = []
        output = bytearray()
        
        with torch.no_grad():
            for _ in range(original_len):
                if len(context) >= context_len:
                    idx = torch.tensor([context[-context_len:]], dtype=torch.long, device=device)
                elif context:
                    idx = torch.tensor([context], dtype=torch.long, device=device)
                else:
                    idx = torch.zeros(1, 1, dtype=torch.long, device=device)
                
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).cpu().numpy()
                
                # Convert to cumulative frequencies
                cumFreq = _probs_to_cumfreq(probs)
                
                # Decode the byte
                byte = decoder.decode(1, cumFreq)[0]
                
                output.append(byte)
                context.append(byte)
        
        decoder.close()
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    return bytes(output)


def compress_file(model, source: Path, target: Path) -> Path:
    """Compress a file using the neural model."""
    data = source.read_bytes()
    compressed = compress_with_model(model, data)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(compressed)
    return target


def decompress_file(model, source: Path, target: Path) -> Path:
    """Decompress a file using the neural model."""
    data = source.read_bytes()
    decompressed = decompress_with_model(model, data)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(decompressed)
    return target


def benchmark(model, data: bytes) -> dict:
    """Benchmark compression performance."""
    import time
    
    start = time.time()
    compressed = compress_with_model(model, data)
    compress_time = time.time() - start
    
    start = time.time()
    decompressed = decompress_with_model(model, compressed)
    decompress_time = time.time() - start
    
    return {
        "original_size": len(data),
        "compressed_size": len(compressed),
        "ratio": round(len(data) / max(1, len(compressed)), 4),
        "roundtrip_ok": data == decompressed,
        "compress_time": compress_time,
        "decompress_time": decompress_time,
    }
