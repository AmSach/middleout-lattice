import time
import struct
import tempfile
import os
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from range_coder import RangeEncoder, RangeDecoder
from middleout_lattice.fast_inference import FastCompressor, _auto_tune_settings
from middleout_lattice.neural_codec import _probs_to_cumfreq

class OrderNAdaptiveCompressor(FastCompressor):
    """
    MiddleOut-Lattice: Order-N Dynamic Online Adaptation.
    
    This is the advanced version of the adaptive model. Instead of just looking
    at the single previous byte, it tracks contexts of length up to N (e.g., 4 or 8).
    
    It combines the deep generalization of the Transformer with the rapid, 
    deterministic online learning of an N-gram frequency table. 
    This allows it to learn complex binary structures and specific schemas 
    on the fly, pushing past the limits of static compression.
    """
    def __init__(self, model_path: str, backend: str = "pytorch", device: str = "cpu", order: int = 4):
        super().__init__(model_path, backend, device)
        self.order = order
        self.learning_rate = 0.05
        
    def compress(self, data: bytes) -> bytes:
        self.context_len, self.chunk_size = _auto_tune_settings(len(data), self._config)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            tmp_path = f.name
            
        try:
            encoder = RangeEncoder(tmp_path)
            context = []
            
            # Order-N Adaptation Table
            # Maps tuple of N bytes -> array of 256 adjustments
            local_adj = collections.defaultdict(lambda: np.zeros(256, dtype=np.float32))
            
            i = 0
            while i < len(data):
                chunk = list(data[i : i + self.chunk_size])
                prefix = context[-self.context_len :]
                
                if prefix:
                    seq = prefix + chunk
                    start_pos = len(prefix) - 1
                else:
                    seq = [0] + chunk
                    start_pos = 0
                    
                logits = self._predict_logits_matrix(seq)
                probs_matrix = F.softmax(torch.from_numpy(logits if logits.ndim == 2 else logits[0]), dim=-1).numpy()
                
                for j, byte in enumerate(chunk):
                    p_neural = probs_matrix[start_pos + j].copy()
                    
                    # Apply Order-N adaptation
                    current_ctx = tuple(context[-self.order:]) if len(context) >= self.order else tuple(context)
                    
                    if current_ctx in local_adj:
                        p_adapted = p_neural + local_adj[current_ctx]
                        p_adapted = np.clip(p_adapted, 1e-6, 1.0)
                        p_adapted /= p_adapted.sum()
                    else:
                        p_adapted = p_neural
                        
                    encoder.encode([byte], _probs_to_cumfreq(p_adapted))
                    
                    # Update the adaptation table (Hebbian Learning)
                    target = np.zeros(256, dtype=np.float32)
                    target[byte] = 1.0
                    error = target - p_adapted
                    local_adj[current_ctx] += self.learning_rate * error
                        
                    context.append(byte)
                    
                if len(context) > self.context_len:
                    context = context[-self.context_len :]
                i += len(chunk)
                
            encoder.close()
            with open(tmp_path, "rb") as f:
                compressed = f.read()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
                
        header = struct.pack("<I", len(data))
        return b"ORDNA" + header + compressed

    def decompress(self, compressed: bytes) -> bytes:
        MAGIC = b"ORDNA"
        if not compressed.startswith(MAGIC):
            raise ValueError("invalid order-n adaptive archive")
            
        original_len = struct.unpack("<I", compressed[len(MAGIC) : len(MAGIC) + 4])[0]
        self.context_len, self.chunk_size = _auto_tune_settings(original_len, self._config)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            tmp_path = f.name
            
        try:
            with open(tmp_path, "wb") as f:
                f.write(compressed[len(MAGIC) + 4 :])
                
            decoder = RangeDecoder(tmp_path)
            output = bytearray()
            context = []
            
            local_adj = collections.defaultdict(lambda: np.zeros(256, dtype=np.float32))
            
            with torch.inference_mode():
                i = 0
                while i < original_len:
                    chunk_len = min(self.chunk_size, original_len - i)
                    prefix = context[-self.context_len :]
                    
                    if prefix:
                        seq = prefix.copy()
                        start_pos = 0
                        past_key_values = None
                    else:
                        seq = [0]
                        start_pos = 0
                        past_key_values = None
                        
                    for j in range(chunk_len):
                        if past_key_values is None:
                            logits, past_key_values = self.model(torch.tensor([seq], dtype=torch.long, device=self.device), use_cache=True, start_pos=start_pos)
                            start_pos += len(seq)
                        else:
                            logits, past_key_values = self.model(torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device), use_cache=True, past_key_values=past_key_values, start_pos=start_pos)
                            start_pos += 1
                            
                        p_neural = F.softmax(logits[0, -1], dim=-1).cpu().numpy()
                        
                        current_ctx = tuple(context[-self.order:]) if len(context) >= self.order else tuple(context)
                        
                        if current_ctx in local_adj:
                            p_adapted = p_neural + local_adj[current_ctx]
                            p_adapted = np.clip(p_adapted, 1e-6, 1.0)
                            p_adapted /= p_adapted.sum()
                        else:
                            p_adapted = p_neural
                            
                        byte = decoder.decode(1, _probs_to_cumfreq(p_adapted))[0]
                        output.append(byte)
                        seq.append(byte)
                        
                        # Update the adaptation table
                        target = np.zeros(256, dtype=np.float32)
                        target[byte] = 1.0
                        error = target - p_adapted
                        local_adj[current_ctx] += self.learning_rate * error
                            
                        context.append(byte)
                        
                    if len(context) > self.context_len:
                        context = context[-self.context_len :]
                    i += chunk_len
                    
            decoder.close()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
                
        return bytes(output)
