"""
Neural compression model for byte-level lossless compression.
Uses a transformer to predict byte probabilities, then arithmetic coding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 256
    context_len: int = 2048
    embed_dim: int = 384
    n_layers: int = 8
    n_heads: int = 6
    ff_dim: int = 1536
    dropout: float = 0.1
    bias: bool = True
    checkpoint_layers: bool = False
    
    @classmethod
    def tiny(cls) -> "ModelConfig":
        return cls(
            embed_dim=192,
            n_layers=4,
            n_heads=3,
            ff_dim=768,
            context_len=256,
        )
    
    @classmethod
    def small(cls) -> "ModelConfig":
        return cls(
            embed_dim=256,
            n_layers=6,
            n_heads=4,
            ff_dim=1024,
            context_len=1024,
        )
    
    @classmethod
    def medium(cls) -> "ModelConfig":
        return cls(
            embed_dim=384,
            n_layers=8,
            n_heads=6,
            ff_dim=1536,
            context_len=2048,
        )
    
    @classmethod
    def large(cls) -> "ModelConfig":
        return cls(
            embed_dim=512,
            n_layers=12,
            n_heads=8,
            ff_dim=2048,
            context_len=4096,
        )
    
    def params_count(self) -> int:
        embed_params = self.vocab_size * self.embed_dim + self.context_len * self.embed_dim
        head_params = self.vocab_size * self.embed_dim + self.vocab_size
        
        layer_params = 0
        attn_params = 4 * self.embed_dim * self.embed_dim
        ff_params = self.embed_dim * self.ff_dim + self.ff_dim * self.embed_dim
        norm_params = 4 * self.embed_dim
        layer_params = attn_params + ff_params + norm_params
        
        total = embed_params + head_params + self.n_layers * layer_params
        return total


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.embed_dim = config.embed_dim
        self.head_dim = config.embed_dim // config.n_heads
        
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=config.bias)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            
        new_kv_cache = (k, v)
        
        if hasattr(F, "scaled_dot_product_attention"):
            is_causal = (kv_cache is None and T > 1)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=is_causal,
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = q @ k.transpose(-2, -1) * scale
            if kv_cache is None and T > 1:
                mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                attn = attn.masked_fill(mask, torch.finfo(attn.dtype).min)
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            out = attn @ v
        
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out), new_kv_cache


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.ff_dim
        self.gate = nn.Linear(config.embed_dim, hidden, bias=config.bias)
        self.up = nn.Linear(config.embed_dim, hidden, bias=config.bias)
        self.down = nn.Linear(hidden, config.embed_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.ff = SwiGLU(config)
        self.norm1 = RMSNorm(config.embed_dim)
        self.norm2 = RMSNorm(config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, new_kv_cache


class ByteTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        self.embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Embedding(config.context_len, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        self.norm = RMSNorm(config.embed_dim)
        self.head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        
        self.apply(self._init_weights)
        self.head.weight.data.zero_()
    
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
    
    def forward(self, idx: torch.Tensor, use_cache: bool = False, past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None, start_pos: int = 0):
        B, T = idx.shape
        
        pos = torch.arange(start_pos, start_pos + T, dtype=torch.long, device=idx.device)
        x = self.embed(idx) + self.pos_embed(pos)
        x = self.dropout(x)
        
        use_checkpoint = bool(getattr(self.config, "checkpoint_layers", False)) and self.training and torch.is_grad_enabled()
        new_past = [] if use_cache else None
        
        for i, layer in enumerate(self.layers):
            layer_cache = past_key_values[i] if past_key_values is not None else None
            if use_checkpoint:
                # KV caching with checkpointing is typically not supported for inference, but we preserve original logic
                x, _ = checkpoint(layer, x, use_reentrant=False)
            else:
                x, new_cache = layer(x, kv_cache=layer_cache)
                if use_cache:
                    new_past.append(new_cache)
        
        x = self.norm(x)
        logits = self.head(x)
        
        if use_cache:
            return logits, new_past
        return logits
    
    def get_probs(self, idx: torch.Tensor) -> torch.Tensor:
        logits = self.forward(idx)
        return F.softmax(logits, dim=-1)
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 1.0) -> torch.Tensor:
        past_key_values = None
        start_pos = 0
        for _ in range(max_new):
            # If we exceed context_len, we would need to truncate past_key_values. 
            # For simplicity in this demo wrapper, we'll just not use cache if context exceeds window
            if idx.shape[1] > self.config.context_len:
                idx_cond = idx[:, -self.config.context_len:]
                logits = self(idx_cond)
                past_key_values = None
                start_pos = 0
            else:
                if past_key_values is None:
                    logits, past_key_values = self(idx, use_cache=True, start_pos=start_pos)
                    start_pos += idx.shape[1]
                else:
                    logits, past_key_values = self(idx[:, -1:], use_cache=True, past_key_values=past_key_values, start_pos=start_pos)
                    start_pos += 1
            
            if isinstance(logits, tuple):
                logits = logits[0]
            
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
    
    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def count_parameters(model: nn.Module | nn.DataParallel) -> int:
    """Count parameters, handling DataParallel wrapper."""
    if isinstance(model, nn.DataParallel):
        return sum(p.numel() for p in model.module.parameters())
    return sum(p.numel() for p in model.parameters())


def _convert_old_state_dict(state_dict: dict) -> dict:
    """Convert old format state dict (transformer.layers.X) to new format (layers.X)."""
    new_state = {}
    for k, v in state_dict.items():
        # Convert transformer.layers.X to layers.X
        if k.startswith("transformer.layers."):
            new_key = k.replace("transformer.layers.", "layers.")
            new_state[new_key] = v
        else:
            new_state[k] = v
    return new_state


def _detect_old_format(state_dict: dict) -> bool:
    """Check if state dict uses old format with transformer.layers.X prefix."""
    for k in state_dict.keys():
        if k.startswith("transformer.layers."):
            return True
    return False


def load_model(path: str, device: str = "cpu") -> ByteTransformer:
    state_dict = torch.load(path, map_location=device, weights_only=True)
    
    # Convert old format if needed
    if _detect_old_format(state_dict):
        state_dict = _convert_old_state_dict(state_dict)
    
    embed_dim = state_dict["embed.weight"].shape[1]
    context_len = state_dict["pos_embed.weight"].shape[0]
    vocab_size = state_dict["embed.weight"].shape[0]
    
    # Count layers
    n_layers = sum(1 for k in state_dict if k.startswith("layers.") and ".norm1.weight" in k)
    
    # Detect n_heads from attention weights
    if "layers.0.attn.qkv.weight" in state_dict:
        qkv_size = state_dict["layers.0.attn.qkv.weight"].shape[0]
        n_heads = (qkv_size // 3) // (embed_dim // max(1, embed_dim // 64))
        n_heads = max(1, min(n_heads, embed_dim))
    else:
        # Old format with self_attn
        if "layers.0.attn.self_attn.in_proj_weight" in state_dict:
            qkv_size = state_dict["layers.0.attn.self_attn.in_proj_weight"].shape[0]
            n_heads = embed_dim // 64  # Default for old models
        else:
            n_heads = embed_dim // 64
    
    # Detect ff_dim
    if "layers.0.ff.gate.weight" in state_dict:
        ff_dim = state_dict["layers.0.ff.gate.weight"].shape[0]
    elif "layers.0.ff.linear1.weight" in state_dict:
        ff_dim = state_dict["layers.0.ff.linear1.weight"].shape[0]
    else:
        ff_dim = embed_dim * 4
    
    config = ModelConfig(
        vocab_size=vocab_size,
        context_len=context_len,
        embed_dim=embed_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ff_dim=ff_dim,
    )
    
    model = ByteTransformer(config)
    
    # Handle old-style attention (self_attn) vs new-style (qkv)
    converted_state = {}
    for k, v in state_dict.items():
        new_key = k
        # Convert old attention names to new ones
        if ".attn.self_attn.in_proj_weight" in k:
            new_key = k.replace(".attn.self_attn.in_proj_weight", ".attn.qkv.weight")
        elif ".attn.self_attn.in_proj_bias" in k:
            new_key = k.replace(".attn.self_attn.in_proj_bias", ".attn.qkv.bias")
        elif ".attn.self_attn.out_proj.weight" in k:
            new_key = k.replace(".attn.self_attn.out_proj.weight", ".attn.proj.weight")
        elif ".attn.self_attn.out_proj.bias" in k:
            new_key = k.replace(".attn.self_attn.out_proj.bias", ".attn.proj.bias")
        # Convert old FFN names to new ones (linear1/linear2 -> gate/up/down)
        elif ".ff.linear1.weight" in k:
            # Map to gate (part of swiglu)
            new_key = k.replace(".ff.linear1.weight", ".ff.gate.weight")
        elif ".ff.linear1.bias" in k:
            new_key = k.replace(".ff.linear1.bias", ".ff.gate.bias")
        elif ".ff.linear2.weight" in k:
            new_key = k.replace(".ff.linear2.weight", ".ff.down.weight")
        elif ".ff.linear2.bias" in k:
            new_key = k.replace(".ff.linear2.bias", ".ff.down.bias")
        converted_state[new_key] = v
    
    model.load_state_dict(converted_state, strict=False)
    model.eval()
    return model


def save_model(model: ByteTransformer | nn.DataParallel, path: str) -> None:
    """Save model, handling DataParallel wrapper."""
    if isinstance(model, nn.DataParallel):
        torch.save(model.module.state_dict(), path)
    else:
        torch.save(model.state_dict(), path)
