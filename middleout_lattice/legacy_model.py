"""
Legacy model loader for old-format models.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LegacyModelConfig:
    vocab_size: int = 256
    context_len: int = 256
    embed_dim: int = 64
    n_layers: int = 3
    n_heads: int = 4
    ff_dim: int = 128
    dropout: float = 0.0


class LegacyByteTransformer(nn.Module):
    """Legacy transformer architecture matching the old model format."""
    
    def __init__(self, config: LegacyModelConfig):
        super().__init__()
        self.config = config
        
        self.embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Embedding(config.context_len, config.embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        
        self.head = nn.Linear(config.embed_dim, config.vocab_size)
        
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_len, config.context_len)).bool()
        )
    
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.embed(idx) + self.pos_embed(pos)
        
        x = self.transformer(x, mask=~self.causal_mask[:T, :T])
        
        logits = self.head(x)
        return logits
    
    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_legacy_model(path: str, device: str = "cpu") -> LegacyByteTransformer:
    """Load an old-format model."""
    state_dict = torch.load(path, map_location=device, weights_only=False)
    
    # Remove causal_mask if it's a buffer not parameter
    if "causal_mask" in state_dict:
        del state_dict["causal_mask"]
    
    embed_dim = state_dict["embed.weight"].shape[1]
    context_len = state_dict["pos_embed.weight"].shape[0]
    vocab_size = state_dict["embed.weight"].shape[0]
    
    # Count layers from transformer.layers
    n_layers = 0
    for k in state_dict.keys():
        if k.startswith("transformer.layers."):
            parts = k.split(".")
            if len(parts) >= 3:
                try:
                    layer_idx = int(parts[2])
                    n_layers = max(n_layers, layer_idx + 1)
                except ValueError:
                    pass
    
    # Get ff_dim from linear1
    if "transformer.layers.0.linear1.weight" in state_dict:
        ff_dim = state_dict["transformer.layers.0.linear1.weight"].shape[0]
    else:
        ff_dim = embed_dim * 2
    
    # Detect n_heads from self_attn
    if "transformer.layers.0.self_attn.in_proj_weight" in state_dict:
        in_proj_size = state_dict["transformer.layers.0.self_attn.in_proj_weight"].shape[0]
        n_heads = embed_dim // (in_proj_size // (3 * embed_dim))
        n_heads = max(1, min(n_heads, embed_dim // 16))
    else:
        n_heads = embed_dim // 16
    
    config = LegacyModelConfig(
        vocab_size=vocab_size,
        context_len=context_len,
        embed_dim=embed_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ff_dim=ff_dim,
    )
    
    model = LegacyByteTransformer(config)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    return model
