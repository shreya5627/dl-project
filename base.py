import math
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_dataset  
from vanilla_mha import MultiHeadAttention


# Attention base

class AttentionBase(nn.Module):
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

# Sinusoidal Positional encoding

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        x = x + self.pe[:, :T]
        return self.dropout(x)


# Encoder / Decoder blocks

#Reference from https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py#L500

class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        attn_impl: Optional[AttentionBase] = None
    ):
        super().__init__()
        self.self_attn = attn_impl or MultiHeadAttention(d_model, num_heads, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(
            src, src, src, #Query, Key, Value - all are same in self attention
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )
        src = self.norm1(src + self.dropout1(attn_out))

        ff = self.linear2(F.relu(self.linear1(src)))
        src = self.norm2(src + self.dropout2(ff))
        return src

#Reference:  https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py#L555

class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        self_attn_impl: Optional[AttentionBase] = None,
        cross_attn_impl: Optional[AttentionBase] = None
    ):
        super().__init__()
        self.self_attn = self_attn_impl or MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = cross_attn_impl or MultiHeadAttention(d_model, num_heads, dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self_attn_out, _ = self.self_attn(
            tgt, tgt, tgt,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask
        )
        tgt = self.norm1(tgt + self.dropout1(self_attn_out))
        
        #Cross-attention: queries from decoder, keys/values from encoder, the key/value is called memory variable
        cross_attn_out, _ = self.cross_attn(
            tgt, memory, memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = self.norm2(tgt + self.dropout2(cross_attn_out))

        ff = self.linear2(F.relu(self.linear1(tgt)))
        tgt = self.norm3(tgt + self.dropout3(ff))
        return tgt


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        attn_impl: Optional[AttentionBase] = None
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, dim_feedforward, dropout, attn_impl)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = src
        for layer in self.layers:
            #Calling the forward itself
            x = layer(x, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        return x

class Decoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        self_attn_impl: Optional[AttentionBase] = None,
        cross_attn_impl: Optional[AttentionBase] = None
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model, num_heads, dim_feedforward, dropout,
                self_attn_impl, cross_attn_impl
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = tgt
        #Another way of writing layer forward call. In simple iterative manner
        for i, layer in enumerate(self.layers):
            layer_input = x
            layer_output = layer(
                layer_input,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            x = layer_output
        return x