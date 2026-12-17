# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import torch
import torch.nn as nn


class DecoderLayer(nn.Module):
    """
    DETR-like decoder layer:
      - self-attn over queries
      - cross-attn: queries attend to memory (image tokens)
      - FFN
    Pre-norm + residuals.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        query_pos=None,
        memory_pos=None,
        return_cross_attn=False,
    ):
        """
        tgt:    [Ptot, Q, D]
        memory: [Ptot, N, D]
        query_pos:  [1 or Ptot, Q, D] (optional)
        memory_pos: [1 or Ptot, N, D] (optional)

        If return_cross_attn=True, also returns cross-attention weights:
          attn_w: [Ptot, Q, N] averaged over heads (if average_attn_weights=True).
        """

        # ---- Self-attn over queries ----
        q = k = self.norm1(tgt)
        if query_pos is not None:
            q = q + query_pos
            k = k + query_pos
        tgt2, _ = self.self_attn(
            q,
            k,
            value=self.norm1(tgt),
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        tgt = tgt + self.drop(tgt2)

        # ---- Cross-attn: queries attend to memory ----
        q = self.norm2(tgt)
        if query_pos is not None:
            q = q + query_pos

        k = self.norm2(memory)  # (or norm on memory separately; this is fine to start)
        v = memory
        if memory_pos is not None:
            k = k + memory_pos

        tgt2, attn_w = self.cross_attn(
            q,
            k,
            v,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=return_cross_attn,
            average_attn_weights=True,  # -> [Ptot, Q, N]
        )
        tgt = tgt + self.drop(tgt2)

        # ---- FFN ----
        tgt2 = self.ffn(self.norm3(tgt))
        tgt = tgt + self.drop(tgt2)

        if return_cross_attn:
            return tgt, attn_w
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, layer: nn.Module, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                layer
                if i == 0
                else type(layer)(
                    d_model=layer.self_attn.embed_dim,
                    nhead=layer.self_attn.num_heads,
                    dim_feedforward=layer.ffn[0].out_features,
                    dropout=layer.drop.p if isinstance(layer.drop, nn.Dropout) else 0.0,
                )
                for i in range(num_layers)
            ]
        )

    def forward(
        self, tgt, memory, query_pos=None, memory_pos=None, return_cross_attn=False
    ):
        cross_attns = []
        for lyr in self.layers:
            if return_cross_attn:
                tgt, attn_w = lyr(
                    tgt,
                    memory,
                    query_pos=query_pos,
                    memory_pos=memory_pos,
                    return_cross_attn=True,
                )
                cross_attns.append(attn_w)  # each: [Ptot, Q, N]
            else:
                tgt = lyr(tgt, memory, query_pos=query_pos, memory_pos=memory_pos)

        if return_cross_attn:
            # stack: [L, Ptot, Q, N]
            return tgt, torch.stack(cross_attns, dim=0)
        return tgt
