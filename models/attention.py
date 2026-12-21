import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, h: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.h = h
        self.d_model = d_model

        assert d_model % h == 0, "d_model must be divisible by h"
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # For attention visualization
        self.store_attn = False
        self.attn = None

    def reset_parameters(self):
        # Xavier with gain 1/sqrt(2) for Q, K, V
        for linear in (self.w_q, self.w_k, self.w_v):
            nn.init.xavier_uniform_(linear.weight, gain=1 / math.sqrt(2))

        # Plain Xavier for the output projection with a zero bias
        nn.init.xavier_uniform_(self.w_o.weight)
        nn.init.zeros_(self.w_o.bias)

    def forward(self, q, k, v, mask):
        # (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # Query length and key/value length can differ in cross-attention
        b, q_len, _ = query.shape
        k_len = key.shape[1]

        # (batch, len, d_model) -> (batch, h, len, d_k)
        query = query.view(b, q_len, self.h, self.d_k).transpose(1, 2)
        key = key.view(b, k_len, self.h, self.d_k).transpose(1, 2)
        value = value.view(b, k_len, self.h, self.d_k).transpose(1, 2)

        if self.store_attn:
            # (batch, h, q_len, k_len)
            scores = torch.matmul(query / math.sqrt(self.d_k), key.transpose(2, 3))
            if mask is not None:
                scores = scores.masked_fill_(mask == 0, torch.finfo(scores.dtype).min)
            self.attn = scores.softmax(dim=-1)

            # (batch, h, q_len, d_k)
            out = torch.matmul(self.dropout(self.attn), value)
        else:
            # Fused kernel operation
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )

        # (batch, h, q_len, d_k) -> (batch, q_len, d_model) - Back to query shape
        out = out.transpose(1, 2).contiguous().view(b, q_len, self.d_model)
        return self.w_o(out)
