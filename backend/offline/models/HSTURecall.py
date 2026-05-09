from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelativePositionBias(nn.Module):
    def __init__(self, max_seq_len: int) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.weight = nn.Parameter(torch.zeros(2 * max_seq_len - 1))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device)
        rel_pos = positions[:, None] - positions[None, :]
        rel_pos = rel_pos.clamp(-self.max_seq_len + 1, self.max_seq_len - 1)
        return self.weight[rel_pos + self.max_seq_len - 1]


class HSTUBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        attention_dim: int,
        linear_dim: int,
        max_seq_len: int,
        dropout_rate: float = 0.0,
        enable_relative_bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.attention_dim = attention_dim
        self.linear_dim = linear_dim
        self.norm_x = nn.LayerNorm(d_model, eps=1e-6)
        self.norm_a = nn.LayerNorm(num_heads * linear_dim, eps=1e-6)
        self.uvqk = nn.Linear(
            d_model,
            num_heads * (2 * linear_dim + 2 * attention_dim),
            bias=False,
        )
        self.out = nn.Linear(num_heads * linear_dim, d_model)
        self.dropout = nn.Dropout(dropout_rate)
        self.relative_bias = RelativePositionBias(max_seq_len) if enable_relative_bias else None

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        normed_x = self.norm_x(x)
        projected = F.silu(self.uvqk(normed_x))

        u, v, q, k = torch.split(
            projected,
            [
                self.num_heads * self.linear_dim,
                self.num_heads * self.linear_dim,
                self.num_heads * self.attention_dim,
                self.num_heads * self.attention_dim,
            ],
            dim=-1,
        )

        u = u.view(batch_size, seq_len, self.num_heads, self.linear_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.linear_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.attention_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.attention_dim)

        qk = torch.einsum("bnhd,bmhd->bhnm", q, k)
        if self.relative_bias is not None:
            qk = qk + self.relative_bias(seq_len, x.device).unsqueeze(0).unsqueeze(0)

        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        key_mask = valid_mask[:, None, None, :]
        query_mask = valid_mask[:, None, :, None]
        attn_mask = causal_mask[None, None, :, :] & key_mask & query_mask

        attn = F.silu(qk) / max(seq_len, 1)
        attn = attn.masked_fill(~attn_mask, 0.0)

        attn_output = torch.einsum("bhnm,bmhd->bnhd", attn, v)
        attn_output = attn_output.reshape(batch_size, seq_len, self.num_heads * self.linear_dim)
        gated = u.reshape(batch_size, seq_len, self.num_heads * self.linear_dim) * self.norm_a(attn_output)
        y = self.out(self.dropout(gated)) + x
        return y * valid_mask.unsqueeze(-1).to(y.dtype)


class HSTURecall(nn.Module):
    """HSTU-style sequential recall model.

    The model encodes a user's watched history into one normalized user vector.
    The item embedding table is shared by input tokens and retrieval candidates.
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        num_ratings: int = 0,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        attention_dim: Optional[int] = None,
        linear_dim: Optional[int] = None,
        dropout_rate: float = 0.1,
        temperature: float = 0.05,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.num_ratings = num_ratings
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.attention_dim = attention_dim or d_model // num_heads
        self.linear_dim = linear_dim or d_model // num_heads
        self.temperature = temperature
        self.padding_idx = padding_idx

        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=padding_idx)
        self.rating_embedding = (
            nn.Embedding(num_ratings + 1, d_model, padding_idx=padding_idx)
            if num_ratings > 0
            else None
        )
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.emb_dropout = nn.Dropout(dropout_rate)
        self.blocks = nn.ModuleList(
            [
                HSTUBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    attention_dim=self.attention_dim,
                    linear_dim=self.linear_dim,
                    max_seq_len=max_seq_len,
                    dropout_rate=dropout_rate,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.02)
        if self.rating_embedding is not None:
            nn.init.normal_(self.rating_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        with torch.no_grad():
            self.item_embedding.weight[self.padding_idx].zero_()
            if self.rating_embedding is not None:
                self.rating_embedding.weight[self.padding_idx].zero_()

    def encode_sequence(
        self,
        hist_movie_id: torch.Tensor,
        hist_rating: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = hist_movie_id.shape
        if seq_len > self.max_seq_len:
            hist_movie_id = hist_movie_id[:, -self.max_seq_len :]
            if hist_rating is not None:
                hist_rating = hist_rating[:, -self.max_seq_len :]
            seq_len = self.max_seq_len

        valid_mask = hist_movie_id.ne(self.padding_idx)
        positions = torch.arange(seq_len, device=hist_movie_id.device).unsqueeze(0).expand(batch_size, -1)
        x = self.item_embedding(hist_movie_id)
        if self.rating_embedding is not None:
            if hist_rating is None:
                hist_rating = torch.zeros_like(hist_movie_id)
            hist_rating = hist_rating.clamp(min=0, max=self.num_ratings)
            x = x + self.rating_embedding(hist_rating)
        x = x * math.sqrt(self.d_model)
        x = self.emb_dropout(x + self.position_embedding(positions))
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)

        for block in self.blocks:
            x = block(x, valid_mask)

        x = self.final_norm(x)
        positions = torch.arange(seq_len, device=hist_movie_id.device).unsqueeze(0).expand(batch_size, -1)
        last_indices = (positions * valid_mask.long()).max(dim=1).values
        batch_indices = torch.arange(batch_size, device=hist_movie_id.device)
        user_embeddings = x[batch_indices, last_indices]
        return F.normalize(user_embeddings, p=2, dim=-1)

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_embedding(item_ids), p=2, dim=-1)

    def forward(
        self,
        hist_movie_id: torch.Tensor,
        target_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        hist_rating: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        user_embeddings = self.encode_sequence(hist_movie_id, hist_rating=hist_rating)
        positive_embeddings = self.get_item_embeddings(target_ids).unsqueeze(1)
        negative_embeddings = self.get_item_embeddings(neg_ids)
        candidate_embeddings = torch.cat([positive_embeddings, negative_embeddings], dim=1)
        logits = torch.einsum("bd,bkd->bk", user_embeddings, candidate_embeddings)
        return logits / self.temperature
