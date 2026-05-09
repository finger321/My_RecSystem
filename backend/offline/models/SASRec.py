from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SASRecBlock(nn.Module):
    """One SASRec Transformer block with causal self-attention."""

    def __init__(self, d_model: int, num_heads: int, dropout_rate: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout_rate)
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout_rate),
        )

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.attention_norm(x)
        attn_output, _ = self.attention(
            normed,
            normed,
            normed,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + self.attention_dropout(attn_output)
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + self.ffn(self.ffn_norm(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class SASRec(nn.Module):
    """Self-attentive sequential recall model.

    The model encodes a user's recent item sequence into a normalized vector.
    Retrieval uses the shared item embedding table, so online recall can score
    candidates with a dot product against exported item embeddings.
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        num_ratings: int = 0,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout_rate: float = 0.2,
        temperature: float = 0.05,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.num_ratings = num_ratings
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.temperature = temperature
        self.padding_idx = padding_idx

        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=padding_idx)
        self.rating_embedding = (
            nn.Embedding(num_ratings + 1, d_model, padding_idx=padding_idx)
            if num_ratings > 0
            else None
        )
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.embedding_dropout = nn.Dropout(dropout_rate)
        self.blocks = nn.ModuleList(
            [SASRecBlock(d_model=d_model, num_heads=num_heads, dropout_rate=dropout_rate) for _ in range(num_layers)]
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

    def encode_sequence(self, hist_movie_id: torch.Tensor, hist_rating: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len = hist_movie_id.shape
        if seq_len > self.max_seq_len:
            hist_movie_id = hist_movie_id[:, -self.max_seq_len :]
            if hist_rating is not None:
                hist_rating = hist_rating[:, -self.max_seq_len :]
            seq_len = self.max_seq_len

        valid_mask = hist_movie_id.ne(self.padding_idx)
        positions = torch.arange(seq_len, device=hist_movie_id.device).unsqueeze(0).expand(batch_size, -1)
        x = self.item_embedding(hist_movie_id) * math.sqrt(self.d_model)
        if self.rating_embedding is not None:
            if hist_rating is None:
                hist_rating = torch.zeros_like(hist_movie_id)
            x = x + self.rating_embedding(hist_rating)
        x = self.embedding_dropout(x + self.position_embedding(positions))
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=hist_movie_id.device),
            diagonal=1,
        )
        for block in self.blocks:
            x = block(x, causal_mask=causal_mask, valid_mask=valid_mask)

        x = self.final_norm(x)
        seq_positions = torch.arange(seq_len, device=hist_movie_id.device).unsqueeze(0).expand(batch_size, -1)
        last_indices = (seq_positions * valid_mask.long()).max(dim=1).values
        batch_indices = torch.arange(batch_size, device=hist_movie_id.device)
        user_embeddings = x[batch_indices, last_indices]
        return F.normalize(user_embeddings, p=2, dim=-1)

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_embedding(item_ids), p=2, dim=-1)

    def score_items(
        self,
        hist_movie_id: torch.Tensor,
        candidate_ids: torch.Tensor,
        hist_rating: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_embeddings = self.encode_sequence(hist_movie_id, hist_rating)
        candidate_embeddings = self.get_item_embeddings(candidate_ids)
        logits = torch.sum(user_embeddings * candidate_embeddings, dim=-1)
        return logits / self.temperature

    def forward(
        self,
        hist_movie_id: torch.Tensor,
        target_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        hist_rating: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_embeddings = self.encode_sequence(hist_movie_id, hist_rating)
        positive_embeddings = self.get_item_embeddings(target_ids).unsqueeze(1)
        negative_embeddings = self.get_item_embeddings(neg_ids)
        candidate_embeddings = torch.cat([positive_embeddings, negative_embeddings], dim=1)
        logits = torch.einsum("bd,bkd->bk", user_embeddings, candidate_embeddings)
        return logits / self.temperature
