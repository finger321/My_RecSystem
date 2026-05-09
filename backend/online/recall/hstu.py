from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import torch

from .base import RecallStrategy
from .resource_manager import HSTURecallResourceManager

logger = logging.getLogger(__name__)


class HSTURecallStrategy(RecallStrategy):
    def __init__(self):
        self.resource_manager = HSTURecallResourceManager()

    def _encode_rating(self, value: Any) -> int:
        try:
            rating = float(value)
        except Exception:
            return 0
        if not rating.is_integer():
            rating = round(rating * 2)
        return max(0, int(rating))

    def preprocess_history(self, user_context: Dict[str, Any], max_hist_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        movie_encoder = self.resource_manager.encoders.get("movie_id")
        hist_movie_ids = user_context.get("hist_movie_ids", [])
        hist_ratings = user_context.get("hist_ratings", [])
        encoded: List[int] = []
        encoded_ratings: List[int] = []
        if movie_encoder is not None:
            for idx, movie_id in enumerate(hist_movie_ids):
                try:
                    encoded.append(int(movie_encoder.transform([str(movie_id)])[0]) + 1)
                except Exception:
                    try:
                        encoded.append(int(movie_encoder.transform([movie_id])[0]) + 1)
                    except Exception:
                        continue
                rating = hist_ratings[idx] if idx < len(hist_ratings) else 0
                encoded_ratings.append(self._encode_rating(rating))

        encoded = encoded[-max_hist_len:]
        encoded_ratings = encoded_ratings[-max_hist_len:]
        encoded = [0] * (max_hist_len - len(encoded)) + encoded
        encoded_ratings = [0] * (max_hist_len - len(encoded_ratings)) + encoded_ratings
        return (
            torch.tensor([encoded], dtype=torch.long, device=self.resource_manager.device),
            torch.tensor([encoded_ratings], dtype=torch.long, device=self.resource_manager.device),
        )

    def _recall_sync(self, user_features: Dict[str, Any], top_k: int) -> List[Dict[str, Any]]:
        if not self.resource_manager.is_ready:
            return []

        model = self.resource_manager.model
        assert model is not None
        hist_movie_id, hist_rating = self.preprocess_history(user_features, model.max_seq_len)
        with torch.no_grad():
            user_embedding = model.encode_sequence(hist_movie_id, hist_rating=hist_rating).cpu().numpy().reshape(-1)

        item_embeddings = self.resource_manager.item_embeddings
        movie_ids = self.resource_manager.movie_ids
        if item_embeddings is None or movie_ids is None:
            return []

        scores = np.dot(item_embeddings, user_embedding)
        seen = set(int(mid) for mid in user_features.get("hist_movie_ids", []))
        candidate_indices = np.argsort(scores)[::-1]
        results = []
        for idx in candidate_indices:
            movie_id = int(movie_ids[idx])
            if movie_id in seen:
                continue
            results.append(
                {
                    "movie_id": movie_id,
                    "score": float(scores[idx]),
                    "recall_type": "hstu",
                }
            )
            if len(results) >= top_k:
                break
        return results

    async def recall(self, user_features: Dict[str, Any], top_k: int = 20) -> List[Dict[str, Any]]:
        try:
            return self._recall_sync(user_features, top_k)
        except Exception as exc:
            logger.error("HSTU recall failed: %s", exc)
            return []
