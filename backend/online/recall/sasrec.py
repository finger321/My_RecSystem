from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from .base import RecallStrategy
from .resource_manager import SASRecRecallResourceManager

logger = logging.getLogger(__name__)


class SASRecRecallStrategy(RecallStrategy):
    def __init__(self):
        self.resource_manager = SASRecRecallResourceManager()

    @staticmethod
    def _normalize_value(value: Any) -> Any:
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    def _encode_value(self, feature_name: str, value: Any) -> int:
        encoder = self.resource_manager.encoders.get(feature_name)
        if encoder is None:
            return 0

        normalized = self._normalize_value(value)
        candidates = (normalized, str(normalized))
        for candidate in candidates:
            try:
                return int(encoder.transform([candidate])[0]) + 1
            except Exception:
                continue
        return 0

    def preprocess_history(self, user_context: Dict[str, Any], max_hist_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        movie_encoder = self.resource_manager.encoders.get("movie_id")
        hist_movie_ids = user_context.get("hist_movie_ids", [])
        hist_ratings = user_context.get("hist_ratings", [])
        encoded_movies: List[int] = []
        encoded_ratings: List[int] = []

        if movie_encoder is not None:
            for idx, movie_id in enumerate(hist_movie_ids):
                encoded_movie = self._encode_value("movie_id", movie_id)
                if encoded_movie == 0:
                    continue

                encoded_movies.append(encoded_movie)
                rating = hist_ratings[idx] if idx < len(hist_ratings) else 0
                encoded_ratings.append(self._encode_value("rating", rating))

        encoded_movies = encoded_movies[-max_hist_len:]
        encoded_ratings = encoded_ratings[-max_hist_len:]
        pad_len = max_hist_len - len(encoded_movies)
        encoded_movies = [0] * pad_len + encoded_movies
        encoded_ratings = [0] * pad_len + encoded_ratings
        return (
            torch.tensor([encoded_movies], dtype=torch.long, device=self.resource_manager.device),
            torch.tensor([encoded_ratings], dtype=torch.long, device=self.resource_manager.device),
        )

    def _recall_sync(self, user_features: Dict[str, Any], top_k: int) -> List[Dict[str, Any]]:
        if not self.resource_manager.is_ready:
            return []

        model = self.resource_manager.model
        assert model is not None
        hist_movie_id, hist_rating = self.preprocess_history(user_features, model.max_seq_len)
        if not torch.any(hist_movie_id.ne(0)):
            return []

        with torch.no_grad():
            user_embedding = model.encode_sequence(hist_movie_id, hist_rating).cpu().numpy().reshape(-1)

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
                    "recall_type": "sasrec",
                }
            )
            if len(results) >= top_k:
                break

        logger.info("SASRec recall returned %s items", len(results))
        return results

    async def recall(self, user_features: Dict[str, Any], top_k: int = 20) -> List[Dict[str, Any]]:
        try:
            return self._recall_sync(user_features, top_k)
        except Exception as exc:
            logger.error("SASRec recall failed: %s", exc)
            return []
