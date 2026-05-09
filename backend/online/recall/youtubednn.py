"""PyTorch YouTubeDNN recall strategy."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import torch

from .base import RecallStrategy
from .resource_manager import RecallResourceManager

logger = logging.getLogger(__name__)


class YouTubeDNNRecallStrategy(RecallStrategy):
    def __init__(self):
        self.resource_manager = RecallResourceManager()

    def preprocess_user(self, user_context: Dict[str, Any], max_hist_len: int = 10) -> Dict[str, torch.Tensor]:
        inputs: Dict[str, torch.Tensor] = {}
        encoders = self.resource_manager.encoders
        device = self.resource_manager.device

        for feature in ["user_id", "gender", "age", "occupation"]:
            raw_val = user_context.get(feature)
            encoded_val = 0
            if feature in encoders and raw_val is not None:
                try:
                    encoded_val = int(encoders[feature].transform([raw_val])[0]) + 1
                except Exception:
                    encoded_val = 0
            inputs[feature] = torch.tensor([encoded_val], dtype=torch.long, device=device)

        zip_feature_name = "zip_code" if "zip_code" in encoders else "zip" if "zip" in encoders else None
        if zip_feature_name is not None:
            raw_zip = user_context.get("zip_code", user_context.get("zip"))
            encoded_zip = 0
            if raw_zip is not None:
                try:
                    encoded_zip = int(encoders[zip_feature_name].transform([raw_zip])[0]) + 1
                except Exception:
                    encoded_zip = 0
            inputs[zip_feature_name] = torch.tensor([encoded_zip], dtype=torch.long, device=device)

        hist_mids_raw = user_context.get("hist_movie_ids", [])
        hist_mids_encoded: List[int] = []
        movie_encoder = encoders.get("movie_id")
        if movie_encoder is not None:
            for mid in hist_mids_raw:
                try:
                    hist_mids_encoded.append(int(movie_encoder.transform([mid])[0]) + 1)
                except Exception:
                    continue

        def pad(seq: List[int], max_len: int) -> List[int]:
            seq = seq[-max_len:]
            return [0] * (max_len - len(seq)) + seq

        inputs["hist_movie_id"] = torch.tensor([pad(hist_mids_encoded, max_hist_len)], dtype=torch.long, device=device)
        inputs["neg_items"] = torch.zeros((1, 1), dtype=torch.long, device=device)
        return inputs

    def _recall_sync(self, user_context: Dict[str, Any], top_k: int = 20) -> List[Dict[str, Any]]:
        try:
            model_inputs = self.preprocess_user(user_context)
            user_emb = self.resource_manager.user_model(model_inputs).detach().cpu().numpy().reshape(-1)
            user_emb = user_emb / (np.linalg.norm(user_emb) + 1e-12)

            if self.resource_manager.item_embeddings is None:
                return []

            scores = np.dot(self.resource_manager.item_embeddings, user_emb)
            top_indices = np.argsort(scores)[::-1][:top_k]

            results = []
            movie_ids = self.resource_manager.movie_ids
            if movie_ids is None:
                logger.error("YouTubeDNN recall movie_ids not loaded")
                return []

            for idx in top_indices:
                if idx < len(movie_ids):
                    results.append(
                        {
                            "movie_id": int(movie_ids[idx]),
                            "score": float(scores[idx]),
                            "recall_type": "youtube_dnn",
                        }
                    )

            logger.info("YouTubeDNN recall returned %s items", len(results))
            return results
        except Exception as exc:
            logger.error("YouTubeDNN recall failed: %s", exc)
            return []

    async def recall(self, user_features: Dict[str, Any], top_k: int = 20) -> List[Dict[str, Any]]:
        return self._recall_sync(user_features, top_k)
