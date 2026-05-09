"""DCNv2 ranking strategy."""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from offline.basic.features import SparseFeature
from offline.models.DCNv2 import DCNv2

from .base import RankingStrategy

logger = logging.getLogger(__name__)


class TorchDCNv2RankingModelAdapter:
    """Provide a predict() API around a PyTorch DCNv2 model."""

    def __init__(self, model: DCNv2, device: torch.device):
        self.model = model
        self.device = device

    def predict(self, inputs: Dict[str, np.ndarray], batch_size: int = 256) -> np.ndarray:
        if not inputs:
            return np.array([], dtype=np.float32)

        sample_count = len(next(iter(inputs.values())))
        outputs = []
        self.model.eval()

        with torch.no_grad():
            for start in range(0, sample_count, batch_size):
                end = min(start + batch_size, sample_count)
                batch_inputs = {
                    name: torch.as_tensor(values[start:end], dtype=torch.long, device=self.device)
                    for name, values in inputs.items()
                }
                logits = self.model(batch_inputs)
                outputs.append(torch.sigmoid(logits).detach().cpu().numpy())

        if not outputs:
            return np.array([], dtype=np.float32)
        return np.concatenate(outputs, axis=0).astype(np.float32)


class DCNv2RankingResourceManager:
    """Singleton loader for DCNv2 ranking artifacts."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return

        self.deploy_dir = Path(os.getenv("MODEL_DEPLOY_DIR", "/app/tmp/web_project/deployed_models"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[DCNv2] = None
        self.ranking_model: Optional[TorchDCNv2RankingModelAdapter] = None
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_dict: Dict[str, int] = {}
        self.model_config: Dict[str, Any] = {}

        self.user_features = ["user_id", "gender", "age", "occupation", "zip_code"]
        self.item_features = ["movie_id", "genres", "isAdult", "startYear"]
        self.all_features = self.user_features + self.item_features

        self._resources_loaded = False
        self.initialized = True

    def _ensure_resources_loaded(self):
        if not self._resources_loaded:
            self.load_resources()
            self._resources_loaded = True

    def _load_vocab(self):
        vocab_path = "/app/deployed/ranking/vocab_dict.pkl"
        logger.info("Loading DCNv2 ranking vocab: %s", vocab_path)
        with open(vocab_path, "rb") as f:
            vocab_dict = pickle.load(f)

        for feature_name, classes in vocab_dict.items():
            encoder = LabelEncoder()
            encoder.classes_ = classes if isinstance(classes, np.ndarray) else np.asarray(classes)
            self.encoders[feature_name] = encoder

    def _load_feature_dict(self):
        feature_dict_path = "/app/deployed/ranking/feature_dict.pkl"
        logger.info("Loading DCNv2 ranking feature dict: %s", feature_dict_path)
        with open(feature_dict_path, "rb") as f:
            self.feature_dict = pickle.load(f)

    def _get_active_model_path(self) -> Path:
        return Path("/app/deployed/model/ranking/v1/ranking_model.pth")

    def _build_model(self, model_config: Optional[Dict[str, Any]] = None) -> DCNv2:
        model_config = model_config or {}
        feature_names = model_config.get("feature_names", self.all_features)
        embed_dim = model_config.get("embed_dim", 16)
        missing = [name for name in feature_names if name not in self.feature_dict]
        if missing:
            raise ValueError(f"ranking feature_dict is missing required features: {missing}")

        features = [
            SparseFeature(name, vocab_size=self.feature_dict[name], embed_dim=embed_dim)
            for name in feature_names
        ]
        return DCNv2(
            features=features,
            cross_num_layers=model_config.get("cross_num_layers", 3),
            mlp_params=model_config.get("mlp_params", {"hidden_dims": [256, 128, 64], "dropout_rate": 0.2}),
        )

    def _load_ranking_model(self):
        model_path = self._get_active_model_path()
        logger.info("Loading DCNv2 ranking model: %s", model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"DCNv2 ranking model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.model_config = checkpoint.get("model_config", {})
            state_dict = checkpoint["state_dict"]
        else:
            self.model_config = {}
            state_dict = checkpoint

        model = self._build_model(self.model_config).to(self.device)
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model
        self.ranking_model = TorchDCNv2RankingModelAdapter(model, self.device)

    def load_resources(self):
        self._load_vocab()
        self._load_feature_dict()
        self._load_ranking_model()
        logger.info("DCNv2 ranking resources loaded successfully")

    def encode_feature(self, feature_name: str, value: Any) -> int:
        self._ensure_resources_loaded()
        if value is None:
            return 0

        encoder = self.encoders.get(feature_name)
        if encoder is None:
            return 0

        try:
            if isinstance(value, (int, float)) and encoder.classes_.dtype.kind in ("U", "S", "O"):
                value = str(int(value) if isinstance(value, float) else value)
            elif isinstance(value, str) and encoder.classes_.dtype.kind in ("i", "f"):
                value = int(value) if value.isdigit() else 0

            if value in encoder.classes_:
                return int(encoder.transform([value])[0]) + 1
        except Exception as exc:
            logger.debug("Failed to encode %s=%s: %s", feature_name, value, exc)

        return 0

    @property
    def is_ready(self) -> bool:
        try:
            self._ensure_resources_loaded()
        except Exception as exc:
            logger.warning("DCNv2 ranking is not ready: %s", exc)
            return False
        return self.ranking_model is not None and len(self.encoders) > 0


class DCNv2RankingStrategy(RankingStrategy):
    """DCNv2 ranking strategy."""

    def __init__(self):
        self.resource_manager = DCNv2RankingResourceManager()

    @property
    def name(self) -> str:
        return "dcnv2"

    @property
    def is_ready(self) -> bool:
        return self.resource_manager.is_ready

    def _prepare_batch_inputs(
        self,
        user_features: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        rm = self.resource_manager
        batch_size = len(candidates)
        inputs = {}

        for feat in rm.user_features:
            encoded_val = rm.encode_feature(feat, user_features.get(feat))
            inputs[feat] = np.full(batch_size, encoded_val, dtype=np.int32)

        for feat in rm.item_features:
            encoded_values = []
            for candidate in candidates:
                raw_val = candidate.get(feat)
                if feat == "movie_id":
                    raw_val = candidate.get("movie_id")
                elif feat == "startYear":
                    raw_val = candidate.get("startYear", candidate.get("year"))
                elif feat == "genres" and isinstance(raw_val, list):
                    raw_val = raw_val[0] if raw_val else None

                encoded_values.append(rm.encode_feature(feat, raw_val))
            inputs[feat] = np.asarray(encoded_values, dtype=np.int32)

        return inputs

    def _rank_sync(
        self,
        user_features: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        inputs = self._prepare_batch_inputs(user_features, candidates)
        assert self.resource_manager.ranking_model is not None
        predictions = self.resource_manager.ranking_model.predict(
            inputs,
            batch_size=min(len(candidates), 256),
        )
        if predictions.ndim > 1:
            predictions = predictions.flatten()

        ranked_results = []
        for i, candidate in enumerate(candidates):
            ranked_results.append(
                {
                    "movie_id": candidate["movie_id"],
                    "score": float(predictions[i]),
                    "recall_score": candidate.get("score", 0.0),
                    "recall_type": candidate.get("recall_type", "unknown"),
                }
            )

        ranked_results.sort(key=lambda x: x["score"], reverse=True)
        logger.info("DCNv2 ranked %s candidates", len(ranked_results))
        return ranked_results

    async def rank(
        self,
        user_features: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not self.is_ready:
            logger.warning("DCNv2 model is not ready, returning candidates unchanged")
            return candidates
        if not candidates:
            return []

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._rank_sync, user_features, candidates)
