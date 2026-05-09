"""PyTorch-based ranking resource manager."""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from offline.basic.features import SparseFeature
from offline.models.Deepfm import DeepFM

logger = logging.getLogger(__name__)


class TorchRankingModelAdapter:
    """Provide a Keras-like predict() API around a PyTorch model."""

    def __init__(self, model: DeepFM, device: torch.device):
        self.model = model
        self.device = device

    def predict(self, inputs: Dict[str, np.ndarray], verbose: int = 0, batch_size: int = 256) -> np.ndarray:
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
                batch_pred = self.model(batch_inputs)
                outputs.append(batch_pred.detach().cpu().numpy())

        if not outputs:
            return np.array([], dtype=np.float32)

        return np.concatenate(outputs, axis=0).astype(np.float32)


class RankingResourceManager:
    """Singleton that loads PyTorch ranking assets on demand."""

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

        self.model: Optional[DeepFM] = None
        self.ranking_model: Optional[TorchRankingModelAdapter] = None
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_dict: Dict[str, int] = {}
        self.model_config: Dict[str, Any] = {}

        self.user_features = ["user_id", "gender", "age", "occupation", "zip_code"]
        self.item_features = ["movie_id", "genres"]
        self.all_features = self.user_features + self.item_features

        self._resources_loaded = False
        self.initialized = True

    def _ensure_resources_loaded(self):
        if not self._resources_loaded:
            self.load_resources()
            self._resources_loaded = True

    def _load_vocab(self):
        vocab_path = "/app/deployed/ranking/vocab_dict.pkl"
        logger.info("Loading ranking vocab: %s", vocab_path)

        with open(vocab_path, "rb") as f:
            vocab_dict = pickle.load(f)

        for feature_name, classes in vocab_dict.items():
            le = LabelEncoder()
            le.classes_ = classes if isinstance(classes, np.ndarray) else np.array(classes)
            self.encoders[feature_name] = le

    def _load_feature_dict(self):
        feature_dict_path = "/app/deployed/ranking/feature_dict.pkl"
        logger.info("Loading ranking feature dict: %s", feature_dict_path)

        with open(feature_dict_path, "rb") as f:
            self.feature_dict = pickle.load(f)



    def _get_active_model_path(self) -> Path:
        # active_json_path = self.deploy_dir / "model" / "ranking" / "active.json"
        # default_rel_path = "model/ranking/v1/ranking_model.pth"

        # if active_json_path.exists():
        #     with open(active_json_path, "r", encoding="utf-8") as f:
        #         version_info = json.load(f)
        #     rel_path = version_info.get("path", default_rel_path)
        # else:
        #     rel_path = default_rel_path

        return "/app/deployed/model/ranking/v1/ranking_model.pth"
    def _build_model(self) -> DeepFM:
        deepfm_features = [
            SparseFeature(name, vocab_size=self.feature_dict[name], embed_dim=16)
            for name in self.all_features
        ]

        return DeepFM(
            deep_features=deepfm_features,
            fm_features=deepfm_features,
            mlp_params={"hidden_dims": [256, 128, 64], "dropout_rate": 0.2},
        )

    def _load_ranking_model(self):
        model_path = self._get_active_model_path()
        model_path = Path(model_path)
        logger.info("Loading ranking model: %s", model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Ranking model not found: {model_path}")

        model = self._build_model().to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()

        self.model = model
        self.ranking_model = TorchRankingModelAdapter(model, self.device)

    def load_resources(self):
        logger.info("Loading ranking resources from %s", self.deploy_dir)

        self._load_vocab()
        self._load_feature_dict()
        self._load_ranking_model()
        logger.info("Ranking resources loaded successfully")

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
            logger.warning("Ranking model is not ready: %s", exc)
            return False
        return self.ranking_model is not None and len(self.encoders) > 0
