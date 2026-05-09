"""PyTorch-based recall resource manager."""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from offline.basic.features import SequenceFeature, SparseFeature
from offline.models.HSTURecall import HSTURecall
from offline.models.SASRec import SASRec
from offline.models.youtubeDnn import YouTubeDNN

logger = logging.getLogger(__name__)


class TorchUserTowerWrapper:
    """Expose only the user tower for online recall."""

    def __init__(self, model: YouTubeDNN, device: torch.device):
        self.model = model
        self.device = device

    def __call__(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            tensor_inputs = {
                name: tensor.to(self.device) if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in inputs.items()
            }
            user_embedding = self.model.user_tower(tensor_inputs)
            return user_embedding.squeeze(1)


class RecallResourceManager:
    """Singleton that loads PyTorch recall assets on demand."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return

        self.deploy_dir = Path(os.getenv("MODEL_DEPLOY_DIR", "/app/deployed"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model: YouTubeDNN | None = None
        self.user_model: TorchUserTowerWrapper | None = None
        self.encoders: Dict[str, LabelEncoder] = {}
        self.all_movie_ids: List[Any] = []
        self.movie_ids: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self.item_embedding_matrix: np.ndarray | None = None
        self.movie_genre_map: Dict[Any, List[int]] = {}

        self._resources_loaded = False
        self.initialized = True

    def _ensure_resources_loaded(self):
        if not self._resources_loaded:
            self.load_resources()
            self._resources_loaded = True

    def _load_vocab(self):
        vocab_path =  "/app/deployed/recall/vocab_dict.pkl"
        logger.info("Loading recall vocab: %s", vocab_path)

        with open(vocab_path, "rb") as f:
            vocab_dict = pickle.load(f)

        for feature_name, classes in vocab_dict.items():
            le = LabelEncoder()
            le.classes_ = classes if isinstance(classes, np.ndarray) else np.array(classes)
            self.encoders[feature_name] = le
            if feature_name == "movie_id":
                self.all_movie_ids = list(le.classes_)

    def _load_item_embeddings(self):
        emb_path = "/app/deployed/recall/item_embeddings.npy"
        movie_ids_path = "/app/deployed/recall/movie_ids.npy"
        logger.info("Loading recall item embeddings: %s", emb_path)

        self.item_embeddings = np.load(emb_path).astype(np.float32)
        self.movie_ids = np.load(movie_ids_path, allow_pickle=True)
        dim = self.item_embeddings.shape[1]
        self.item_embedding_matrix = np.zeros((self.item_embeddings.shape[0] + 1, dim), dtype=np.float32)
        self.item_embedding_matrix[1:] = self.item_embeddings

    def _get_active_model_path(self) -> Path:
        # active_json_path = self.deploy_dir / "model" / "user_recall" / "active.json"
        # default_rel_path = "model/user_recall/v1/recall_model.pth"

        # if active_json_path.exists():
        #     with open(active_json_path, "r", encoding="utf-8") as f:
        #         version_info = json.load(f)
        #     rel_path = version_info.get("path", default_rel_path)
        # else:
        #     rel_path = default_rel_path

        return "/app/deployed/model/user_recall/v1/recall_model.pth"
    def _build_model(self) -> YouTubeDNN:
        def vocab_size(name: str) -> int:
            return len(self.encoders[name].classes_) + 1

        user_features = [
            SparseFeature("user_id", vocab_size=vocab_size("user_id"), embed_dim=16),
            SparseFeature("gender", vocab_size=vocab_size("gender"), embed_dim=16),
            SparseFeature("age", vocab_size=vocab_size("age"), embed_dim=16),
            SparseFeature("occupation", vocab_size=vocab_size("occupation"), embed_dim=16),
        ]

        if "zip_code" in self.encoders:
            user_features.append(SparseFeature("zip_code", vocab_size=vocab_size("zip_code"), embed_dim=16))
        elif "zip" in self.encoders:
            user_features.append(SparseFeature("zip", vocab_size=vocab_size("zip"), embed_dim=16))

        user_features.append(
            SequenceFeature(
                "hist_movie_id",
                vocab_size=vocab_size("movie_id"),
                embed_dim=16,
                pooling="mean",
                shared_with="movie_id",
            )
        )
        if "rating" in self.encoders:
            user_features.append(
                SequenceFeature(
                    "hist_rating",
                    vocab_size=vocab_size("rating"),
                    embed_dim=16,
                    pooling="mean",
                )
            )

        item_features = [SparseFeature("movie_id", vocab_size=vocab_size("movie_id"), embed_dim=16)]
        neg_item_features = [
            SequenceFeature("neg_items", vocab_size=vocab_size("movie_id"), embed_dim=16, pooling="concat", shared_with="movie_id")
        ]

        return YouTubeDNN(user_features, item_features, neg_item_features, temperature=0.02)

    def _load_model(self):
        model_path = self._get_active_model_path()
        model_path = Path(model_path)
        logger.info("Loading recall user model: %s", model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Recall model not found: {model_path}")

        model = self._build_model().to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()

        self.model = model
        self.user_model = TorchUserTowerWrapper(model, self.device)

    def load_resources(self):
        logger.info("Loading recall resources from %s", self.deploy_dir)

        self._load_vocab()
        self._load_item_embeddings()
        self._load_model()
        logger.info("Recall resources loaded successfully")

    def set_movie_genre_map(self, movie_db_objects: Iterable[Any]):
        self._ensure_resources_loaded()

        genre_encoder = self.encoders.get("genres")
        if genre_encoder is None:
            return

        for movie in movie_db_objects:
            raw_mid = movie.movie_id
            try:
                raw_genres = movie.genres if isinstance(movie.genres, list) else str(movie.genres).split("|")
                valid_genres = [genre for genre in raw_genres if genre in genre_encoder.classes_]
                if valid_genres:
                    encoded = genre_encoder.transform(valid_genres) + 1
                    self.movie_genre_map[raw_mid] = encoded.tolist()
                else:
                    self.movie_genre_map[raw_mid] = []
            except Exception as exc:
                logger.debug("Failed to map genres for movie %s: %s", raw_mid, exc)
                self.movie_genre_map[raw_mid] = []


class HSTURecallResourceManager:
    """Singleton that loads HSTU recall assets on demand."""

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

        self.encoders: Dict[str, LabelEncoder] = {}
        self.movie_ids: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self.model: HSTURecall | None = None

        self._resources_loaded = False
        self.initialized = True

    def _ensure_resources_loaded(self):
        if not self._resources_loaded:
            self.load_resources()
            self._resources_loaded = True

    def _load_vocab(self):
        vocab_path = self.deploy_dir / "hstu_recall" / "vocab_dict.pkl"
        logger.info("Loading HSTU recall vocab: %s", vocab_path)

        with open(vocab_path, "rb") as f:
            vocab_dict = pickle.load(f)

        for feature_name, classes in vocab_dict.items():
            encoder = LabelEncoder()
            encoder.classes_ = classes if isinstance(classes, np.ndarray) else np.asarray(classes)
            self.encoders[feature_name] = encoder

    def _load_item_embeddings(self):
        emb_path = self.deploy_dir / "hstu_recall" / "item_embeddings.npy"
        ids_path = self.deploy_dir / "hstu_recall" / "movie_ids.npy"
        logger.info("Loading HSTU item embeddings: %s", emb_path)

        self.item_embeddings = np.load(emb_path).astype(np.float32)
        self.movie_ids = np.load(ids_path, allow_pickle=True)

    def _get_active_model_path(self) -> Path:
        active_json_path = self.deploy_dir / "model" / "hstu_recall" / "active.json"
        default_rel_path = "model/hstu_recall/v1/hstu_recall_model.pth"

        if active_json_path.exists():
            with open(active_json_path, "r", encoding="utf-8") as f:
                rel_path = json.load(f).get("path", default_rel_path)
        else:
            rel_path = default_rel_path

        return self.deploy_dir / rel_path

    def _load_model(self):
        model_path = self._get_active_model_path()
        logger.info("Loading HSTU recall model: %s", model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"HSTU recall model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        model_config = checkpoint["model_config"]
        model = HSTURecall(**model_config).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self.model = model

    def load_resources(self):
        logger.info("Loading HSTU recall resources from %s", self.deploy_dir)

        self._load_vocab()
        self._load_item_embeddings()
        self._load_model()
        logger.info("HSTU recall resources loaded successfully")

    @property
    def is_ready(self) -> bool:
        try:
            self._ensure_resources_loaded()
        except Exception as exc:
            logger.warning("HSTU recall is not ready: %s", exc)
            return False

        return self.model is not None and self.item_embeddings is not None and self.movie_ids is not None


class SASRecRecallResourceManager:
    """Singleton that loads SASRec recall assets on demand."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return

        self.deploy_dir = Path(os.getenv("MODEL_DEPLOY_DIR", "/app/deployed"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoders: Dict[str, LabelEncoder] = {}
        self.movie_ids: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self.model: SASRec | None = None

        self._resources_loaded = False
        self.initialized = True

    def _ensure_resources_loaded(self):
        if not self._resources_loaded:
            self.load_resources()
            self._resources_loaded = True

    def _load_vocab(self):
        vocab_path = self.deploy_dir / "sasrec_recall" / "vocab_dict.pkl"
        logger.info("Loading SASRec recall vocab: %s", vocab_path)

        with open(vocab_path, "rb") as f:
            vocab_dict = pickle.load(f)

        for feature_name, classes in vocab_dict.items():
            encoder = LabelEncoder()
            encoder.classes_ = classes if isinstance(classes, np.ndarray) else np.asarray(classes)
            self.encoders[feature_name] = encoder

    def _load_item_embeddings(self):
        emb_path = self.deploy_dir / "sasrec_recall" / "item_embeddings.npy"
        ids_path = self.deploy_dir / "sasrec_recall" / "movie_ids.npy"
        logger.info("Loading SASRec item embeddings: %s", emb_path)

        self.item_embeddings = np.load(emb_path).astype(np.float32)
        self.movie_ids = np.load(ids_path, allow_pickle=True)

    def _get_active_model_path(self) -> Path:
        active_json_path = self.deploy_dir / "model" / "sasrec_recall" / "active.json"
        default_rel_path = "model/sasrec_recall/v1/sasrec_recall_model.pth"

        if active_json_path.exists():
            with open(active_json_path, "r", encoding="utf-8") as f:
                rel_path = json.load(f).get("path", default_rel_path)
        else:
            rel_path = default_rel_path

        return self.deploy_dir / rel_path

    def _load_model(self):
        model_path = self._get_active_model_path()
        logger.info("Loading SASRec recall model: %s", model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"SASRec recall model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        model_config = checkpoint["model_config"]
        model = SASRec(**model_config).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self.model = model

    def load_resources(self):
        logger.info("Loading SASRec recall resources from %s", self.deploy_dir)

        self._load_vocab()
        self._load_item_embeddings()
        self._load_model()
        logger.info("SASRec recall resources loaded successfully")

    @property
    def is_ready(self) -> bool:
        try:
            self._ensure_resources_loaded()
        except Exception as exc:
            logger.warning("SASRec recall is not ready: %s", exc)
            return False

        return self.model is not None and self.item_embeddings is not None and self.movie_ids is not None
