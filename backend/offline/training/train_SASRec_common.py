from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from offline.config import config
from offline.feature.shared_vocab import encode_series, ensure_shared_vocab, load_shared_vocab
from offline.models.SASRec import SASRec


POSITIVE_RATING_THRESHOLD = 6.0
RANDOM_NEGATIVES_PER_POSITIVE = 3


@dataclass
class SASRecDataBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    movie_classes: np.ndarray
    num_items: int
    num_ratings: int


class SampledSoftmaxSASRecDataset(Dataset):
    def __init__(self, df: pd.DataFrame, num_items: int, num_negatives: int):
        self.histories = np.asarray(df["hist_movie_id"].tolist(), dtype=np.int64)
        self.hist_ratings = np.asarray(df["hist_rating"].tolist(), dtype=np.int64)
        self.targets = np.asarray(df["target_movie_id"].values, dtype=np.int64)
        self.hard_negatives = df["hard_neg_items"].tolist() if "hard_neg_items" in df else None
        self.num_items = num_items
        self.num_negatives = num_negatives

        if self.histories.shape != self.hist_ratings.shape:
            raise ValueError(
                f"hist_movie_id shape {self.histories.shape} does not match "
                f"hist_rating shape {self.hist_ratings.shape}"
            )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        target = int(self.targets[idx])
        negatives = []
        if self.hard_negatives is not None:
            negatives.extend(int(item_id) for item_id in self.hard_negatives[idx])

        remaining = self.num_negatives - len(negatives)
        if remaining > 0:
            sampled = np.random.randint(1, self.num_items + 1, size=remaining, dtype=np.int64).tolist()
            negatives.extend(sampled)

        negatives = np.asarray(negatives[: self.num_negatives], dtype=np.int64)
        negatives[negatives == target] = (target % self.num_items) + 1

        return (
            torch.as_tensor(self.histories[idx], dtype=torch.long),
            torch.as_tensor(self.hist_ratings[idx], dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
            torch.as_tensor(negatives, dtype=torch.long),
        )


class PointwiseSASRecDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.histories = np.asarray(df["hist_movie_id"].tolist(), dtype=np.int64)
        self.hist_ratings = np.asarray(df["hist_rating"].tolist(), dtype=np.int64)
        self.candidate_ids = np.asarray(df["candidate_movie_id"].values, dtype=np.int64)
        self.labels = np.asarray(df["label"].values, dtype=np.float32)

        if self.histories.shape != self.hist_ratings.shape:
            raise ValueError(
                f"hist_movie_id shape {self.histories.shape} does not match "
                f"hist_rating shape {self.hist_ratings.shape}"
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.as_tensor(self.histories[idx], dtype=torch.long),
            torch.as_tensor(self.hist_ratings[idx], dtype=torch.long),
            torch.tensor(int(self.candidate_ids[idx]), dtype=torch.long),
            torch.tensor(float(self.labels[idx]), dtype=torch.float32),
        )


def pad_left(values: list[int], max_len: int) -> list[int]:
    values = values[-max_len:]
    return [0] * (max_len - len(values)) + values


def sample_unseen_items(
    rng: np.random.Generator,
    num_items: int,
    seen_items: set[int],
    sample_size: int,
) -> list[int]:
    if sample_size <= 0:
        return []

    samples = []
    max_attempts = sample_size * 20
    attempts = 0
    while len(samples) < sample_size and attempts < max_attempts:
        candidate = int(rng.integers(1, num_items + 1))
        attempts += 1
        if candidate in seen_items:
            continue
        samples.append(candidate)
    return samples


def load_encoded_interactions(data_path: str) -> tuple[pd.DataFrame, dict, np.ndarray, int, int]:
    data = pd.read_csv(data_path)
    required_cols = {"user_id", "movie_id", "rating", "timestamp"}
    missing_cols = required_cols - set(data.columns)
    if missing_cols:
        raise ValueError(f"SASRec training data is missing required columns: {sorted(missing_cols)}")

    vocab_dict, _ = ensure_shared_vocab(sync_legacy_paths=True)
    data["raw_rating"] = pd.to_numeric(data["rating"], errors="raise")
    data["movie_id"] = encode_series(data["movie_id"], vocab_dict, "movie_id")
    data["user_id"] = encode_series(data["user_id"], vocab_dict, "user_id")
    data["rating"] = encode_series(data["rating"], vocab_dict, "rating")
    data = data.sort_values(["user_id", "timestamp"])
    return (
        data,
        vocab_dict,
        np.asarray(vocab_dict["movie_id"]),
        len(vocab_dict["movie_id"]),
        len(vocab_dict["rating"]),
    )


def build_sasrec_model(bundle: SASRecDataBundle) -> SASRec:
    return SASRec(
        num_items=bundle.num_items,
        max_seq_len=config.MAX_SEQ_LEN,
        num_ratings=bundle.num_ratings,
        d_model=config.SASREC_EMB_DIM,
        num_heads=config.SASREC_NUM_HEADS,
        num_layers=config.SASREC_NUM_LAYERS,
        dropout_rate=config.SASREC_DROPOUT,
        temperature=config.SASREC_TEMPERATURE,
    )


def export_sasrec_item_embeddings(
    model: SASRec,
    movie_classes: np.ndarray,
    device: str | torch.device,
    item_emb_path: Path | None = None,
    movie_ids_path: Path | None = None,
) -> None:
    model.eval()
    item_ids = torch.arange(1, model.num_items + 1, dtype=torch.long, device=device)
    with torch.no_grad():
        item_embeddings = model.get_item_embeddings(item_ids).cpu().numpy().astype(np.float32)

    item_emb_path = item_emb_path or config.SASREC_ITEM_EMB_PATH
    movie_ids_path = movie_ids_path or config.SASREC_MOVIE_IDS_PATH
    item_emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(item_emb_path, item_embeddings)
    np.save(movie_ids_path, movie_classes.astype(np.int64, copy=False))
    print(f"saved SASRec item embeddings -> {item_emb_path}")
    print(f"saved SASRec movie ids -> {movie_ids_path}")


def save_sasrec_checkpoint(
    model: SASRec,
    bundle: SASRecDataBundle,
    model_path: Path | None = None,
    model_name: str = "sasrec",
) -> None:
    model_path = model_path or config.SASREC_MODEL_PATH
    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.SASREC_VOCAB_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": {
            "num_items": bundle.num_items,
            "max_seq_len": config.MAX_SEQ_LEN,
            "num_ratings": bundle.num_ratings,
            "d_model": config.SASREC_EMB_DIM,
            "num_heads": config.SASREC_NUM_HEADS,
            "num_layers": config.SASREC_NUM_LAYERS,
            "dropout_rate": config.SASREC_DROPOUT,
            "temperature": config.SASREC_TEMPERATURE,
            "model_name": model_name,
        },
    }
    torch.save(checkpoint, model_path)
    with open(config.SASREC_VOCAB_DICT_PATH, "wb") as f:
        pickle.dump(load_shared_vocab(), f)
    print(f"saved SASRec recall model -> {model_path}")
    print(f"saved SASRec vocab -> {config.SASREC_VOCAB_DICT_PATH}")
