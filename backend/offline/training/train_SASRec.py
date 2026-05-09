from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.data import DataLoader, Dataset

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


class SASRecDataset(Dataset):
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


def _pad_left(values: list[int], max_len: int) -> list[int]:
    values = values[-max_len:]
    return [0] * (max_len - len(values)) + values


def _sample_unseen_items(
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


def load_sasrec_data(data_path: str, max_seq_len: int, drop_short: int = 3) -> SASRecDataBundle:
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
    num_items = len(vocab_dict["movie_id"])
    rng = np.random.default_rng(2026)

    train_rows = []
    val_rows = []
    for user_id, hist in tqdm.tqdm(data.groupby("user_id"), desc="build sasrec recall samples"):
        item_ids = hist["movie_id"].tolist()
        ratings = hist["rating"].tolist()
        raw_ratings = hist["raw_rating"].tolist()
        seen_items = set(item_ids)
        if len(item_ids) < drop_short:
            continue
        for i in range(1, len(item_ids)):
            label = 1.0 if float(raw_ratings[i]) > POSITIVE_RATING_THRESHOLD else 0.0
            row = {
                "user_id": user_id,
                "hist_movie_id": _pad_left(item_ids[:i], max_seq_len),
                "hist_rating": _pad_left(ratings[:i], max_seq_len),
                "candidate_movie_id": item_ids[i],
                "label": label,
            }
            if i == len(item_ids) - 1:
                val_rows.append(row)
            else:
                train_rows.append(row)
                if label > 0:
                    for neg_item_id in _sample_unseen_items(
                        rng,
                        num_items=num_items,
                        seen_items=seen_items,
                        sample_size=RANDOM_NEGATIVES_PER_POSITIVE,
                    ):
                        neg_row = row.copy()
                        neg_row["candidate_movie_id"] = neg_item_id
                        neg_row["label"] = 0.0
                        train_rows.append(neg_row)

    return SASRecDataBundle(
        train_df=pd.DataFrame(train_rows),
        val_df=pd.DataFrame(val_rows),
        movie_classes=np.asarray(vocab_dict["movie_id"]),
        num_items=num_items,
        num_ratings=len(vocab_dict["rating"]),
    )


def export_sasrec_item_embeddings(model: SASRec, movie_classes: np.ndarray, device: str) -> None:
    model.eval()
    item_ids = torch.arange(1, model.num_items + 1, dtype=torch.long, device=device)
    with torch.no_grad():
        item_embeddings = model.get_item_embeddings(item_ids).cpu().numpy().astype(np.float32)

    raw_movie_ids = movie_classes.astype(np.int64, copy=False)
    config.SASREC_ITEM_EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(config.SASREC_ITEM_EMB_PATH, item_embeddings)
    np.save(config.SASREC_MOVIE_IDS_PATH, raw_movie_ids)
    print(f"saved SASRec item embeddings -> {config.SASREC_ITEM_EMB_PATH}")
    print(f"saved SASRec movie ids -> {config.SASREC_MOVIE_IDS_PATH}")


def train_sasrec_recall() -> None:
    data_path = config.data_path / "merged_data.csv"
    bundle = load_sasrec_data(str(data_path), max_seq_len=config.MAX_SEQ_LEN, drop_short=3)

    train_dataset = SASRecDataset(bundle.train_df)
    val_dataset = SASRecDataset(bundle.val_df)

    model = SASRec(
        num_items=bundle.num_items,
        max_seq_len=config.MAX_SEQ_LEN,
        num_ratings=bundle.num_ratings,
        d_model=config.SASREC_EMB_DIM,
        num_heads=config.SASREC_NUM_HEADS,
        num_layers=config.SASREC_NUM_LAYERS,
        dropout_rate=config.SASREC_DROPOUT,
        temperature=config.SASREC_TEMPERATURE,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    for epoch_i in range(config.EPOCHS):
        print("epoch:", epoch_i)
        model.train()
        total_loss = 0.0
        batch_count = 0
        for hist_movie_id, hist_rating, candidate_ids, labels in tqdm.tqdm(train_loader, desc="train", mininterval=1.0):
            hist_movie_id = hist_movie_id.to(device)
            hist_rating = hist_rating.to(device)
            candidate_ids = candidate_ids.to(device)
            labels = labels.to(device)

            logits = model.score_items(hist_movie_id, candidate_ids, hist_rating)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1

        print("train loss:", total_loss / max(batch_count, 1))

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for hist_movie_id, hist_rating, candidate_ids, labels in val_loader:
                hist_movie_id = hist_movie_id.to(device)
                hist_rating = hist_rating.to(device)
                candidate_ids = candidate_ids.to(device)
                labels = labels.to(device)
                logits = model.score_items(hist_movie_id, candidate_ids, hist_rating)
                val_loss += F.binary_cross_entropy_with_logits(logits, labels).item()
                val_count += 1
        print("val loss:", val_loss / max(val_count, 1))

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
        },
    }
    torch.save(checkpoint, config.SASREC_MODEL_PATH)
    with open(config.SASREC_VOCAB_DICT_PATH, "wb") as f:
        pickle.dump(load_shared_vocab(), f)
    print(f"saved SASRec recall model -> {config.SASREC_MODEL_PATH}")
    print(f"saved SASRec vocab -> {config.SASREC_VOCAB_DICT_PATH}")

    export_sasrec_item_embeddings(model, bundle.movie_classes, device)


if __name__ == "__main__":
    train_sasrec_recall()
