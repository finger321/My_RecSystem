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
from offline.models.HSTURecall import HSTURecall


@dataclass
class HSTUDataBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    movie_classes: np.ndarray
    num_items: int
    num_ratings: int


class HSTURecallDataset(Dataset):
    def __init__(self, df: pd.DataFrame, max_seq_len: int, num_items: int, num_negatives: int):
        self.histories = np.asarray(df["hist_movie_id"].tolist(), dtype=np.int64)
        self.hist_ratings = np.asarray(df["hist_rating"].tolist(), dtype=np.int64)
        self.targets = np.asarray(df["target_movie_id"].values, dtype=np.int64)
        self.max_seq_len = max_seq_len
        self.num_items = num_items
        self.num_negatives = num_negatives

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        target = int(self.targets[idx])
        negatives = np.random.randint(1, self.num_items + 1, size=self.num_negatives, dtype=np.int64)
        negatives[negatives == target] = (target % self.num_items) + 1
        return (
            torch.as_tensor(self.histories[idx], dtype=torch.long),
            torch.as_tensor(self.hist_ratings[idx], dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
            torch.as_tensor(negatives, dtype=torch.long),
        )


def _pad_left(values: list[int], max_len: int) -> list[int]:
    values = values[-max_len:]
    return [0] * (max_len - len(values)) + values


def _encode_ratings(values: pd.Series) -> pd.Series:
    if not np.issubdtype(values.dtype, np.integer):
        return (values.astype(float) * 2).round().astype("int32")
    return values.astype("int32")


def load_hstu_recall_data(data_path: str, max_seq_len: int, drop_short: int = 3) -> HSTUDataBundle:
    data = pd.read_csv(data_path)
    data = data.rename(columns={"movie_id": "item_id", "timestamp": "time"})
    if "item_id" not in data or "user_id" not in data or "time" not in data or "rating" not in data:
        raise ValueError("HSTU training data must contain user_id, movie_id/item_id, rating, and timestamp/time columns")

    vocab_dict, _ = ensure_shared_vocab(sync_legacy_paths=True)
    data["item_id"] = encode_series(data["item_id"], vocab_dict, "movie_id")
    data["user_id"] = encode_series(data["user_id"], vocab_dict, "user_id")
    data["rating"] = _encode_ratings(data["rating"])
    data = data.sort_values(["user_id", "time"])

    train_rows = []
    val_rows = []
    for user_id, hist in tqdm.tqdm(data.groupby("user_id"), desc="build hstu recall samples"):
        item_ids = hist["item_id"].tolist()
        ratings = hist["rating"].tolist()
        if len(item_ids) < drop_short:
            continue
        for i in range(1, len(item_ids)):
            row = {
                "user_id": user_id,
                "hist_movie_id": _pad_left(item_ids[:i], max_seq_len),
                "hist_rating": _pad_left(ratings[:i], max_seq_len),
                "target_movie_id": item_ids[i],
            }
            if i == len(item_ids) - 1:
                val_rows.append(row)
            else:
                train_rows.append(row)

    return HSTUDataBundle(
        train_df=pd.DataFrame(train_rows),
        val_df=pd.DataFrame(val_rows),
        movie_classes=np.asarray(vocab_dict["movie_id"]),
        num_items=len(vocab_dict["movie_id"]),
        num_ratings=int(data["rating"].max()),
    )


def export_hstu_item_embeddings(model: HSTURecall, movie_classes: np.ndarray, device: str) -> None:
    model.eval()
    item_ids = torch.arange(1, model.num_items + 1, dtype=torch.long, device=device)
    with torch.no_grad():
        item_embeddings = model.get_item_embeddings(item_ids).cpu().numpy().astype(np.float32)

    raw_movie_ids = movie_classes.astype(np.int64, copy=False)
    config.HSTU_ITEM_EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(config.HSTU_ITEM_EMB_PATH, item_embeddings)
    np.save(config.HSTU_MOVIE_IDS_PATH, raw_movie_ids)
    print(f"saved HSTU item embeddings -> {config.HSTU_ITEM_EMB_PATH}")
    print(f"saved HSTU movie ids -> {config.HSTU_MOVIE_IDS_PATH}")


def train_hstu_recall() -> None:
    data_path = config.data_path / "merged_data.csv"
    bundle = load_hstu_recall_data(str(data_path), max_seq_len=config.MAX_SEQ_LEN, drop_short=3)

    train_dataset = HSTURecallDataset(
        bundle.train_df,
        max_seq_len=config.MAX_SEQ_LEN,
        num_items=bundle.num_items,
        num_negatives=config.HSTU_NEG_SAMPLE_SIZE,
    )
    val_dataset = HSTURecallDataset(
        bundle.val_df,
        max_seq_len=config.MAX_SEQ_LEN,
        num_items=bundle.num_items,
        num_negatives=config.HSTU_NEG_SAMPLE_SIZE,
    )

    model = HSTURecall(
        num_items=bundle.num_items,
        max_seq_len=config.MAX_SEQ_LEN,
        num_ratings=bundle.num_ratings,
        d_model=config.HSTU_EMB_DIM,
        num_heads=config.HSTU_NUM_HEADS,
        num_layers=config.HSTU_NUM_LAYERS,
        dropout_rate=config.HSTU_DROPOUT,
        temperature=config.HSTU_TEMPERATURE,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    labels = None

    for epoch_i in range(config.EPOCHS):
        print("epoch:", epoch_i)
        model.train()
        total_loss = 0.0
        batch_count = 0
        for hist_movie_id, hist_rating, target_ids, neg_ids in tqdm.tqdm(train_loader, desc="train", mininterval=1.0):
            hist_movie_id = hist_movie_id.to(device)
            hist_rating = hist_rating.to(device)
            target_ids = target_ids.to(device)
            neg_ids = neg_ids.to(device)
            if labels is None or labels.size(0) != hist_movie_id.size(0):
                labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)

            logits = model(hist_movie_id, target_ids, neg_ids, hist_rating=hist_rating)
            loss = F.cross_entropy(logits, labels)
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
            for hist_movie_id, hist_rating, target_ids, neg_ids in val_loader:
                hist_movie_id = hist_movie_id.to(device)
                hist_rating = hist_rating.to(device)
                target_ids = target_ids.to(device)
                neg_ids = neg_ids.to(device)
                batch_labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)
                val_loss += F.cross_entropy(
                    model(hist_movie_id, target_ids, neg_ids, hist_rating=hist_rating),
                    batch_labels,
                ).item()
                val_count += 1
        print("val loss:", val_loss / max(val_count, 1))

    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.HSTU_VOCAB_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": {
            "num_items": bundle.num_items,
            "max_seq_len": config.MAX_SEQ_LEN,
            "num_ratings": bundle.num_ratings,
            "d_model": config.HSTU_EMB_DIM,
            "num_heads": config.HSTU_NUM_HEADS,
            "num_layers": config.HSTU_NUM_LAYERS,
            "dropout_rate": config.HSTU_DROPOUT,
            "temperature": config.HSTU_TEMPERATURE,
        },
    }
    torch.save(checkpoint, config.HSTU_MODEL_PATH)
    with open(config.HSTU_VOCAB_DICT_PATH, "wb") as f:
        pickle.dump(load_shared_vocab(), f)
    print(f"saved HSTU recall model -> {config.HSTU_MODEL_PATH}")
    print(f"saved HSTU vocab -> {config.HSTU_VOCAB_DICT_PATH}")

    export_hstu_item_embeddings(model, bundle.movie_classes, device)


if __name__ == "__main__":
    train_hstu_recall()
