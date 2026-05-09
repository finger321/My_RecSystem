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


@dataclass
class SASRecDataBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    movie_classes: np.ndarray
    num_items: int


class SASRecDataset(Dataset):
    def __init__(self, df: pd.DataFrame, num_items: int, num_negatives: int):
        self.histories = np.asarray(df["hist_movie_id"].tolist(), dtype=np.int64)
        self.targets = np.asarray(df["target_movie_id"].values, dtype=np.int64)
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
            torch.tensor(target, dtype=torch.long),
            torch.as_tensor(negatives, dtype=torch.long),
        )


def _pad_left(values: list[int], max_len: int) -> list[int]:
    values = values[-max_len:]
    return [0] * (max_len - len(values)) + values


def load_sasrec_data(data_path: str, max_seq_len: int, drop_short: int = 3) -> SASRecDataBundle:
    data = pd.read_csv(data_path)
    if "movie_id" not in data or "user_id" not in data or "timestamp" not in data:
        raise ValueError("SASRec training data must contain user_id, movie_id, and timestamp columns")

    vocab_dict, _ = ensure_shared_vocab(sync_legacy_paths=True)
    data["movie_id"] = encode_series(data["movie_id"], vocab_dict, "movie_id")
    data["user_id"] = encode_series(data["user_id"], vocab_dict, "user_id")
    data = data.sort_values(["user_id", "timestamp"])

    train_rows = []
    val_rows = []
    for user_id, hist in tqdm.tqdm(data.groupby("user_id"), desc="build sasrec recall samples"):
        item_ids = hist["movie_id"].tolist()
        if len(item_ids) < drop_short:
            continue
        for i in range(1, len(item_ids)):
            row = {
                "user_id": user_id,
                "hist_movie_id": _pad_left(item_ids[:i], max_seq_len),
                "target_movie_id": item_ids[i],
            }
            if i == len(item_ids) - 1:
                val_rows.append(row)
            else:
                train_rows.append(row)

    return SASRecDataBundle(
        train_df=pd.DataFrame(train_rows),
        val_df=pd.DataFrame(val_rows),
        movie_classes=np.asarray(vocab_dict["movie_id"]),
        num_items=len(vocab_dict["movie_id"]),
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

    train_dataset = SASRecDataset(
        bundle.train_df,
        num_items=bundle.num_items,
        num_negatives=config.SASREC_NEG_SAMPLE_SIZE,
    )
    val_dataset = SASRecDataset(
        bundle.val_df,
        num_items=bundle.num_items,
        num_negatives=config.SASREC_NEG_SAMPLE_SIZE,
    )

    model = SASRec(
        num_items=bundle.num_items,
        max_seq_len=config.MAX_SEQ_LEN,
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
        for hist_movie_id, target_ids, neg_ids in tqdm.tqdm(train_loader, desc="train", mininterval=1.0):
            hist_movie_id = hist_movie_id.to(device)
            target_ids = target_ids.to(device)
            neg_ids = neg_ids.to(device)
            labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)

            logits = model(hist_movie_id, target_ids, neg_ids)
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
            for hist_movie_id, target_ids, neg_ids in val_loader:
                hist_movie_id = hist_movie_id.to(device)
                target_ids = target_ids.to(device)
                neg_ids = neg_ids.to(device)
                labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)
                val_loss += F.cross_entropy(model(hist_movie_id, target_ids, neg_ids), labels).item()
                val_count += 1
        print("val loss:", val_loss / max(val_count, 1))

    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.SASREC_VOCAB_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": {
            "num_items": bundle.num_items,
            "max_seq_len": config.MAX_SEQ_LEN,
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
