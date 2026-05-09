from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.data import DataLoader

from offline.config import config
from offline.training.train_SASRec_common import (
    POSITIVE_RATING_THRESHOLD,
    RANDOM_NEGATIVES_PER_POSITIVE,
    PointwiseSASRecDataset,
    SASRecDataBundle,
    build_sasrec_model,
    export_sasrec_item_embeddings,
    load_encoded_interactions,
    pad_left,
    sample_unseen_items,
    save_sasrec_checkpoint,
)


def load_sasrec_pointwise_data(data_path: str, max_seq_len: int, drop_short: int = 3) -> SASRecDataBundle:
    data, _, movie_classes, num_items, num_ratings = load_encoded_interactions(data_path)
    rng = np.random.default_rng(2026)

    train_rows = []
    val_rows = []
    for user_id, hist in tqdm.tqdm(data.groupby("user_id"), desc="build sasrec point-wise samples"):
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
                "hist_movie_id": pad_left(item_ids[:i], max_seq_len),
                "hist_rating": pad_left(ratings[:i], max_seq_len),
                "candidate_movie_id": item_ids[i],
                "label": label,
            }
            if i == len(item_ids) - 1:
                val_rows.append(row)
            else:
                train_rows.append(row)
                if label > 0:
                    for neg_item_id in sample_unseen_items(
                        rng,
                        num_items=num_items,
                        seen_items=seen_items,
                        sample_size=RANDOM_NEGATIVES_PER_POSITIVE,
                    ):
                        neg_row = row.copy()
                        neg_row["candidate_movie_id"] = neg_item_id
                        neg_row["label"] = 0.0
                        train_rows.append(neg_row)

    columns = ["user_id", "hist_movie_id", "hist_rating", "candidate_movie_id", "label"]
    return SASRecDataBundle(
        train_df=pd.DataFrame(train_rows, columns=columns),
        val_df=pd.DataFrame(val_rows, columns=columns),
        movie_classes=movie_classes,
        num_items=num_items,
        num_ratings=num_ratings,
    )


def train_sasrec_pointwise() -> None:
    data_path = config.data_path / "merged_data.csv"
    bundle = load_sasrec_pointwise_data(str(data_path), max_seq_len=config.MAX_SEQ_LEN, drop_short=3)
    train_dataset = PointwiseSASRecDataset(bundle.train_df)
    val_dataset = PointwiseSASRecDataset(bundle.val_df)

    model = build_sasrec_model(bundle)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    save_sasrec_checkpoint(
        model,
        bundle,
        model_path=config.SAVED_MODELS_DIR / "sasrec_pointwise_model.pth",
        model_name="sasrec_pointwise",
    )
    export_sasrec_item_embeddings(
        model,
        bundle.movie_classes,
        device,
        item_emb_path=config.data_path / "sasrec_pointwise_item_embeddings.npy",
        movie_ids_path=config.data_path / "sasrec_pointwise_movie_ids.npy",
    )


if __name__ == "__main__":
    train_sasrec_pointwise()
