from __future__ import annotations

import torch
import torch.nn.functional as F
import tqdm
import pandas as pd
from torch.utils.data import DataLoader

from offline.config import config
from offline.training.train_SASRec_common import (
    SASRecDataBundle,
    SampledSoftmaxSASRecDataset,
    build_sasrec_model,
    export_sasrec_item_embeddings,
    load_encoded_interactions,
    pad_left,
    save_sasrec_checkpoint,
)


def load_sasrec_nextitem_data(data_path: str, max_seq_len: int, drop_short: int = 3) -> SASRecDataBundle:
    data, _, movie_classes, num_items, num_ratings = load_encoded_interactions(data_path)

    train_rows = []
    val_rows = []
    for user_id, hist in tqdm.tqdm(data.groupby("user_id"), desc="build sasrec next-item samples"):
        item_ids = hist["movie_id"].tolist()
        ratings = hist["rating"].tolist()
        if len(item_ids) < drop_short:
            continue

        for i in range(1, len(item_ids)):
            row = {
                "user_id": user_id,
                "hist_movie_id": pad_left(item_ids[:i], max_seq_len),
                "hist_rating": pad_left(ratings[:i], max_seq_len),
                "target_movie_id": item_ids[i],
            }
            if i == len(item_ids) - 1:
                val_rows.append(row)
            else:
                train_rows.append(row)

    columns = ["user_id", "hist_movie_id", "hist_rating", "target_movie_id"]
    return SASRecDataBundle(
        train_df=pd.DataFrame(train_rows, columns=columns),
        val_df=pd.DataFrame(val_rows, columns=columns),
        movie_classes=movie_classes,
        num_items=num_items,
        num_ratings=num_ratings,
    )


def train_sasrec_nextitem() -> None:
    data_path = config.data_path / "merged_data.csv"
    bundle = load_sasrec_nextitem_data(str(data_path), max_seq_len=config.MAX_SEQ_LEN, drop_short=3)
    train_dataset = SampledSoftmaxSASRecDataset(
        bundle.train_df,
        num_items=bundle.num_items,
        num_negatives=config.SASREC_NEG_SAMPLE_SIZE,
    )
    val_dataset = SampledSoftmaxSASRecDataset(
        bundle.val_df,
        num_items=bundle.num_items,
        num_negatives=config.SASREC_NEG_SAMPLE_SIZE,
    )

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
        for hist_movie_id, hist_rating, target_ids, neg_ids in tqdm.tqdm(train_loader, desc="train", mininterval=1.0):
            hist_movie_id = hist_movie_id.to(device)
            hist_rating = hist_rating.to(device)
            target_ids = target_ids.to(device)
            neg_ids = neg_ids.to(device)
            labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)

            logits = model(hist_movie_id, target_ids, neg_ids, hist_rating)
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
                labels = torch.zeros(hist_movie_id.size(0), dtype=torch.long, device=device)
                val_loss += F.cross_entropy(model(hist_movie_id, target_ids, neg_ids, hist_rating), labels).item()
                val_count += 1
        print("val loss:", val_loss / max(val_count, 1))

    save_sasrec_checkpoint(
        model,
        bundle,
        model_path=config.SAVED_MODELS_DIR / "sasrec_nextitem_model.pth",
        model_name="sasrec_nextitem",
    )
    export_sasrec_item_embeddings(
        model,
        bundle.movie_classes,
        device,
        item_emb_path=config.data_path / "sasrec_nextitem_item_embeddings.npy",
        movie_ids_path=config.data_path / "sasrec_nextitem_movie_ids.npy",
    )


if __name__ == "__main__":
    train_sasrec_nextitem()
