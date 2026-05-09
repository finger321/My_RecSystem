from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
import tqdm

from offline.config import config
from ..basic.features import SequenceFeature, SparseFeature
from ..basic.loss_func import RegularizationLoss
from ..models.OneTrans import OneTrans
from ..uitls.data import create_seq_features2


@dataclass
class SequenceRankingBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_max_idx: dict


class SequenceRankingDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.features = {
            "user_id": torch.as_tensor(df["user_id"].values, dtype=torch.long),
            "gender": torch.as_tensor(df["gender"].values, dtype=torch.long),
            "age": torch.as_tensor(df["age"].values, dtype=torch.long),
            "occupation": torch.as_tensor(df["occupation"].values, dtype=torch.long),
            "zip_code": torch.as_tensor(df["zip_code"].values, dtype=torch.long),
            "hist_movie_id": torch.as_tensor(df["history_item"].tolist(), dtype=torch.long),
            "hist_genres": torch.as_tensor(df["history_cate"].tolist(), dtype=torch.long),
            "hist_rating": torch.as_tensor(df["history_rating"].tolist(), dtype=torch.long),
            "movie_id": torch.as_tensor(df["target_item"].values, dtype=torch.long),
            "genres": torch.as_tensor(df["target_cate"].values, dtype=torch.long),
            "rating": torch.as_tensor(df["target_rating"].values, dtype=torch.long),
        }
        self.labels = torch.as_tensor(df["label"].values, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = {name: values[idx] for name, values in self.features.items()}
        y = self.labels[idx]
        return x, y


def load_sequence_ranking_data(data_path: str, max_len: int = 10, drop_short: int = 3) -> SequenceRankingBundle:
    data = pd.read_csv(data_path)
    data = data.rename(columns={"movie_id": "item_id", "timestamp": "time"})
    data["cate_id"] = data["genres"].fillna("unknown").str.split("|").str[0]

    sparse_features = ["user_id", "item_id", "cate_id", "gender", "age", "occupation", "zip_code"]
    feature_max_idx = {}

    for feature in sparse_features:
        encoder = LabelEncoder()
        data[feature] = encoder.fit_transform(data[feature].astype(str)) + 1
        feature_max_idx[feature] = int(data[feature].max()) + 1

    if not pd.api.types.is_integer_dtype(data["rating"]):
        data["rating"] = (data["rating"] * 2).round().astype("int32")
    else:
        data["rating"] = data["rating"].astype("int32")
    feature_max_idx["rating"] = int(data["rating"].max()) + 1

    user_profile = data[["user_id", "gender", "age", "occupation", "zip_code"]].drop_duplicates("user_id")

    seq_data = data[["user_id", "item_id", "cate_id", "rating", "time"]].copy()
    train_df, val_df, test_df = create_seq_features2(
        seq_data,
        seq_feature_col=["item_id", "cate_id", "rating"],
        max_len=max_len,
        drop_short=drop_short,
        shuffle=True,
        
    )

    train_df = train_df.merge(user_profile, on="user_id", how="left")
    val_df = val_df.merge(user_profile, on="user_id", how="left")
    test_df = test_df.merge(user_profile, on="user_id", how="left")

    return SequenceRankingBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_max_idx=feature_max_idx,
    )


def build_onetrans_features(feature_max_idx: dict, embed_dim: int = 16):
    seq_features = [
        SequenceFeature(
            "hist_movie_id",
            vocab_size=feature_max_idx["item_id"],
            embed_dim=embed_dim,
            pooling="concat",
            shared_with="movie_id",
            padding_idx=0,
        ),
        SequenceFeature(
            "hist_genres",
            vocab_size=feature_max_idx["cate_id"],
            embed_dim=embed_dim,
            pooling="concat",
            shared_with="genres",
            padding_idx=0,
        ),
        SequenceFeature(
            "hist_rating",
            vocab_size=feature_max_idx["rating"],
            embed_dim=embed_dim,
            pooling="concat",
            shared_with=None,
            padding_idx=0,
        )
        ,
    ]

    ns_features = [
        SparseFeature("user_id", vocab_size=feature_max_idx["user_id"], embed_dim=embed_dim),
        SparseFeature("gender", vocab_size=feature_max_idx["gender"], embed_dim=embed_dim),
        SparseFeature("age", vocab_size=feature_max_idx["age"], embed_dim=embed_dim),
        SparseFeature("occupation", vocab_size=feature_max_idx["occupation"], embed_dim=embed_dim),
        SparseFeature("zip_code", vocab_size=feature_max_idx["zip_code"], embed_dim=embed_dim),
        SparseFeature("movie_id", vocab_size=feature_max_idx["item_id"], embed_dim=embed_dim),
        SparseFeature("genres", vocab_size=feature_max_idx["cate_id"], embed_dim=embed_dim),
    ]
    return seq_features, ns_features


def train_onetrans() -> None:
    data_path = config.data_path / "merged_data.csv"
    bundle = load_sequence_ranking_data(
        data_path=str(data_path),
        max_len=config.MAX_SEQ_LEN,
        drop_short=3,
    )

    train_dataset = SequenceRankingDataset(bundle.train_df)
    val_dataset = SequenceRankingDataset(bundle.val_df)

    seq_features, ns_features = build_onetrans_features(bundle.feature_max_idx, embed_dim=config.EMB_DIM)

    model = OneTrans(
        seq_features=seq_features,
        ns_features=ns_features,
        d_model=64,
        num_heads=4,
        num_layers=3,
        d_ff=128,
        num_ns_tokens=4,
        dropout_rate=0.1,
        L_s_init=config.MAX_SEQ_LEN,
        L_s_final=max(2, config.MAX_SEQ_LEN // 2),
    )

    batch_size = 256
    epochs = 5
    lr = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    criterion = torch.nn.BCEWithLogitsLoss()
    reg_loss_fn = RegularizationLoss(
        embedding_l1=0.0,
        embedding_l2=0.0,
        dense_l1=0.0,
        dense_l2=0.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model = model.to(device)

    for epoch_i in range(epochs):
        print("epoch:", epoch_i)
        model.train()
        total_loss = 0.0
        batch_count = 0
        tk0 = tqdm.tqdm(train_dataloader, desc="train", smoothing=0, mininterval=1.0)

        for x_dict, y in tk0:
            x_dict = {k: v.to(device) for k, v in x_dict.items()}
            y = y.to(device)

            logits = model(x_dict)
            loss = criterion(logits, y)
            loss = loss + reg_loss_fn(model)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

        train_loss = total_loss / max(batch_count, 1)
        print("train loss:", train_loss)

        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for x_dict, y in val_dataloader:
                x_dict = {k: v.to(device) for k, v in x_dict.items()}
                y = y.to(device)
                logits = model(x_dict)
                loss = criterion(logits, y)
                val_loss += loss.item()
                val_batches += 1
        print("val loss:", val_loss / max(val_batches, 1))

    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = config.SAVED_MODELS_DIR / "onetrans_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"saved onetrans model -> {save_path}")


if __name__ == "__main__":
    train_onetrans()
