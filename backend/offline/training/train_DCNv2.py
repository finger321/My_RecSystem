from __future__ import annotations

import pickle

import torch
import torch.nn.functional as F
import tqdm
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from offline.basic.features import SparseFeature
from offline.config import config
from offline.models.DCNv2 import DCNv2
from offline.uitls.data import RankingDataset


RANKING_FEATURES = [
    "user_id",
    "gender",
    "age",
    "occupation",
    "zip_code",
    "movie_id",
    "genres",
    "isAdult",
    "startYear",
]


def _build_dcnv2_features(feature_dict: dict[str, int], embed_dim: int = 16) -> list[SparseFeature]:
    missing = [name for name in RANKING_FEATURES if name not in feature_dict]
    if missing:
        raise ValueError(f"ranking feature_dict is missing required features: {missing}")
    return [SparseFeature(name, vocab_size=feature_dict[name], embed_dim=embed_dim) for name in RANKING_FEATURES]


def _evaluate(model: DCNv2, dataloader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    all_labels = []
    all_scores = []

    with torch.no_grad():
        for x_dict, labels in dataloader:
            x_dict = {k: v.to(device) for k, v in x_dict.items()}
            labels = labels.to(device)
            logits = model(x_dict)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            total_loss += loss.item()
            batch_count += 1
            all_labels.extend(labels.cpu().numpy().tolist())
            all_scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    auc = 0.0
    if len(set(all_labels)) > 1:
        auc = float(roc_auc_score(all_labels, all_scores))
    return total_loss / max(batch_count, 1), auc


def train_dcnv2() -> None:
    ranking_data_path = config.RANKING_TRAIN_DATA_PATH
    ranking_feature_dict_path = config.RANKING_FEATURE_DICT_PATH
    rank_vocab_dict_path = config.RANKING_VOCAB_DICT_PATH

    feature_dict = pickle.load(open(ranking_feature_dict_path, "rb"))
    if not rank_vocab_dict_path.exists():
        raise FileNotFoundError(f"ranking vocab not found: {rank_vocab_dict_path}")

    train_dataset = RankingDataset(
        pkl_path=ranking_data_path,
        split="train",
        feature_names=RANKING_FEATURES,
    )
    test_dataset = RankingDataset(
        pkl_path=ranking_data_path,
        split="test",
        feature_names=RANKING_FEATURES,
    )

    features = _build_dcnv2_features(feature_dict, embed_dim=config.EMB_DIM)
    model = DCNv2(
        features=features,
        cross_num_layers=3,
        mlp_params={"hidden_dims": [256, 128, 64], "dropout_rate": 0.2},
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_auc = -1.0
    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch_i in range(config.EPOCHS):
        print("epoch:", epoch_i)
        model.train()
        total_loss = 0.0
        batch_count = 0

        for x_dict, labels in tqdm.tqdm(train_loader, desc="train", mininterval=1.0):
            x_dict = {k: v.to(device) for k, v in x_dict.items()}
            labels = labels.to(device)
            logits = model(x_dict)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

        train_loss = total_loss / max(batch_count, 1)
        val_loss, val_auc = _evaluate(model, test_loader, device)
        print(f"train loss: {train_loss:.6f}, val loss: {val_loss:.6f}, val auc: {val_auc:.6f}")

        if val_auc >= best_auc:
            best_auc = val_auc
            checkpoint = {
                "state_dict": model.state_dict(),
                "model_config": {
                    "feature_names": RANKING_FEATURES,
                    "embed_dim": config.EMB_DIM,
                    "cross_num_layers": 3,
                    "mlp_params": {"hidden_dims": [256, 128, 64], "dropout_rate": 0.2},
                    "model_name": "dcnv2",
                },
            }
            torch.save(checkpoint, config.RANKING_MODEL_PATH)
            print(f"saved best DCNv2 ranking model -> {config.RANKING_MODEL_PATH}")


if __name__ == "__main__":
    train_dcnv2()
