"""
Lightweight PyTorch training entry for YouTubeDNN.

This script keeps the training flow intentionally simple so we can focus on
understanding the model and data flow before introducing a heavier framework.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from ..uitls.retrieval import generate_seq_feature_match, gen_model_input, df_to_dict
from ..basic.features import SequenceFeature, SparseFeature
import numpy as np
from ..uitls.data import MatchDataGenerator
from ..basic.loss_func import RegularizationLoss
import tqdm
from offline.config import config
from offline.feature.shared_vocab import build_feature_dict, encode_series, ensure_shared_vocab, load_shared_vocab
from ..models.youtubeDnn import YouTubeDNN
import pandas as pd
from typing import Any, Dict


MERGED_DATA_PATH = config.data_path / "merged_data.csv"
DATA_CACHE_PATH = config.data_path / "youtube_dnn_data_cache_with_rating.npy"
RAW_ID_MAPS_PATH = config.data_path / "raw_id_maps.npy"
SEQ_MAX_LEN = 50
REQUIRED_SAMPLE_KEYS = ("hist_movie_id", "hist_rating", "movie_id", "neg_items")


def _build_encoder(series: pd.Series, preset_classes: np.ndarray | None = None) -> LabelEncoder:
    encoder = LabelEncoder()
    if preset_classes is None:
        encoder.fit(series)
    else:
        encoder.classes_ = np.asarray(preset_classes)
    return encoder


def _save_recall_vocab(encoders: Dict[str, LabelEncoder]) -> None:
    recall_vocab = load_shared_vocab()
    feature_dict = build_feature_dict(recall_vocab)

    config.VOCAB_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.VOCAB_DICT_PATH, "wb") as f:
        pickle.dump(recall_vocab, f)
    with open(config.FEATURE_DICT_PATH, "wb") as f:
        pickle.dump(feature_dict, f)

    print(f"saved recall vocab -> {config.VOCAB_DICT_PATH}")
    print(f"saved recall feature dict -> {config.FEATURE_DICT_PATH}")


def _validate_sample_frames(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """Make sure interaction attributes are really included in sequence samples."""
    required_cols = {"hist_movie_id", "hist_rating", "histlen_movie_id", "neg_items"}
    for frame_name, frame in (("df_train", df_train), ("df_test", df_test)):
        missing_cols = required_cols - set(frame.columns)
        if missing_cols:
            raise ValueError(f"{frame_name} is missing required YouTubeDNN sample columns: {sorted(missing_cols)}")

        bad_lengths = frame[
            frame["hist_movie_id"].map(len) != frame["hist_rating"].map(len)
        ]
        if not bad_lengths.empty:
            raise ValueError(
                f"{frame_name} has mismatched hist_movie_id/hist_rating lengths, "
                f"first bad row index: {bad_lengths.index[0]}"
            )


def _validate_model_inputs(x_train: dict, x_test: dict) -> None:
    """Validate padded model inputs before training or using cached samples."""
    for input_name, inputs in (("x_train", x_train), ("x_test", x_test)):
        missing_keys = [key for key in REQUIRED_SAMPLE_KEYS if key not in inputs]
        if missing_keys:
            raise ValueError(f"{input_name} is missing required YouTubeDNN input keys: {missing_keys}")

        hist_movie_shape = np.asarray(inputs["hist_movie_id"]).shape
        hist_rating_shape = np.asarray(inputs["hist_rating"]).shape
        if hist_movie_shape != hist_rating_shape:
            raise ValueError(
                f"{input_name} hist_movie_id shape {hist_movie_shape} does not match "
                f"hist_rating shape {hist_rating_shape}"
            )


def _build_youtube_dnn_samples(
    data: pd.DataFrame,
    user_profile: pd.DataFrame,
    item_profile: pd.DataFrame,
    user_col: str,
    item_col: str,
) -> tuple[dict, np.ndarray, dict]:
    """Build YouTubeDNN list-wise samples with both item and rating histories."""
    df_train, df_test = generate_seq_feature_match(
        data,
        user_col,
        item_col,
        time_col="timestamp",
        item_attribute_cols=["rating"],
        sample_method=1,
        mode=2,
        neg_ratio=3,
        min_item=0,
    )
    _validate_sample_frames(df_train, df_test)

    x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=SEQ_MAX_LEN)
    y_train = np.zeros(df_train.shape[0], dtype=np.int64)
    x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=SEQ_MAX_LEN)
    _validate_model_inputs(x_train, x_test)
    print("YouTubeDNN samples include hist_rating:", np.asarray(x_train["hist_rating"]).shape)
    return x_train, y_train, x_test


def get_movielens_data(data_path: Path, load_cache: bool = False):
    data = pd.read_csv(data_path)
    print(data.keys())
    data["cate_id"] = data["genres"].apply(lambda x: x.split("|")[0])
    sparse_features = ["user_id", "movie_id", "gender", "age", "occupation", "zip_code", "rating", "cate_id"]
    user_col, item_col = "user_id", "movie_id"

    vocab_dict, feature_dict = ensure_shared_vocab(sync_legacy_paths=True)
    encoders: Dict[str, LabelEncoder] = {}
    feature_max_idx: Dict[str, int] = {feature: feature_dict[feature] for feature in feature_dict}

    for feature in sparse_features:
        if feature == "cate_id":
            encoder = _build_encoder(data[feature].astype(str))
            data[feature] = encoder.transform(data[feature].astype(str)) + 1
            encoders[feature] = encoder
            feature_max_idx[feature] = len(encoder.classes_) + 1
            continue

        shared_feature = "genres" if feature == "cate_id" else feature
        data[feature] = encode_series(data[feature], vocab_dict, shared_feature)
        encoder = _build_encoder(pd.Series(vocab_dict[shared_feature]), vocab_dict[shared_feature])
        encoders[feature] = encoder

    user_map = {
        encode_id + 1: raw_id for encode_id, raw_id in enumerate(encoders[user_col].classes_)
    }
    item_map = {
        encode_id + 1: raw_id for encode_id, raw_id in enumerate(encoders[item_col].classes_)
    }
    np.save(RAW_ID_MAPS_PATH, np.array((user_map, item_map), dtype=object))
    _save_recall_vocab(encoders)

    user_profile = data[["user_id", "gender", "age", "occupation", "zip_code"]].drop_duplicates("user_id")
    print(len(data["movie_id"]))
    item_profile = data[["movie_id", "cate_id"]].drop_duplicates("movie_id")
    print(len(item_profile["movie_id"]))

    use_cache = False
    if load_cache and DATA_CACHE_PATH.exists():
        x_train, y_train, x_test = np.load(DATA_CACHE_PATH, allow_pickle=True)
        try:
            _validate_model_inputs(x_train, x_test)
            use_cache = True
            print(f"loaded YouTubeDNN samples from cache -> {DATA_CACHE_PATH}")
        except ValueError as exc:
            print(f"ignore stale YouTubeDNN cache: {exc}")

    if not use_cache:
        x_train, y_train, x_test = _build_youtube_dnn_samples(
            data,
            user_profile,
            item_profile,
            user_col,
            item_col,
        )
        np.save(DATA_CACHE_PATH, np.array((x_train, y_train, x_test), dtype=object))
        print(f"saved YouTubeDNN samples cache -> {DATA_CACHE_PATH}")

    user_cols = ['user_id', 'gender', 'age', 'occupation', 'zip_code']
    item_cols = ['movie_id', "cate_id", 'isAdult', 'startYear']
    user_features = [SparseFeature(name, vocab_size=feature_max_idx[name], embed_dim=16) for name in user_cols]
    user_features += [SequenceFeature("hist_movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=16, pooling="mean", shared_with="movie_id")]
    user_features += [SequenceFeature("hist_rating", vocab_size=feature_max_idx["rating"], embed_dim=16, pooling="mean")]

    item_features = [SparseFeature('movie_id', vocab_size=feature_max_idx['movie_id'], embed_dim=16)]
    neg_item_feature = [SequenceFeature('neg_items', vocab_size=feature_max_idx['movie_id'], embed_dim=16, pooling="concat", shared_with="movie_id")]

    all_item = df_to_dict(item_profile)
    test_user = x_test
    return user_features, item_features, neg_item_feature, x_train, y_train, all_item, test_user


def _resolve_raw_movie_ids(encoded_movie_ids: np.ndarray) -> np.ndarray:
    """Resolve raw movie ids for exported embeddings when vocab is available."""
    if config.VOCAB_DICT_PATH.exists():
        with open(config.VOCAB_DICT_PATH, "rb") as f:
            vocab_dict = pickle.load(f)

        movie_vocab = vocab_dict.get("movie_id")
        if movie_vocab is not None and len(movie_vocab) >= int(encoded_movie_ids.max()):
            movie_vocab = np.asarray(movie_vocab)
            return movie_vocab[encoded_movie_ids - 1]

    return encoded_movie_ids

def export_item_embeddings(model: YouTubeDNN, all_item: dict, device: str) -> None:
    """Export final item representations for online recall."""
    model.eval()

    encoded_movie_ids = np.asarray(all_item["movie_id"], dtype=np.int64).reshape(-1)
    export_inputs = {
        "movie_id": torch.tensor(encoded_movie_ids, dtype=torch.long, device=device)
    }
    print(export_inputs["movie_id"].shape)
    with torch.no_grad():
        item_embeddings = model.embedding(export_inputs, model.item_features, squeeze_dim=False)
        item_embeddings = item_embeddings.squeeze(1)
        item_embeddings = F.normalize(item_embeddings, p=2, dim=1)

    raw_movie_ids = _resolve_raw_movie_ids(encoded_movie_ids)

    config.ITEM_EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(config.ITEM_EMB_PATH, item_embeddings.cpu().numpy().astype(np.float32))
    np.save(config.MOVIE_IDS_PATH, raw_movie_ids)

    print(f"saved item embeddings -> {config.ITEM_EMB_PATH}")
    print(f"saved movie ids -> {config.MOVIE_IDS_PATH}")


def train_youtubeDnn() -> None:

    # 加载模型和dataloader

    user_features, item_features, neg_item_feature, x_train, y_train, all_item, test_user = get_movielens_data(MERGED_DATA_PATH)
    dg = MatchDataGenerator(x=x_train, y=y_train)
    model = YouTubeDNN(user_features, item_features, neg_item_feature, temperature=0.02)
    # 训练参数
    lr = 1e-4
    batch_size = 2048
    epochs = 10
    device = "cuda:6"
    train_dl, test_dl, item_dl = dg.generate_dataloader(test_user, all_item, batch_size=batch_size)
    #损失函数
    criterion = torch.nn.CrossEntropyLoss()
    regularization_params = {"embedding_l1": 0.0, "embedding_l2": 0.0, "dense_l1": 0.0, "dense_l2": 0.0}
    reg_loss_fn = RegularizationLoss(**regularization_params)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model = model.to(device)
    #训练循环
    for epoch_i in range(epochs):
        print('epoch:', epoch_i)
        model.train()
        total_loss = 0
        epoch_loss = 0
        batch_count = 0
        tk0 = tqdm.tqdm(train_dl, desc="train", smoothing=0, mininterval=1.0)
        
        for i, (x_dict, y) in enumerate(tk0):
            x_dict = {k: v.to(device) for k, v in x_dict.items()}  # tensor to GPU
            y = y.to(device)
            y_pred = model(x_dict)
            loss = criterion(y_pred, y)
            
            reg_loss = reg_loss_fn(model)
            loss = loss + reg_loss

            model.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            epoch_loss += loss.item()
            batch_count += 1
        train_loss = total_loss / batch_count
        #log
        print("train loss:", train_loss)
        # model.eval()
        # tk1 = tqdm.tqdm(test_dl, desc="test", smoothing=0, mininterval=1.0)
    #保存模型

    
    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_save_path = config.SAVED_MODELS_DIR / "recall_model.pth"
    torch.save(model.state_dict(), model_save_path)
    #model.load_state_dict(torch.load(model_save_path, map_location="cpu"))
    

    print(f"saved user model -> {model_save_path}")

    export_item_embeddings(model, all_item, device)



if __name__ == "__main__":
    train_youtubeDnn()
