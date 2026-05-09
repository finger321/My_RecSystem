from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from offline.config import config


USER_FEATURES = ["user_id", "gender", "age", "occupation", "zip_code"]
MOVIE_FEATURES = ["movie_id", "genres", "isAdult", "startYear"]
INTERACTION_FEATURES = ["rating"]
SHARED_FEATURES = USER_FEATURES + MOVIE_FEATURES + INTERACTION_FEATURES


def _as_canonical_series(values: Iterable[Any]) -> pd.Series:
    """Convert sparse categorical values to one stable vocab representation."""
    series = pd.Series(values).fillna("unknown")
    return series.astype(str)


def _genre_values(genres: pd.Series) -> pd.Series:
    exploded = genres.fillna("unknown").astype(str).str.split("|").explode()
    return exploded.fillna("unknown").astype(str)


def _first_genre(genres: pd.Series) -> pd.Series:
    return genres.fillna("unknown").astype(str).str.split("|").str[0].fillna("unknown").astype(str)


def _fit_classes(values: Iterable[Any]) -> np.ndarray:
    encoder = LabelEncoder()
    encoder.fit(_as_canonical_series(values))
    return encoder.classes_



# 确保columns 中的特征在df中都存在
def _required_columns(df: pd.DataFrame, columns: list[str], table_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    movies = pd.read_pickle(config.DATASET_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.DATASET_DIR / "ratings.pkl")
    users = pd.read_pickle(config.DATASET_DIR / "users.pkl")
    return movies, ratings, users


def build_shared_vocab_dict(
    movies: pd.DataFrame | None = None,
    ratings: pd.DataFrame | None = None,
    users: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """Build one vocab per feature for recall and ranking models.

    user_id and movie_id are built from the full users/movies tables, not only
    from interactions, so every model sees the same id space.
    """
    if movies is None or ratings is None or users is None:
        movies, ratings, users = load_raw_data()

    _required_columns(users, USER_FEATURES, "users")
    _required_columns(movies, MOVIE_FEATURES, "movies")
    _required_columns(ratings, ["user_id", "movie_id", "rating"], "ratings")

    vocab_dict = {
        "user_id": _fit_classes(users["user_id"]),
        "gender": _fit_classes(users["gender"]),
        "age": _fit_classes(users["age"]),
        "occupation": _fit_classes(users["occupation"]),
        "zip_code": _fit_classes(users["zip_code"]),
        "movie_id": _fit_classes(movies["movie_id"]),
        "genres": _fit_classes(_genre_values(movies["genres"])),
        "isAdult": _fit_classes(movies["isAdult"].fillna(False)),
        "startYear": _fit_classes(movies["startYear"].fillna(0)),
        "rating": _fit_classes(ratings["rating"]),
    }

    _validate_coverage(vocab_dict, users, movies, ratings)
    return vocab_dict


def build_feature_dict(vocab_dict: dict[str, np.ndarray]) -> dict[str, int]:
    return {feature: len(classes) + 1 for feature, classes in vocab_dict.items()}


def save_shared_vocab(
    vocab_dict: dict[str, np.ndarray],
    *,
    sync_legacy_paths: bool = True,
) -> dict[str, int]:
    feature_dict = build_feature_dict(vocab_dict)

    config.SHARED_VOCAB_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.SHARED_VOCAB_DICT_PATH, "wb") as f:
        pickle.dump(vocab_dict, f)
    with open(config.SHARED_FEATURE_DICT_PATH, "wb") as f:
        pickle.dump(feature_dict, f)

    if sync_legacy_paths:
        for path in (config.VOCAB_DICT_PATH, config.RANKING_VOCAB_DICT_PATH):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(vocab_dict, f)
        for path in (config.FEATURE_DICT_PATH, config.RANKING_FEATURE_DICT_PATH):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(feature_dict, f)

    return feature_dict


def load_shared_vocab() -> dict[str, np.ndarray]:
    path = config.SHARED_VOCAB_DICT_PATH
    if not path.exists():
        path = config.RANKING_VOCAB_DICT_PATH
    with open(path, "rb") as f:
        return pickle.load(f)


def load_shared_feature_dict() -> dict[str, int]:
    path = config.SHARED_FEATURE_DICT_PATH
    if not path.exists():
        path = config.RANKING_FEATURE_DICT_PATH
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_shared_vocab(sync_legacy_paths: bool = True) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if config.SHARED_VOCAB_DICT_PATH.exists() and config.SHARED_FEATURE_DICT_PATH.exists():
        vocab_dict = load_shared_vocab()
        feature_dict = load_shared_feature_dict()
        if all(feature in vocab_dict for feature in SHARED_FEATURES):
            return vocab_dict, feature_dict

    vocab_dict = build_shared_vocab_dict()
    feature_dict = save_shared_vocab(vocab_dict, sync_legacy_paths=sync_legacy_paths)
    return vocab_dict, feature_dict


def make_encoder(vocab_dict: dict[str, np.ndarray], feature_name: str) -> LabelEncoder:
    if feature_name not in vocab_dict:
        raise KeyError(f"Feature {feature_name!r} not found in shared vocab")
    encoder = LabelEncoder()
    encoder.classes_ = np.asarray(vocab_dict[feature_name])
    return encoder


def encode_series(
    series: pd.Series,
    vocab_dict: dict[str, np.ndarray],
    feature_name: str,
    *,
    allow_unknown: bool = False,
) -> pd.Series:
    encoder = make_encoder(vocab_dict, feature_name)
    normalized = _as_canonical_series(series)
    missing_mask = ~normalized.isin(encoder.classes_)
    if missing_mask.any() and not allow_unknown:
        missing = normalized[missing_mask].drop_duplicates().tolist()
        raise ValueError(f"{feature_name} contains values missing from shared vocab: {missing[:10]}")

    encoded = np.zeros(len(normalized), dtype=np.int64)
    valid_mask = ~missing_mask
    if valid_mask.any():
        encoded[valid_mask.to_numpy()] = encoder.transform(normalized[valid_mask]) + 1
    return pd.Series(encoded, index=series.index)


def encode_genre_list(values: Any, vocab_dict: dict[str, np.ndarray]) -> np.ndarray:
    encoder = make_encoder(vocab_dict, "genres")
    if isinstance(values, (list, tuple, np.ndarray)):
        genres = pd.Series(values).fillna("unknown").astype(str)
    else:
        genres = pd.Series(str(values).split("|")).fillna("unknown").astype(str)
    valid = genres[genres.isin(encoder.classes_)]
    if valid.empty:
        return np.array([], dtype=np.int64)
    return encoder.transform(valid) + 1


def encode_first_genre(series: pd.Series, vocab_dict: dict[str, np.ndarray]) -> pd.Series:
    return encode_series(_first_genre(series), vocab_dict, "genres")


def build_and_save_shared_vocab(sync_legacy_paths: bool = True) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    vocab_dict = build_shared_vocab_dict()
    feature_dict = save_shared_vocab(vocab_dict, sync_legacy_paths=sync_legacy_paths)
    print(f"saved shared vocab -> {config.SHARED_VOCAB_DICT_PATH}")
    print(f"saved shared feature dict -> {config.SHARED_FEATURE_DICT_PATH}")
    if sync_legacy_paths:
        print("synced shared vocab/feature dict to recall and ranking legacy paths")
    return vocab_dict, feature_dict


def _validate_coverage(
    vocab_dict: dict[str, np.ndarray],
    users: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
) -> None:
    user_values = _as_canonical_series(ratings["user_id"])
    movie_values = _as_canonical_series(ratings["movie_id"])
    user_missing = sorted(set(user_values) - set(vocab_dict["user_id"]))
    movie_missing = sorted(set(movie_values) - set(vocab_dict["movie_id"]))
    if user_missing:
        raise ValueError(f"ratings contain user_ids missing from users vocab: {user_missing[:10]}")
    if movie_missing:
        raise ValueError(f"ratings contain movie_ids missing from movies vocab: {movie_missing[:10]}")


if __name__ == "__main__":
    build_and_save_shared_vocab(sync_legacy_paths=True)
