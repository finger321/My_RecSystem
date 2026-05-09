"""
Generate multimodal movie embeddings with a Qwen VL embedding model.

The output is intentionally model-agnostic: one numpy matrix plus the matching
raw movie ids. SASRec can later load these artifacts and fuse them into the item
embedding table through a small projector.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from offline.config import config


DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_PROMPT = "Represent this movie for recommendation retrieval."
TEXT_FIELDS = (
    "title",
    "primaryTitle",
    "originalTitle",
    "name",
    "movie_title",
)
GENRE_FIELDS = ("genres", "genre", "cate_id", "categories")
DESCRIPTION_FIELDS = (
    "description",
    "overview",
    "plot",
    "summary",
    "movie_description",
)
YEAR_FIELDS = ("startYear", "year", "release_year")
POSTER_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def _first_value(row: pd.Series, fields: Iterable[str]) -> Any | None:
    for field in fields:
        if field in row and pd.notna(row[field]):
            value = row[field]
            if isinstance(value, str) and not value.strip():
                continue
            return value
    return None


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value if pd.notna(v))
    return str(value)


def build_movie_text(row: pd.Series) -> str:
    """Build the text side of a movie document from whatever metadata exists."""
    title = _format_value(_first_value(row, TEXT_FIELDS))
    genres = _format_value(_first_value(row, GENRE_FIELDS))
    year = _format_value(_first_value(row, YEAR_FIELDS))
    description = _format_value(_first_value(row, DESCRIPTION_FIELDS))

    parts = []
    if title:
        parts.append(f"Title: {title}")
    if year:
        parts.append(f"Year: {year}")
    if genres:
        parts.append(f"Genres: {genres}")
    if description:
        parts.append(f"Description: {description}")
    if not parts:
        parts.append(f"Movie id: {row['movie_id']}")
    return "\n".join(parts)


def resolve_poster_path(movie_id: Any, poster_dir: Path) -> str | None:
    movie_id_text = str(movie_id)
    for suffix in POSTER_SUFFIXES:
        path = poster_dir / f"{movie_id_text}{suffix}"
        if path.exists():
            return str(path)
    return None


def load_movies(movies_path: Path, max_items: int | None = None) -> pd.DataFrame:
    movies = pd.read_pickle(movies_path)
    if not isinstance(movies, pd.DataFrame):
        movies = pd.DataFrame(movies)
    if "movie_id" not in movies.columns:
        raise ValueError(f"{movies_path} must contain a movie_id column")

    movies = movies.drop_duplicates("movie_id").copy()
    sort_key = pd.to_numeric(movies["movie_id"], errors="coerce")
    movies = (
        movies.assign(_sort_movie_id=sort_key)
        .sort_values(["_sort_movie_id", "movie_id"], na_position="last")
        .drop(columns="_sort_movie_id")
        .reset_index(drop=True)
    )
    if max_items is not None:
        movies = movies.head(max_items)
    return movies


def build_documents(movies: pd.DataFrame, poster_dir: Path) -> list[dict[str, str]]:
    documents: list[dict[str, str]] = []
    for _, row in movies.iterrows():
        document = {"text": build_movie_text(row)}
        poster_path = resolve_poster_path(row["movie_id"], poster_dir)
        if poster_path is not None:
            document["image"] = poster_path
        documents.append(document)
    return documents


def encode_documents(
    documents: list[dict[str, str]],
    model_name: str,
    batch_size: int,
    device: str | None,
    normalize: bool,
    trust_remote_code: bool,
    prompt: str | None,
) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Missing dependency sentence-transformers. Install with: "
            "pip install -U sentence-transformers transformers accelerate pillow"
        ) from exc

    model_kwargs = {"trust_remote_code": trust_remote_code}
    try:
        model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
    except TypeError:
        model = SentenceTransformer(model_name, device=device)

    encode_kwargs = {
        "batch_size": batch_size,
        "normalize_embeddings": normalize,
        "convert_to_numpy": True,
        "show_progress_bar": True,
    }
    if prompt:
        encode_kwargs["prompt"] = prompt

    try:
        embeddings = model.encode(documents, **encode_kwargs)
    except TypeError:
        encode_kwargs.pop("prompt", None)
        embeddings = model.encode(documents, **encode_kwargs)
    return np.asarray(embeddings, dtype=np.float32)


def save_outputs(
    embeddings: np.ndarray,
    movie_ids: np.ndarray,
    output_emb: Path,
    output_ids: Path,
    output_meta: Path,
    model_name: str,
    movies_path: Path,
    poster_dir: Path,
    normalize: bool,
    prompt: str | None,
) -> None:
    output_emb.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_emb, embeddings)
    np.save(output_ids, movie_ids)

    meta = {
        "model_name": model_name,
        "movies_path": str(movies_path),
        "poster_dir": str(poster_dir),
        "prompt": prompt,
        "embedding_path": str(output_emb),
        "movie_ids_path": str(output_ids),
        "num_movies": int(len(movie_ids)),
        "embedding_dim": int(embeddings.shape[1]),
        "normalized": normalize,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate movie multimodal embeddings.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--movies-path", type=Path, default=config.DATASET_DIR / "movies.pkl")
    parser.add_argument("--poster-dir", type=Path, default=config.DATASET_DIR / "image")
    parser.add_argument("--output-emb", type=Path, default=config.MOVIE_MULTIMODAL_EMB_PATH)
    parser.add_argument("--output-ids", type=Path, default=config.MOVIE_MULTIMODAL_IDS_PATH)
    parser.add_argument("--output-meta", type=Path, default=config.MOVIE_MULTIMODAL_META_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="Example: cuda, cuda:0, cpu. Default lets the library choose.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-items", type=int, default=None, help="Debug only: encode the first N movies.")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    movies = load_movies(args.movies_path, args.max_items)
    documents = build_documents(movies, args.poster_dir)

    embeddings = encode_documents(
        documents=documents,
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
        normalize=not args.no_normalize,
        trust_remote_code=args.trust_remote_code,
        prompt=args.prompt,
    )
    movie_ids = movies["movie_id"].to_numpy()

    save_outputs(
        embeddings=embeddings,
        movie_ids=movie_ids,
        output_emb=args.output_emb,
        output_ids=args.output_ids,
        output_meta=args.output_meta,
        model_name=args.model_name,
        movies_path=args.movies_path,
        poster_dir=args.poster_dir,
        normalize=not args.no_normalize,
        prompt=args.prompt,
    )
    print(f"saved multimodal embeddings -> {args.output_emb}, shape={embeddings.shape}")
    print(f"saved movie ids -> {args.output_ids}, count={len(movie_ids)}")
    print(f"saved metadata -> {args.output_meta}")


if __name__ == "__main__":
    main()
