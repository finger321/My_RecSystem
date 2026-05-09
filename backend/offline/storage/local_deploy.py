"""Copy offline artifacts into the online model deployment directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from offline.config import config


def _copy_if_exists(src: Path, dst: Path, label: str) -> bool:
    if not src.exists():
        print(f"  skip {label}, not found at {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  copied {label} -> {dst}")
    return True


def _write_active_json(path: Path, version_info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(version_info, f, ensure_ascii=False, indent=2)


def deploy_recall_models(deploy_dir: Path) -> None:
    print("\n" + "=" * 50)
    print("Deploy recall models")
    print("=" * 50)

    recall_dir = deploy_dir / "recall"
    _copy_if_exists(config.VOCAB_DICT_PATH, recall_dir / "vocab_dict.pkl", "YouTubeDNN recall vocab")
    _copy_if_exists(config.VOCAB_DICT_PATH, deploy_dir / "vocab_dict.pkl", "legacy recall vocab")
    _copy_if_exists(config.ITEM_EMB_PATH, recall_dir / "item_embeddings.npy", "YouTubeDNN item embeddings")
    _copy_if_exists(config.ITEM_EMB_PATH, deploy_dir / "item_embeddings.npy", "legacy item embeddings")
    _copy_if_exists(config.MOVIE_IDS_PATH, recall_dir / "movie_ids.npy", "YouTubeDNN movie ids")
    _copy_if_exists(config.MOVIE_IDS_PATH, deploy_dir / "movie_ids.npy", "legacy movie ids")

    user_model_path = config.SAVED_MODELS_DIR / "recall_model.pth"
    if _copy_if_exists(
        user_model_path,
        deploy_dir / "model" / "user_recall" / "v1" / "recall_model.pth",
        "YouTubeDNN recall model",
    ):
        _write_active_json(
            deploy_dir / "model" / "user_recall" / "active.json",
            {
                "version": "v1",
                "path": "model/user_recall/v1/recall_model.pth",
                "model_type": "youtube_dnn",
                "framework": "pytorch",
            },
        )

    hstu_dir = deploy_dir / "hstu_recall"
    _copy_if_exists(config.HSTU_VOCAB_DICT_PATH, hstu_dir / "vocab_dict.pkl", "HSTU recall vocab")
    _copy_if_exists(config.HSTU_ITEM_EMB_PATH, hstu_dir / "item_embeddings.npy", "HSTU item embeddings")
    _copy_if_exists(config.HSTU_MOVIE_IDS_PATH, hstu_dir / "movie_ids.npy", "HSTU movie ids")
    if _copy_if_exists(
        config.HSTU_MODEL_PATH,
        deploy_dir / "model" / "hstu_recall" / "v1" / "hstu_recall_model.pth",
        "HSTU recall model",
    ):
        _write_active_json(
            deploy_dir / "model" / "hstu_recall" / "active.json",
            {
                "version": "v1",
                "path": "model/hstu_recall/v1/hstu_recall_model.pth",
                "model_type": "hstu_recall",
                "framework": "pytorch",
            },
        )

    sasrec_dir = deploy_dir / "sasrec_recall"
    _copy_if_exists(config.SASREC_VOCAB_DICT_PATH, sasrec_dir / "vocab_dict.pkl", "SASRec recall vocab")
    _copy_if_exists(config.SASREC_ITEM_EMB_PATH, sasrec_dir / "item_embeddings.npy", "SASRec item embeddings")
    _copy_if_exists(config.SASREC_MOVIE_IDS_PATH, sasrec_dir / "movie_ids.npy", "SASRec movie ids")
    if _copy_if_exists(
        config.SASREC_MODEL_PATH,
        deploy_dir / "model" / "sasrec_recall" / "v1" / "sasrec_recall_model.pth",
        "SASRec recall model",
    ):
        _write_active_json(
            deploy_dir / "model" / "sasrec_recall" / "active.json",
            {
                "version": "v1",
                "path": "model/sasrec_recall/v1/sasrec_recall_model.pth",
                "model_type": "sasrec_recall",
                "framework": "pytorch",
            },
        )


def deploy_ranking_models(deploy_dir: Path) -> None:
    print("\n" + "=" * 50)
    print("Deploy ranking models")
    print("=" * 50)

    ranking_dir = deploy_dir / "ranking"
    _copy_if_exists(config.RANKING_VOCAB_DICT_PATH, ranking_dir / "vocab_dict.pkl", "ranking vocab")
    _copy_if_exists(config.RANKING_FEATURE_DICT_PATH, ranking_dir / "feature_dict.pkl", "ranking feature dict")

    if _copy_if_exists(
        config.RANKING_MODEL_PATH,
        deploy_dir / "model" / "ranking" / "v1" / "ranking_model.pth",
        "DeepFM ranking model",
    ):
        _write_active_json(
            deploy_dir / "model" / "ranking" / "active.json",
            {
                "version": "v1",
                "path": "model/ranking/v1/ranking_model.pth",
                "model_type": "deepfm",
                "framework": "pytorch",
            },
        )


def deploy_local(recall: bool = True, ranking: bool = True) -> None:
    deploy_dir = config.DEPLOY_DIR
    deploy_dir.mkdir(parents=True, exist_ok=True)

    if recall:
        deploy_recall_models(deploy_dir)
    if ranking:
        deploy_ranking_models(deploy_dir)

    print("\n" + "=" * 50)
    print("Deploy complete")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy local recommendation artifacts")
    parser.add_argument("--recall-only", action="store_true")
    parser.add_argument("--ranking-only", action="store_true")
    args = parser.parse_args()

    if args.recall_only:
        deploy_local(recall=True, ranking=False)
    elif args.ranking_only:
        deploy_local(recall=False, ranking=True)
    else:
        deploy_local(recall=True, ranking=True)
