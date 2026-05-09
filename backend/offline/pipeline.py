"""Offline recommendation pipeline."""

from __future__ import annotations

import argparse
import sys

sys.path.append(r"../backend")

from offline.feature.preprocess_ranking import run_ranking_preprocessing
from offline.feature.preprocess_retrieval import run_retrieval_preprocessing
from offline.storage.local_deploy import deploy_local
from offline.storage.redis_ingest import ingest_to_redis
from offline.training.train_Deepfm import train_deepfm
from offline.training.train_HSTU import train_hstu_recall
from offline.training.train_youtubeDNN import train_youtubeDnn


def main() -> None:
    parser = argparse.ArgumentParser(description="FunRec offline pipeline")
    parser.add_argument(
        "--steps",
        type=str,
        default="all",
        help=(
            "Comma-separated steps: all, retrieval_preprocess, ranking_preprocess, "
            "retrieval_training, hstu_training, ranking_training, ingest, deploy"
        ),
    )
    parser.add_argument("--flush-redis", action="store_true")
    args = parser.parse_args()

    steps = args.steps.split(",")
    if "all" in steps:
        steps = ["ingest", "deploy"]

    if "retrieval_preprocess" in steps:
        run_retrieval_preprocessing()
    if "ranking_preprocess" in steps:
        run_ranking_preprocessing()
    if "retrieval_training" in steps:
        train_youtubeDnn()
    if "hstu_training" in steps:
        train_hstu_recall()
    if "ranking_training" in steps:
        train_deepfm()
    if "ingest" in steps:
        ingest_to_redis(flush=args.flush_redis)
    if "deploy" in steps:
        deploy_local()


if __name__ == "__main__":
    main()
