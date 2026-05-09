from __future__ import annotations

import argparse

from offline.training.train_SASRec_nextitem import train_sasrec_nextitem
from offline.training.train_SASRec_pointwise import train_sasrec_pointwise
from offline.training.train_SASRec_rating_softmax import train_sasrec_rating_softmax


TRAINERS = {
    "nextitem": train_sasrec_nextitem,
    "rating_softmax": train_sasrec_rating_softmax,
    "pointwise": train_sasrec_pointwise,
}


def train_sasrec_recall(mode: str = "rating_softmax") -> None:
    if mode not in TRAINERS:
        raise ValueError(f"Unsupported SASRec training mode: {mode}. Choose from {sorted(TRAINERS)}")
    TRAINERS[mode]()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SASRec recall with different objectives")
    parser.add_argument(
        "--mode",
        choices=sorted(TRAINERS),
        default="rating_softmax",
        help=(
            "nextitem: original next-item sampled softmax; "
            "rating_softmax: high-rating target sampled softmax; "
            "pointwise: rating-threshold BCE"
        ),
    )
    args = parser.parse_args()
    train_sasrec_recall(args.mode)


if __name__ == "__main__":
    main()
