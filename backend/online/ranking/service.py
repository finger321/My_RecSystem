"""Online ranking service."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .dcnv2 import DCNv2RankingResourceManager, DCNv2RankingStrategy
from .deepfm import DeepFMRankingStrategy, FallbackRankingStrategy

logger = logging.getLogger(__name__)


class RankingService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RankingService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._dcnv2_strategy = DCNv2RankingStrategy()
        self._deepfm_strategy = DeepFMRankingStrategy()
        self._fallback_strategy = FallbackRankingStrategy()

        if self._dcnv2_strategy.is_ready:
            self._primary_strategy = self._dcnv2_strategy
            logger.info("RankingService: use DCNv2 ranking strategy")
        else:
            self._primary_strategy = self._fallback_strategy
            logger.warning("RankingService: DCNv2 unavailable, use fallback strategy")

        self._initialized = True
        logger.info("RankingService initialized")

    @property
    def is_ready(self) -> bool:
        return self._dcnv2_strategy.is_ready

    @property
    def active_strategy(self) -> str:
        return self._primary_strategy.name

    async def rank(
        self,
        user_features: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        top_k: int,
        strategy: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        if strategy == "dcnv2" and self._dcnv2_strategy.is_ready:
            ranking_strategy = self._dcnv2_strategy
        elif strategy == "deepfm" and self._deepfm_strategy.is_ready:
            ranking_strategy = self._deepfm_strategy
        elif strategy == "fallback":
            ranking_strategy = self._fallback_strategy
        else:
            ranking_strategy = self._primary_strategy

        logger.debug(
            "Ranking %s candidates for user %s using %s",
            len(candidates),
            user_features.get("user_id"),
            ranking_strategy.name,
        )
        ranked_items = await ranking_strategy.rank(user_features, candidates)
        if top_k is not None and top_k > 0:
            ranked_items = ranked_items[:top_k]
        return ranked_items

    async def rank_with_item_features(
        self,
        user_features: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        item_features_map: Dict[int, Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        enriched_candidates = []
        for candidate in candidates:
            movie_id = candidate.get("movie_id")
            item_feats = item_features_map.get(movie_id, {})
            enriched_candidates.append({**candidate, **item_feats})

        return await self.rank(user_features, enriched_candidates, top_k)

    def reload_models(self):
        logger.info("Reloading ranking models...")
        DCNv2RankingResourceManager._instance = None
        self._dcnv2_strategy = DCNv2RankingStrategy()

        if self._dcnv2_strategy.is_ready:
            self._primary_strategy = self._dcnv2_strategy
            logger.info("Ranking model reloaded: use DCNv2")
        else:
            self._primary_strategy = self._fallback_strategy
            logger.warning("Ranking model reload failed: use fallback strategy")


_ranking_service: Optional[RankingService] = None


def get_ranking_service() -> RankingService:
    """Get or create the singleton RankingService instance."""
    global _ranking_service
    if _ranking_service is None:
        try:
            _ranking_service = RankingService()
            logger.info("RankingService initialized")
        except Exception as e:
            logger.error("Failed to initialize RankingService: %s", e)
    return _ranking_service
