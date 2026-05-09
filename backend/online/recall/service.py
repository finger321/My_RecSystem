"""Recall service placeholder."""

# TODO:
# - 组合多路召回
# - 合并结果时去重
# - 可以用 round-robin 或按分数融合
# Hint:
# - 先 1 条召回链路跑通，再扩展到多路
import redis
import logging
from typing import List, Dict, Any, Optional
import asyncio
from app.config import settings
from .base import RecallStrategy
from .trending import GlobalTrendingRecallStrategy, UserPreferenceRecallStrategy
from .hstu import HSTURecallStrategy
from .sasrec import SASRecRecallStrategy
logger = logging.getLogger(__name__)

class RecallService:
    """召回服务 - 多通道候选检索"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return
        
        self._movie_genre_map: Dict[Any, List[str]] = {}
        self.redis_client = None

        try:
            self.redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        except Exception as e:
            logger.error(f"无法连接 Redis: {e}")

        # 初始化召回策略
        self.strategies: List[RecallStrategy] = [
            UserPreferenceRecallStrategy(),
            SASRecRecallStrategy(),
            #HSTURecallStrategy(),
            # ItemEmbeddingRecallStrategy(),
            # GlobalTrendingRecallStrategy(),
        ]
        self.initialized = True
        logger.info("召回服务初始化完成, 多通道策略.")
    

    def _fetch_user_features_from_redis(self, user_id: int) -> Dict[str, Any]:
        if not self.redis_client:
            logger.warning("Redis 客户端未初始化，无法获取用户特征.")
            return {}
        features = {}
        try:
            profile_key = f"user:{user_id}:profile"
            history_key = f"user:{user_id}:history"

            profile = self.redis_client.hgetall(profile_key)
            if profile:
                features.update(profile)
            
            history = self.redis_client.lrange(history_key, 0, -1)
            if history:
                features["hist_movie_ids"] = [int(movie_id) for movie_id in history]
            
            # 如果 frequent_genres 在 Redis 中是字符串（如 "Action,Comedy"），则拆分它
            if "frequent_genres" in features and isinstance(features["frequent_genres"], str):
                features["frequent_genres"] = [g.strip() for g in features["frequent_genres"].split(",") if g.strip()]
        except Exception as e:
            logger.error(f"从 Redis 获取用户特征失败: {e}")

        return features
    def _merge_results_round_robin(self, results_list: List[List[Dict[str, Any]]], top_k: int) -> List[Dict[str, Any]]:
        """
        使用轮询（蛇形合并）策略合并多通道结果。
        交替从各通道获取结果以确保多样性。
        """
        merged_candidates = []
        seen_movie_ids = set()
        
        # 过滤有效结果并将其视为来源
        sources = []
        for i, results in enumerate(results_list):
            if isinstance(results, Exception):
                logger.error(f"Strategy {self.strategies[i].__class__.__name__} failed: {results}")
                sources.append([])
            elif not results:
                sources.append([])
            else:
                sources.append(results)
                
        # 轮询逻辑
        direction = 1  # 1 表示正向，-1 表示反向
        current_idx = 0
        source_pointers = [0] * len(sources)
        
        while len(merged_candidates) < top_k:
            # 检查是否所有来源都已耗尽
            all_exhausted = True
            for i, src in enumerate(sources):
                if source_pointers[i] < len(src):
                    all_exhausted = False
                    break
            if all_exhausted:
                break
                
            # 尝试从当前来源获取物品
            src_list = sources[current_idx]
            ptr = source_pointers[current_idx]
            
            if ptr < len(src_list):
                item = src_list[ptr]
                # 递增该来源的指针
                source_pointers[current_idx] += 1
                
                mid = item["movie_id"]
                if mid not in seen_movie_ids:
                    merged_candidates.append(item)
                    seen_movie_ids.add(mid)
            
            # 移动到下一个来源
            current_idx += direction
            
            # 检查边界，必要时反转方向
            if direction == 1 and current_idx >= len(sources):
                direction = -1
                current_idx = len(sources) - 1
            elif direction == -1 and current_idx < 0:
                direction = 1
                current_idx = 0

        logger.info(f"RecallService._merge_results_round_robin, 召回结果: {len(merged_candidates)}")
        return merged_candidates



    async def recommend(
        self,
        user_features: Dict[str, Any],
        item_features: Optional[Dict[int, Dict[str, Any]]] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:

        user_id = user_features.get("user_id")

        if user_id:
            redis_features = self._fetch_user_features_from_redis(user_id)
            for k, v in redis_features.items():
                if k not in user_features or not user_features[k]:
                    user_features[k] = v
        
        tasks = []

        for strategy in self.strategies:
            tasks.append(strategy.recall(user_features, top_k))
        
            
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        return self._merge_results_round_robin(results_list, top_k)
    @property
    def movie_genre_map(self):
        return self._movie_genre_map

    def set_movie_genre_map(self, movies):
        self._movie_genre_map = {
            movie.movie_id: movie.genres if isinstance(movie.genres, list) else str(movie.genres).split("|")
            for movie in movies
        }

# 单例访问器
_recall_service: Optional[RecallService] = None

def get_recall_service() -> RecallService:
    global _recall_service
    if _recall_service is None:
        try:
            _recall_service = RecallService()
            logger.info("召回服务初始化完成.")
        except Exception as e:
            logger.error(f"召回服务初始化失败: {e}")
    return _recall_service
