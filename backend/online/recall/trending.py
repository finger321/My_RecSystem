from typing import Any, Dict, List
from venv import logger

from .base import RecallStrategy
from app.services.elasticsearch_service import es_service

"""Trending recall placeholder."""

# TODO:
# - 实现热门召回
# - 实现基于用户偏好类型的召回

class GlobalTrendingRecallStrategy(RecallStrategy):
    """全局热门召回策略"""

    async def recall(self, user_features: Dict[str, Any], item_features: Dict[int, Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
    
        if not es_service.is_available():
            logger.warning("Elasticsearch 不可用，无法进行全局热门召回")
            return []
        
        try:

            query = {
                "bool": {
                    "filter": [
                        {"range": {"avg_rating": {"gte": 5}}},  # 优质电影
                        {"range": {"rating_count": {"gte": 50}}}  # 热门电影
                    ]
                }
            }
            
            sort = [
                {"rating_count": {"order": "desc"}},
                {"avg_rating": {"order": "desc"}}
            ]
            
            res = es_service.client.search(
                index=es_service.INDEX_NAME,
                query=query,
                sort=sort,
                size=top_k,
                _source=["movie_id", "title", "genres", "avg_rating"]
            )
            
            hits = res.get("hits", {}).get("hits", [])
            results = []
            for hit in hits:
                source = hit["_source"]
                results.append({
                    "movie_id": source.get("movie_id"),
                    "score": 1.0,  # 热门召回的占位分数
                    "recall_type": "global_trending",
                    "title": source.get("title"),
                    "genres": source.get("genres")
                })
            logger.info(f"GlobalTrendingRecallStrategy.recall, 召回数量: {len(results)}")
            return results
            
        except Exception as e:
            logger.error(f"全局热门召回失败: {e}")
            return []
        
class UserPreferenceRecallStrategy(RecallStrategy):
    """用户偏好召回策略"""

    async def recall(self, user_features: Dict[str, Any], item_features: Dict[int, Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
    
        if not es_service.is_available():
            logger.warning("Elasticsearch 不可用，无法进行用户偏好召回")
            return []
        
        try:
            frequent_genres = user_features.get("frequent_genres", [])

            if not frequent_genres:
                logger.info("用户没有频繁类型，跳过用户偏好召回")
                return []

            query = {
                "bool": {
                    "must": [
                         {"terms": {"genres.keyword": frequent_genres}}
                    ],
                    "filter": [
                        {"range": {"avg_rating": {"gte": 5}}},
                    ]
                }
            }
            # 按时间（年份）或评分排序
            sort = [
                {"year": {"order": "desc"}},  # 偏好类型中的新电影
                {"avg_rating": {"order": "desc"}}
            ]

            res = es_service.client.search(
                index=es_service.INDEX_NAME,
                query=query,
                sort=sort,
                size=top_k,
                _source=["movie_id", "title", "genres"]
            )
            
            hits = res.get("hits", {}).get("hits", [])
            results = []
            for hit in hits:
                source = hit["_source"]
                results.append({
                    "movie_id": source.get("movie_id"),
                    "score": 0.8,  # 占位分数
                    "recall_type": "user_preference",
                    "title": source.get("title"),
                    "genres": source.get("genres")
                })
            logger.info(f"UserPreferenceRecallStrategy.recall, 召回数量: {len(results)}")
            return results
        except Exception as e:
            logger.error(f"用户偏好召回失败: {e}")
            return []