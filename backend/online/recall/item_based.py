"""Item-based recall placeholder."""
from asyncio.log import logger
from typing import Any, Dict,  Dict

from typing import Any
import numpy as np
from base import RecallStrategy
from web_project.backend.online.recall.resource_manager import RecallResourceManager
# TODO:
# - 根据最近交互电影召回相似电影
# - 可以从共现矩阵开始，再升级为 embedding 相似度

class ItemEmbeddingRecallStrategy(RecallStrategy):
    def __init__(self):
        self.resource_manager = RecallResourceManager()
    
    async def recall(self, user_features: Dict[str, Any], item_features: Dict[int, Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
        """Recall based on item embedding similarity."""
        self.resource_manager._ensure_resources_loaded()

        if self.resource_manager.item_embedding_matrix is None:
            return []
        
        try:
            hist_movie_ids = user_features.get("hist_movie_ids", [])            
            if not hist_movie_ids:
                return []
            # 获取最近观看的电影
            last_movie_id = hist_movie_ids[0]
            
            # 查找其编码索引
            encoders = self.resource_manager.encoders
            if "movie_id" not in encoders:
                return []
                
            movie_le = encoders["movie_id"]           
            # 检查是否有效
            # 修复：确保类型兼容。编码器的 classes_ 可能是字符串类型
            if isinstance(movie_le.classes_[0], str) and isinstance(last_movie_id, int):
                last_movie_id = str(last_movie_id)
            elif isinstance(movie_le.classes_[0], int) and isinstance(last_movie_id, str):
                try:
                    last_movie_id = int(last_movie_id)
                except:
                    pass

            if last_movie_id not in movie_le.classes_:
                return []

            if last_movie_id not in movie_le.classes_:
                return []
                
            # 获取编码后的 ID（矩阵中的索引从 1 开始）
            # transform 返回 [idx]，我们取其值
            # 注意：矩阵索引为 enc_id（因为 enc_id 0 是填充位）
            # 编码器映射到 0..N-1，所以 enc_id = transform + 1
            # matrix[enc_id] 是对应的 Embedding
            enc_idx = movie_le.transform([last_movie_id])[0] + 1
            if enc_idx >= len(self.resource_manager.item_embedding_matrix):
                return []
                
            target_emb = self.resource_manager.item_embedding_matrix[enc_idx]

            norm  = np.linalg.norm(target_emb)
            if norm > 0:
                target_emb /= norm
            
            scores = np.dot(self.resource_manager.item_embedding_matrix, target_emb)

            top_indices = np.argsort(scores)[::-1][:k+2]
            results = []
            all_mids = self.resource_manager.all_movie_ids
            
            for idx in top_indices:
                if idx == 0: continue  # 跳过填充位
                if idx == enc_idx: continue  # 跳过自身
                
                if len(results) >= top_k:
                    break
                    
                # idx-1 是在 all_mids 中的索引
                if idx - 1 < len(all_mids):
                    raw_mid = all_mids[idx - 1]
                    results.append({
                        "movie_id": int(raw_mid),
                        "score": float(scores[idx]),
                        "recall_type": "item_embedding_history"
                    })
                    
            logger.info(f"ItemEmbeddingRecallStrategy.recall, 召回数量: {len(results)}")
            return results
            
        except Exception as e:
            logger.error(f"物品 Embedding 召回失败: {e}")
            return []
