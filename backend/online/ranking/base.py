"""Ranking strategy base placeholder."""

# TODO:
# - 定义排序策略接口
# - 输入用户特征 + 候选物品
# - 输出带排序分数的候选列表

from abc import ABC, abstractmethod
from ast import Dict
from typing import Any, Dict, List, Optional
class RankingStrategy(ABC):
    """Ranking strategy base placeholder."""

    @abstractmethod
    def __init__(self):
        """Initialize ranking strategy."""

    @abstractmethod
    async def rank(self, user_features: Dict[str, Any], candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank candidates."""

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        pass
    @property
    @abstractmethod
    def name(self) -> str:  
        pass