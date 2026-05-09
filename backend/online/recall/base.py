"""Recall strategy base placeholder."""

# TODO:
# - 定义召回策略统一接口
# - 输出建议统一为:
#   {movie_id, score, recall_type}

from abc import ABC, abstractmethod
from typing import Dict, List, Any

class RecallStrategy(ABC):
  """Recall strategy base placeholder."""

  @abstractmethod
  def recall(self, user_contesxt: Dict[str, Any], k:int):
    """Recall n items for user_id."""
    pass