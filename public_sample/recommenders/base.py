"""Minimal recommender interface for the public portfolio sample."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple

Interaction = Tuple[int, float]  # (item_id, rating)
TrainData = Dict[int, List[Interaction]]


class Recommender(ABC):
    """Fit on training interactions, then produce top-k item lists per user."""

    name: str = "BaseRecommender"

    @abstractmethod
    def fit(self, train: TrainData, item_ids: List[int]) -> None:
        """Learn from historical user–item interactions."""

    @abstractmethod
    def recommend(
        self,
        user_id: int,
        k: int,
        exclude: Optional[Set[int]] = None,
    ) -> List[int]:
        """Return up to k item ids, highest rank first."""