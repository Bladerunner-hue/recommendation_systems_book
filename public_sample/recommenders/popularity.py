"""Global popularity baseline — strong non-personalized comparator."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set

from .base import Recommender, TrainData


class PopularityRecommender(Recommender):
    """Recommend globally most-interacted items (unique users per item)."""

    name = "Popularity"

    def fit(self, train: TrainData, item_ids: List[int]) -> None:
        counts: Dict[int, int] = defaultdict(int)
        for interactions in train.values():
            seen: Set[int] = set()
            for item_id, _ in interactions:
                if item_id not in seen:
                    counts[item_id] += 1
                    seen.add(item_id)
        self._ranking = sorted(counts.keys(), key=lambda i: (-counts[i], i))

    def recommend(
        self,
        user_id: int,
        k: int,
        exclude: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude or set()
        out: List[int] = []
        for item_id in self._ranking:
            if item_id in exclude:
                continue
            out.append(item_id)
            if len(out) >= k:
                break
        return out