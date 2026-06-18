"""Item-based k-nearest-neighbour collaborative filtering."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set

import numpy as np
from scipy.sparse import csr_matrix

from .base import Recommender, TrainData


class ItemKNNRecommender(Recommender):
    """Score candidates by cosine similarity to items the user already liked."""

    name = "ItemKNN"

    def __init__(self, n_neighbors: int = 20) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, train: TrainData, item_ids: List[int]) -> None:
        self._item_ids = list(item_ids)
        self._item2idx = {i: idx for idx, i in enumerate(self._item_ids)}
        user_ids = sorted(train.keys())
        user2idx = {u: idx for idx, u in enumerate(user_ids)}

        rows, cols = [], []
        for uid, interactions in train.items():
            u_idx = user2idx[uid]
            for item_id, _ in interactions:
                if item_id in self._item2idx:
                    rows.append(self._item2idx[item_id])
                    cols.append(u_idx)

        n_items = len(self._item_ids)
        n_users = len(user_ids)
        binary = csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(n_items, n_users),
            dtype=np.float64,
        )

        norms = np.sqrt(np.asarray(binary.multiply(binary).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        binary_norm = binary.multiply(1.0 / norms[:, np.newaxis])
        self._item_sim = binary_norm @ binary_norm.T

        self._user_items: Dict[int, List[int]] = {
            uid: [i for i, _ in interactions if i in self._item2idx]
            for uid, interactions in train.items()
        }

        pop: Dict[int, int] = defaultdict(int)
        for interactions in train.values():
            seen: Set[int] = set()
            for item_id, _ in interactions:
                if item_id not in seen:
                    pop[item_id] += 1
                    seen.add(item_id)
        self._pop_fallback = sorted(pop.keys(), key=lambda i: (-pop[i], i))

    def recommend(
        self,
        user_id: int,
        k: int,
        exclude: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude or set()
        history = self._user_items.get(user_id, [])
        if not history:
            return self._fallback(k, exclude)

        scores: Dict[int, float] = defaultdict(float)
        n_neighbors = min(self.n_neighbors, self._item_sim.shape[0])

        for item_id in history:
            i_idx = self._item2idx[item_id]
            sim_row = self._item_sim[i_idx].toarray().ravel()
            sim_row[i_idx] = -1.0
            neigh = np.argpartition(-sim_row, n_neighbors)[:n_neighbors]
            neigh = neigh[sim_row[neigh] > 0]
            for n_idx in neigh:
                candidate = self._item_ids[n_idx]
                if candidate in exclude:
                    continue
                scores[candidate] += float(sim_row[n_idx])

        if not scores:
            return self._fallback(k, exclude)

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return [item_id for item_id, _ in ranked[:k]]

    def _fallback(self, k: int, exclude: Set[int]) -> List[int]:
        out: List[int] = []
        for item_id in self._pop_fallback:
            if item_id in exclude:
                continue
            out.append(item_id)
            if len(out) >= k:
                break
        return out