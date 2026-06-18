"""Lightweight offline metrics for the public demo."""

from __future__ import annotations

from typing import Dict, Iterable, List, Set

import numpy as np


def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = recommended[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant)
    return hits / k


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_models(
    models: Iterable,
    users: Iterable[int],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
    train_seen: Dict[int, Set[int]] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Mean Precision@k and NDCG@k across users."""
    train_seen = train_seen or {}
    scores: Dict[str, List[tuple[float, float]]] = {}

    for user_id in users:
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        exclude = train_seen.get(user_id, set())
        for model in models:
            recs = model.recommend(user_id, k=k, exclude=exclude)
            p = precision_at_k(recs, relevant, k)
            n = ndcg_at_k(recs, relevant, k)
            scores.setdefault(model.name, []).append((p, n))

    return {
        name: {
            f"Precision@{k}": float(np.mean([p for p, _ in vals])),
            f"NDCG@{k}": float(np.mean([n for _, n in vals])),
            "users": len(vals),
        }
        for name, vals in scores.items()
    }