"""Generate a tiny synthetic interaction matrix for demos — no real datasets."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np

from recommenders.base import TrainData

Interaction = Tuple[int, float]


def generate_synthetic_catalog(
    n_users: int = 80,
    n_items: int = 120,
    n_interactions: int = 2400,
    seed: int = 42,
) -> Tuple[TrainData, TrainData, List[int], Dict[int, Set[int]]]:
    """Build train/test splits with a simple leave-last-item protocol.

    Returns
    -------
    train, test, item_ids, test_ground_truth
        ``test_ground_truth[user]`` is the set of held-out positive items.
    """
    rng = np.random.default_rng(seed)
    item_ids = list(range(1, n_items + 1))

    # Latent taste clusters drive co-occurrence so Item-kNN has signal.
    n_clusters = 6
    item_cluster = {i: int((i - 1) * n_clusters / n_items) for i in item_ids}

    train: TrainData = {}
    test: TrainData = {}
    ground_truth: Dict[int, Set[int]] = {}

    for user_id in range(1, n_users + 1):
        preferred = int(rng.integers(0, n_clusters))
        interactions: List[Interaction] = []
        seen: Set[int] = set()

        while len(interactions) < max(8, n_interactions // n_users):
            if rng.random() < 0.75:
                cluster_items = [i for i in item_ids if item_cluster[i] == preferred]
                item_id = int(rng.choice(cluster_items))
            else:
                item_id = int(rng.integers(1, n_items + 1))

            if item_id in seen:
                continue
            rating = float(rng.choice([3.5, 4.0, 4.5, 5.0]))
            interactions.append((item_id, rating))
            seen.add(item_id)

        if len(interactions) < 2:
            continue

        holdout = interactions[-1]
        train[user_id] = interactions[:-1]
        test[user_id] = [holdout]
        ground_truth[user_id] = {holdout[0]}

    return train, test, item_ids, ground_truth