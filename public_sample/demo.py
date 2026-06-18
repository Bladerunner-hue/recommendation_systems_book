#!/usr/bin/env python3
"""Run the public portfolio sample: synthetic data + two recommenders."""

from __future__ import annotations

from recommenders import ItemKNNRecommender, PopularityRecommender
from metrics import evaluate_models
from synthetic_data import generate_synthetic_catalog


def main() -> None:
    train, _test, item_ids, ground_truth = generate_synthetic_catalog()
    train_seen = {uid: {i for i, _ in items} for uid, items in train.items()}

    models = [
        PopularityRecommender(),
        ItemKNNRecommender(n_neighbors=20),
    ]
    for model in models:
        model.fit(train, item_ids)

    results = evaluate_models(
        models,
        users=ground_truth.keys(),
        ground_truth=ground_truth,
        k=10,
        train_seen=train_seen,
    )

    print("=" * 60)
    print("  Recommendation Systems — Public Portfolio Sample")
    print("=" * 60)
    print(f"Users: {len(train)}  Items: {len(item_ids)}  (synthetic, no real data)\n")

    for name, metrics in results.items():
        print(f"  {name}")
        print(f"    Precision@10 : {metrics['Precision@10']:.4f}")
        print(f"    NDCG@10      : {metrics['NDCG@10']:.4f}")
        print(f"    users scored : {int(metrics['users'])}\n")

    demo_user = next(iter(train))
    exclude = train_seen[demo_user]
    print(f"Sample recommendations for user {demo_user}:")
    for model in models:
        recs = model.recommend(demo_user, k=5, exclude=exclude)
        print(f"  {model.name:12s} → {recs}")


if __name__ == "__main__":
    main()