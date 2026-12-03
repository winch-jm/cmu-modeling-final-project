"""Response-independent target partitions and nested proportional sample orders."""

from dataclasses import asdict, dataclass
from itertools import combinations
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TargetPartition:
    run_id: str
    protocol: str
    repeat: int
    seed: int
    train_ids: tuple
    validation_ids: tuple
    test_ids: tuple
    unused_ids: tuple = ()
    parent_run_id: str | None = None
    heldout_clusters: tuple = ()
    ordering_seed: int | None = None

    def validate(self, target_ids):
        parts = [set(self.train_ids), set(self.validation_ids), set(self.test_ids), set(self.unused_ids)]
        if any(len(values) != len(set(values)) for values in
               (self.train_ids, self.validation_ids, self.test_ids, self.unused_ids)):
            raise ValueError("A partition contains duplicate target IDs.")
        if any(parts[i] & parts[j] for i in range(4) for j in range(i + 1, 4)):
            raise ValueError("A target occurs in more than one partition.")
        if set.union(*parts) != set(target_ids) or not all(parts[:3]):
            raise ValueError("Partitions must cover the target pool and have nonempty train/validation/test sets.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, record):
        record = record.copy()
        for key in ("train_ids", "validation_ids", "test_ids", "unused_ids", "heldout_clusters"):
            record[key] = tuple(record.get(key, ()))
        return cls(**record)

    def assignments(self, targets):
        self.validate(targets["target_contrast"])
        result = targets.copy()
        assignments = {target: split for split, ids in
                       (("train", self.train_ids), ("validation", self.validation_ids),
                        ("test", self.test_ids), ("unused", self.unused_ids)) for target in ids}
        result["split"] = result["target_contrast"].map(assignments)
        result["run_id"], result["seed"] = self.run_id, self.seed
        return result


def go_breadth_categories(counts, low_max=2, medium_max=3):
    """Fixed external-annotation cutoffs; no response-derived thresholds."""
    if not 1 <= low_max < medium_max:
        raise ValueError("GO breadth cutoffs must be positive and increasing.")
    numeric = pd.to_numeric(counts, errors="raise").fillna(0)
    if numeric.lt(0).any() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError("GO Slim annotation counts must be nonnegative integers.")
    return pd.Series(np.select(
        [numeric.le(0), numeric.le(low_max), numeric.le(medium_max)],
        ["unannotated", "low", "medium"], default="high",
    ), index=counts.index)


def balanced_target_order(targets, seed, primary="leiden_cluster", secondary="go_breadth_category"):
    """Nested random order with hierarchical largest-deficit proportional allocation.

    Select the cluster most behind its desired cumulative proportion, then the
    category most behind its within-cluster proportion, then the next shuffled
    target in that cell. Every prefix is a valid sample without replacement.
    Sparse cells are not forced into small prefixes.
    """
    if targets["target_contrast"].duplicated().any() or targets[[primary, secondary]].isna().any().any():
        raise ValueError("Balanced ordering needs unique target IDs and complete stratum labels.")
    rng = np.random.default_rng(seed)
    frame = targets.copy()
    frame[primary], frame[secondary] = frame[primary].astype(str), frame[secondary].astype(str)
    clusters = sorted(frame[primary].unique())
    cluster_counts = frame[primary].value_counts().to_dict()
    cluster_ties = {cluster: rng.random() for cluster in clusters}
    allocated = dict.fromkeys(clusters, 0)
    cells, cell_allocated, category_counts, category_ties = {}, {}, {}, {}
    for cluster in clusters:
        subset = frame[frame[primary].eq(cluster)]
        category_counts[cluster] = subset[secondary].value_counts().to_dict()
        for category in sorted(category_counts[cluster]):
            key = cluster, category
            ids = sorted(subset.loc[subset[secondary].eq(category), "target_contrast"].astype(str))
            cells[key] = rng.permutation(ids).tolist()
            cell_allocated[key] = 0
            category_ties[key] = rng.random()
    result = []
    for step in range(1, len(frame) + 1):
        available = [cluster for cluster in clusters if allocated[cluster] < cluster_counts[cluster]]
        cluster = max(available, key=lambda key: (
            step * cluster_counts[key] / len(frame) - allocated[key], cluster_ties[key],
        ))
        categories = [category for category in category_counts[cluster]
                      if cell_allocated[cluster, category] < category_counts[cluster][category]]
        category = max(categories, key=lambda key: (
            (allocated[cluster] + 1) * category_counts[cluster][key] / cluster_counts[cluster]
            - cell_allocated[cluster, key], category_ties[cluster, key],
        ))
        result.append(cells[cluster, category][cell_allocated[cluster, category]])
        cell_allocated[cluster, category] += 1
        allocated[cluster] += 1
    return result


def feasible_cluster_holdouts(targets, test_budget, tolerance=2):
    counts = targets["leiden_cluster"].astype(str).value_counts()
    excluded = counts[counts.gt(test_budget)].astype(int).to_dict()
    eligible = sorted(counts[counts.le(test_budget)].index)
    candidates = []
    for number in range(1, len(eligible) + 1):
        for subset in combinations(eligible, number):
            size = int(counts.loc[list(subset)].sum())
            if abs(size - test_budget) <= tolerance:
                candidates.append({"clusters": subset, "n_test": size, "budget_difference": abs(size - test_budget)})
    return sorted(candidates, key=lambda item: (item["budget_difference"], item["clusters"])), excluded


def build_protocol_plan(targets, repeats=5, base_seed=20261202, learning_sizes=(25, 50, 100, 150),
                        test_fraction=0.15, validation_fraction=0.15, cluster_tolerance=2):
    columns = {"target_contrast", "leiden_cluster", "go_breadth_category"}
    if not columns.issubset(targets) or targets["target_contrast"].duplicated().any():
        raise ValueError("Protocol planning requires unique targets and cluster/GO-category metadata.")
    ids = np.array(sorted(targets["target_contrast"].astype(str)))
    n_test = int(round(len(ids) * test_fraction))
    n_validation = int(round(len(ids) * validation_fraction))
    n_train = len(ids) - n_test - n_validation
    if not 0 < min(learning_sizes) <= max(learning_sizes) < n_train:
        raise ValueError("Learning sizes must be positive and smaller than the full parent training set.")
    plan, orders = [], {}
    for repeat in range(repeats):
        seed = base_seed + repeat
        shuffled = np.random.default_rng(seed).permutation(ids)
        parent = TargetPartition(
            f"random_{repeat:02d}", "random_holdout", repeat, seed,
            tuple(sorted(shuffled[:n_train])), tuple(sorted(shuffled[n_train:n_train + n_validation])),
            tuple(sorted(shuffled[n_train + n_validation:])),
        )
        plan.append(parent)
        ordering_seed = base_seed + 10000 + repeat
        order = balanced_target_order(targets[targets["target_contrast"].isin(parent.train_ids)], ordering_seed)
        orders[parent.run_id] = {"seed": ordering_seed, "ordered_training_ids": order}
        for size in sorted(set(learning_sizes) | {n_train}):
            subset = tuple(sorted(order[:size]))
            plan.append(TargetPartition(
                f"learning_{repeat:02d}_n{size:03d}", "training_size", repeat, seed, subset,
                parent.validation_ids, parent.test_ids, tuple(sorted(set(parent.train_ids) - set(subset))),
                parent.run_id, (), ordering_seed,
            ))
    candidates, excluded = feasible_cluster_holdouts(targets, n_test, cluster_tolerance)
    if len(candidates) < repeats:
        raise ValueError(f"Only {len(candidates)} whole-cluster combinations fit a test budget of {n_test} ± {cluster_tolerance}; {repeats} required. Oversized clusters: {excluded}")
    # Prefer exact test sizes. Among ties, prefer a different held-out target set.
    remaining, chosen_targets, selected_holdouts = candidates.copy(), [], []
    for repeat in range(repeats):
        seed = base_seed + 1000 + repeat
        rng = np.random.default_rng(seed)
        best_distance = min(record["budget_difference"] for record in remaining)
        shortlist = [record for record in remaining if record["budget_difference"] == best_distance]
        rng.shuffle(shortlist)
        def diversity(record):
            held = set(targets.loc[targets["leiden_cluster"].astype(str).isin(record["clusters"]), "target_contrast"])
            return min((1 - len(held & old) / len(held | old) for old in chosen_targets), default=1)
        selected = max(shortlist, key=diversity)
        remaining.remove(selected)
        test_ids = set(targets.loc[targets["leiden_cluster"].astype(str).isin(selected["clusters"]), "target_contrast"])
        rest = rng.permutation(sorted(set(ids) - test_ids))
        partition = TargetPartition(
            f"cluster_{repeat:02d}", "cluster_holdout", repeat, seed,
            tuple(sorted(rest[n_validation:])), tuple(sorted(rest[:n_validation])), tuple(sorted(test_ids)),
            heldout_clusters=selected["clusters"],
        )
        chosen_targets.append(test_ids)
        selected_holdouts.append(selected)
        plan.append(partition)
    for partition in plan:
        partition.validate(ids)
    return sorted(plan, key=lambda value: (value.protocol, value.repeat, len(value.train_ids))), {
        "pool_size": len(ids), "parent_train_size": n_train, "target_validation_size": n_validation,
        "target_test_size": n_test, "repeats": repeats, "base_seed": base_seed,
        "oversized_clusters_excluded_from_cluster_test": excluded,
        "cluster_candidate_count": len(candidates), "selected_cluster_holdouts": selected_holdouts,
        "nested_orders": orders, "learning_sizes": sorted(set(learning_sizes) | {n_train}),
        "sampling": "hierarchical largest-deficit proportional order: cluster, GO category, shuffled targets",
    }


def save_protocol_plan(plan, targets, directory, metadata):
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for partition in plan:
        partition.assignments(targets).to_csv(directory / f"{partition.run_id}.csv", index=False)
    (directory / "plan.json").write_text(json.dumps({"metadata": metadata, "partitions": [p.to_dict() for p in plan]}, indent=2) + "\n")
