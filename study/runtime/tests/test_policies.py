import math
import random
import unittest

import numpy as np

from budgeted.policies import make_policy


POLICIES = (
    "none", "all", "lru", "lfu", "cost", "coverage", "independent",
    "uniform_weight", "demand_lru", "demand_lfu", "exact_value",
)


def select(policy, pid, views, budget, *, exact_hit=False, features=()):
    return policy.select(
        pid=pid, exact_hit=exact_hit, feature_ids=set(features),
        views=views, budget_bytes=budget,
    )


def run_history(policy, sequence, pool, final_budget):
    """Keep the pool admitted so the final event compares the stated candidates."""
    views = {}
    full_budget = sum(size for size, _, _ in pool.values())
    for step, pid in enumerate(sequence):
        exact_hit = pid in views
        views[pid] = pool[pid]
        budget = final_budget if step == len(sequence) - 1 else full_budget
        kept = select(policy, pid, views, budget, exact_hit=exact_hit)
        views = {key: views[key] for key in kept}
    return set(views)


class ReferenceTests(unittest.TestCase):
    def test_references_and_oversized_views(self):
        views = {"x": (3, 1, 1), "z": (1, 1, 1), "y": (8, 1, 1)}
        none = make_policy("none", {})
        all_views = make_policy("all", {})
        self.assertEqual(select(none, "z", views, 12), set())
        self.assertEqual(select(all_views, "z", views, 12), set(views))
        self.assertEqual(select(all_views, "z", views, 4), {"x", "z"})
        self.assertEqual(select(all_views, "z", views, 3), {"x"})
        self.assertEqual(select(all_views, "z", views, 0), set())
        self.assertEqual(none.metadata_bytes(), 0)
        self.assertEqual(all_views.metadata_bytes(), 0)

    def test_unknown_policy(self):
        with self.assertRaisesRegex(ValueError, "Unknown retention policy"):
            make_policy("recency", {})


class AccessTests(unittest.TestCase):
    def test_feature_touches_only_affect_execution_access_policies(self):
        views = {"z": (1, 1, 1), "a": (1, 1, 1), "c": (1, 1, 1)}
        for name in ("lru", "lfu", "demand_lru", "demand_lfu"):
            with self.subTest(policy=name):
                policy = make_policy(name, {})
                select(policy, "z", {"z": views["z"]}, 2)
                select(policy, "a", {key: views[key] for key in ("z", "a")}, 2)
                expected = {"a", "c"} if name.startswith("demand_") else {"z", "c"}
                self.assertEqual(select(policy, "c", views, 2, features={"z", "absent"}), expected)

    def test_request_without_exact_reuse_does_not_touch_execution_lru(self):
        views = {"z": (1, 1, 1), "a": (1, 1, 1)}
        for name, hit, expected in (
            ("lru", False, {"a", "c"}),
            ("lru", True, {"z", "c"}),
            ("demand_lru", False, {"z", "c"}),
        ):
            with self.subTest(policy=name, exact_hit=hit):
                policy = make_policy(name, {})
                select(policy, "z", {"z": views["z"]}, 2)
                select(policy, "a", views, 2)
                select(policy, "z", views, 2, exact_hit=hit)
                self.assertEqual(select(policy, "c", {**views, "c": (1, 1, 1)}, 2), expected)

    def test_feature_ties_preserve_prior_recency_and_skip_nonfit(self):
        for name in ("lru", "lfu"):
            with self.subTest(policy=name):
                policy = make_policy(name, {})
                views = {"z": (1, 1, 1)}
                select(policy, "z", views, 2)
                views["a"] = (1, 1, 1)
                select(policy, "a", views, 2)
                views["candidate"] = (2, 1, 1)
                self.assertEqual(select(policy, "candidate", views, 1, features={"a", "z"}), {"a"})

    def test_lfu_counts_at_most_one_touch_per_view_and_breaks_ties_by_recency(self):
        policy = make_policy("lfu", {})
        views = {"z": (1, 1, 1)}
        select(policy, "z", views, 2)
        views["a"] = (1, 1, 1)
        select(policy, "a", views, 2)
        select(policy, "z", views, 2, exact_hit=True, features={"z"})
        select(policy, "a", views, 2, exact_hit=True)
        views["c"] = (1, 1, 1)
        self.assertEqual(select(policy, "c", views, 1), {"a"})
        self.assertEqual(policy.metadata_bytes(), 4 + len("a") + 8)

    def test_lfu_drops_evicted_frequency_and_can_reject_readmission(self):
        for name in ("lfu", "demand_lfu"):
            with self.subTest(policy=name):
                policy = make_policy(name, {})
                views = {"wide": (2, 1, 1)}
                for hit in (False, True, True, True):
                    self.assertEqual(select(policy, "wide", views, 3, exact_hit=hit), {"wide"})
                views["hot"] = (1, 1, 1)
                select(policy, "hot", views, 3)
                self.assertEqual(select(policy, "hot", views, 1, exact_hit=True), {"hot"})
                self.assertEqual(policy.metadata_bytes(), 4 + len("hot") + 8)
                self.assertEqual(select(policy, "wide", views, 2), {"hot"})


class ScoreTests(unittest.TestCase):
    def test_coverage_picks_complement_while_independent_picks_duplicates(self):
        embeddings = {"delivery": np.array([1, 0]), "late": np.array([1, 0]), "damage": np.array([0, 1])}
        pool = dict.fromkeys(embeddings, (1, 1, 1))
        history = ["delivery", "late", "delivery", "damage"]
        for name, survivors in (
            ("coverage", {"delivery", "damage"}),
            ("uniform_weight", {"delivery", "damage"}),
            ("independent", {"delivery", "late"}),
        ):
            with self.subTest(policy=name):
                self.assertEqual(run_history(make_policy(name, embeddings), history, pool, 2), survivors)

    def test_cross_uses_known_fraction_and_exact_uses_oracle_fraction(self):
        embeddings = {v: np.array([1, 0]) for v in ("more_oracle", "more_known", "related")}
        pool = {
            "more_oracle": (1, 0.9, 0.9),
            "more_known": (1, 0.1, 1.0),
            "related": (2, 1.0, 1.0),
        }
        # Without cross reuse, direct labels favor more_oracle. With enough
        # related demand, the larger known fraction favors more_known.
        history = ["more_oracle", "more_known"] + ["related"] * 15
        for name, survivor in (
            ("coverage", "more_known"), ("exact_value", "more_oracle"), ("cost", "more_oracle"),
        ):
            with self.subTest(policy=name):
                self.assertEqual(run_history(make_policy(name, embeddings), history, pool, 1), {survivor})

    def test_negative_missing_and_zero_norm_cosine_cannot_harm_exact_value(self):
        pool = {"a": (1, 0.65, 1), "b": (1, 1, 1), "opposite": (2, 1, 1)}
        history = ["a", "b", "a", "opposite"]
        for optional in ({}, {"b": np.array([0, 0])}):
            embeddings = {"a": np.array([2, 0]), "opposite": np.array([-3, 0]), **optional}
            self.assertEqual(run_history(make_policy("independent", embeddings), history, pool, 1), {"a"})

    def test_uniform_weight_and_cost_omit_recency_decay(self):
        pool = {"old": (1, 1, 1), "filler": (2, 1, 1), "young": (1, 1, 1)}
        history = ["old"] * 3 + ["filler"] * 12 + ["young"]
        for name, survivor in (
            ("coverage", "young"), ("exact_value", "young"),
            ("uniform_weight", "old"), ("cost", "old"),
        ):
            with self.subTest(policy=name):
                self.assertEqual(run_history(make_policy(name, {}), history, pool, 1), {survivor})

    def test_history_includes_current_and_expires_at_32_with_utf8_byte_counts(self):
        pool = {"old": (1, 1, 1), "é": (2, 1, 1), "new": (1, 0, 0)}
        for name in ("coverage", "cost", "exact_value"):
            with self.subTest(policy=name):
                policy = make_policy(name, {})
                self.assertEqual(run_history(policy, ["old"] + ["é"] * 30 + ["new"], pool, 1), {"old"})
                self.assertEqual(policy.metadata_bytes(), 2 * 7 + 30 * 6)
                fresh = make_policy(name, {})
                self.assertEqual(fresh.metadata_bytes(), 0)
                self.assertEqual(run_history(fresh, ["old"] + ["é"] * 31 + ["new"], pool, 1), {"new"})
                self.assertEqual(fresh.metadata_bytes(), 7 + 31 * 6)

    def test_benefit_is_per_byte_and_does_not_assume_equal_view_sizes(self):
        pool = {"wide": (3, 1, 1), "small": (1, 0.45, 0.45), "over": (5, 1, 1)}
        for name in ("coverage", "independent", "cost", "exact_value"):
            with self.subTest(policy=name):
                self.assertEqual(run_history(make_policy(name, {}), list(pool), pool, 3), {"small"})

    def test_free_views_are_included_in_coverage_before_ranking_paid_views(self):
        embeddings = {"redundant": np.array([1, 0]), "free": np.array([1, 0]), "other": np.array([0, 1])}
        pool = {"redundant": (1, 1, 1), "other": (1, 0.2, 0.2), "free": (0, 1, 1)}
        kept = run_history(make_policy("coverage", embeddings), list(pool), pool, 1)
        self.assertEqual(kept, {"free", "other"})

    def test_exact_similarity_is_replaced_by_oracle_fraction_and_ties_are_stable(self):
        pool = {"last": (2, 0, 0), "z": (1, 0, 1), "a": (1, 0, 1)}
        embeddings = {"z": np.array([1, 0]), "a": np.array([0, 1])}
        for name in ("coverage", "independent"):
            with self.subTest(policy=name):
                history = ["a", "z", "last"]
                exact_pool = {**pool, "a": (1, 0.2, 0.2)}
                kept = run_history(make_policy(name, embeddings), history, exact_pool, 1)
                self.assertEqual(kept, {"a"})
                # Zero scores favor the newest observed candidate, here z.
                self.assertEqual(run_history(make_policy(name, embeddings), history, pool, 1), {"z"})
                # With no historical occurrence, use stable ID order.
                for views in (pool, dict(reversed(list(pool.items())))):
                    self.assertEqual(select(make_policy(name, embeddings), "last", views, 1), {"a"})

    def test_vectorized_coverage_matches_scalar_greedy_on_variable_sizes(self):
        rng = random.Random(117)
        pids = list("abcdef")
        for _ in range(24):
            vectors = {pid: [rng.uniform(-2, 2) for _ in range(3)] for pid in pids}
            embeddings = {pid: np.array(vector) for pid, vector in vectors.items()}
            norms = {pid: math.sqrt(sum(x * x for x in vector)) for pid, vector in vectors.items()}
            pool = {pid: (rng.randint(1, 4), rng.uniform(0, 0.5), rng.uniform(0.5, 1)) for pid in pids}
            history = pids + rng.choices(pids, k=12)
            budget = rng.randint(3, 8)
            newest_first = list(reversed(history))
            benefits = {}
            for view_id in pids:
                _, oracle, known = pool[view_id]
                benefits[view_id] = []
                for query in newest_first:
                    dot = sum(x * y for x, y in zip(vectors[view_id], vectors[query]))
                    cosine = dot / (norms[view_id] * norms[query])
                    benefits[view_id].append(oracle if view_id == query else max(0, cosine) * known)

            expected = set()
            covered = [0.0] * len(history)
            remaining = budget
            while fits := [pid for pid in pids if pid not in expected and pool[pid][0] <= remaining]:
                def rank(view_id):
                    delta = sum(
                        2 ** (-age / 8) * max(0, value - covered[age])
                        for age, value in enumerate(benefits[view_id])
                    )
                    return -delta / pool[view_id][0], newest_first.index(view_id), view_id

                best = min(fits, key=rank)
                expected.add(best)
                remaining -= pool[best][0]
                covered = [max(old, new) for old, new in zip(covered, benefits[best])]
            self.assertEqual(run_history(make_policy("coverage", embeddings), history, pool, budget), expected)


class InvariantTests(unittest.TestCase):
    def test_replays_are_deterministic_bounded_and_cannot_resurrect(self):
        rng = random.Random(50600)
        pids = ["a", "bc", "é", "d", "ef", "g", "h", "ix"]
        pool = {pid: (size, size / 10, size / 9) for size, pid in enumerate(pids)}
        embeddings = {pid: np.array([rng.random(), rng.uniform(-1, 1)]) for pid in pids}
        events = [(rng.choice(pids), rng.randrange(12), set(rng.sample(pids, 3))) for _ in range(150)]
        for name in POLICIES:
            with self.subTest(policy=name):
                first, second = make_policy(name, embeddings), make_policy(name, embeddings)
                self.assertEqual(first.metadata_bytes(), 0)
                kept = set()
                for pid, budget, features in events:
                    available = kept | {pid}
                    views = {key: pool[key] for key in sorted(available)}
                    hit = pid in kept
                    touches = features & kept
                    kept = select(first, pid, views, budget, exact_hit=hit, features=touches)
                    self.assertLessEqual(kept, available)
                    self.assertLessEqual(sum(pool[key][0] for key in kept), budget)
                    self.assertEqual(
                        kept, select(second, pid, dict(reversed(list(views.items()))), budget,
                                     exact_hit=hit, features=touches),
                    )
                    self.assertEqual(first.metadata_bytes(), second.metadata_bytes())
                    self.assertLessEqual(first.metadata_bytes(), 32 * 6)


if __name__ == "__main__":
    unittest.main()
