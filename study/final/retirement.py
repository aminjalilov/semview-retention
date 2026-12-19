"""Canonical policy adapter distilled from the continuous Reviews development replay."""

from array import array
from collections import deque
import math
from statistics import median


N_KEYS = 40
PID_MAX_BYTES = 32
DEADLINE_SCALE = 2.2
WINDOW_LIMIT = 128


def doubles(n):
    return array("d", [0.]) * n


def words(n):
    return array("I", [0]) * n


def nbytes(*arrays):
    return sum(len(a) * (a.itemsize if isinstance(a, array) else 1) for a in arrays)


def take_order(ordered, views, budget):
    selected = set()
    for key in ordered:
        size = views[key][0]
        if size <= budget:
            selected.add(key)
            budget -= size
    return selected


def fit(views, budget, rank):
    return take_order(sorted(views, key=rank, reverse=True), views, budget)


class Indexed:
    def __init__(self, pids):
        self.pids = tuple(pids)
        if len(self.pids) != N_KEYS or len(set(self.pids)) != N_KEYS:
            raise ValueError("expected forty distinct predicate identities")
        lengths = [len(pid.encode("utf-8")) for pid in self.pids]
        if any(size > PID_MAX_BYTES for size in lengths):
            raise ValueError("predicate exceeds the metadata layout bound")
        self.identity_bytes = sum(4 + size for size in lengths)


class Cost(Indexed):
    def __init__(self, pids, size=32):
        super().__init__(pids)
        self.size = size
        self.history = bytearray()

    def select_at(self, now, *, pid, exact_hit, feature_ids, views, budget_bytes):
        if len(self.history) == self.size:
            del self.history[0]
        self.history.append(self.pids.index(pid))
        if sum(view[0] for view in views.values()) <= budget_bytes:
            return set(views)
        weights = {}
        for index in reversed(self.history):
            key = self.pids[index]
            weights[key] = weights.get(key, 0) + 1
        recency = {pid: age for age, pid in enumerate(weights)}

        def order(pid):
            size, exact, _ = views[pid]
            return -weights.get(pid, 0) * exact / max(size, 1), recency.get(pid, len(self.history)), pid

        return take_order(sorted(views, key=order), views, budget_bytes)

    def metadata_bytes(self):
        return self.identity_bytes + len(self.history) + 4


class Pin:
    def select_at(self, now, *, pid, exact_hit, feature_ids, views, budget_bytes):
        # Insertion order puts every incumbent before a newly materialized view.
        return take_order(views, views, budget_bytes)

    def metadata_bytes(self):
        return 0


class Aged(Indexed):
    def __init__(self, pids, span, mass=False):
        super().__init__(pids)
        self.rate = math.log(2) / span if span else 0.
        self.mass = mass
        self.last = doubles(N_KEYS)
        self.counts = doubles(N_KEYS)

    def select_at(self, now, *, pid, exact_hit, feature_ids, views, budget_bytes):
        index = self.pids.index(pid)
        self.counts[index] = 1 + self.counts[index] * math.exp(-self.rate * (now - self.last[index]))
        self.last[index] = now

        def rank(candidate):
            i = self.pids.index(candidate)
            score = self.counts[i] * math.exp(-self.rate * (now - self.last[i]))
            if self.mass:
                score *= views[candidate][1]
            return score, self.last[i], candidate

        return fit(views, budget_bytes, rank)

    def metadata_bytes(self):
        return self.identity_bytes + nbytes(self.last, self.counts) + 16


class Window(Indexed):
    def __init__(self, pids, span=96):
        super().__init__(pids)
        self.span = span
        self.recent = deque()
        self.last = doubles(N_KEYS)
        self.counts = bytearray(N_KEYS)
        self.live = 0

    def select_at(self, now, *, pid, exact_hit, feature_ids, views, budget_bytes):
        i = self.pids.index(pid)
        previous = self.last[i]
        self.last[i] = now
        while self.recent and (self.recent[0][0] <= now - self.span or len(self.recent) >= WINDOW_LIMIT):
            _, index = self.recent.popleft()
            self.counts[index] -= 1
        self.recent.append((now, i))
        self.counts[i] += 1
        if (sum(size for size, _, _ in views.values()) > budget_bytes
                and not self.live & (1 << i) and (not previous or now - previous > 96.)):
            views = {key: summary for key, summary in views.items() if key != pid}

        def rank(candidate):
            index = self.pids.index(candidate)
            size, mass, _ = views[candidate]
            return self.counts[index] * mass / max(size, 1), self.last[index], candidate

        keep = fit(views, budget_bytes, rank)
        self.live = sum(1 << self.pids.index(key) for key in keep)
        return keep

    def metadata_bytes(self):
        return self.identity_bytes + nbytes(self.last, self.counts) + 9 * len(self.recent) + 16


class Retirement(Indexed):
    def __init__(self, pids, *, rule, exact_weight=True, stop=4, prior=6, downweight=.15):
        super().__init__(pids)
        if rule not in {"cutoff", "learned", "pooled"} or not 1 <= stop <= 8 or prior <= 0:
            raise ValueError("invalid retirement configuration")
        if not 0 <= downweight <= 1 or not isinstance(exact_weight, bool):
            raise ValueError("invalid retirement weighting")
        self.rule, self.exact_weight, self.stop, self.prior = rule, exact_weight, stop, prior
        self.downweight = downweight
        self.previous = doubles(N_KEYS)
        self.short = doubles(N_KEYS)
        self.last_query = words(N_KEYS)
        self.count = doubles(N_KEYS)
        self.pending = bytearray(N_KEYS)
        self.run = bytearray(N_KEYS)
        self.confirmed = bytearray(N_KEYS)
        self.observations = words(9)
        self.returns = words(9)
        self.position = self.trials = self.hits = 0
        self.origin = self.now = 0.
        self.decay = math.log(2) / 32.
        self.normalizer = -math.expm1(-self.decay)

    def observe(self, index, now):
        if not math.isfinite(now) or not now > self.now or self.position + 1 >= 2**32:
            raise ValueError("the continuous clock and request counter must increase")
        self.position += 1
        self.now = now
        if self.position == 1:
            self.origin = now
        for key, is_pending in enumerate(self.pending):
            if not is_pending:
                continue
            deadline = self.previous[key] + DEADLINE_SCALE * self.short[key]
            if now > deadline or key == index:
                bucket = self.run[key]
                self.observations[bucket] += 1
                self.trials += 1
                if key == index and now <= deadline:
                    self.returns[bucket] += 1
                    self.hits += 1
                self.pending[key] = 0

        previous = self.previous[index]
        typical = self.short[index]
        if not previous:
            evidence = [gap for gap, confirmed in zip(self.short, self.confirmed) if confirmed]
            if len(evidence) >= 4:
                self.short[index] = median(evidence)
            self.run[index] = 1
        else:
            gap = now - previous
            if not typical:
                self.short[index], self.run[index] = gap, 1
            elif gap <= DEADLINE_SCALE * typical:
                self.confirmed[index] = 1
                self.short[index] = .75 * typical + .25 * gap
                self.run[index] = min(self.run[index] + 1, 8)
            else:
                self.short[index], self.run[index] = min(1.06 * typical, gap), 1
        self.pending[index] = bool(self.short[index])
        self.previous[index] = now
        age = self.position - self.last_query[index]
        self.count[index] = 1 + self.count[index] * math.exp(-self.decay * age)
        self.last_query[index] = self.position

    def select_at(self, now, *, pid, exact_hit, feature_ids, views, budget_bytes):
        self.observe(self.pids.index(pid), now)
        if sum(summary[0] for summary in views.values()) <= budget_bytes:
            return set(views)
        pooled = (self.hits + 2) / (self.trials + 4)
        events_per_unit = self.position / (now - self.origin + 1.)
        if self.rule == "learned":
            continuation = [(success + self.prior * pooled) / (observed + self.prior)
                            for success, observed in zip(self.returns, self.observations)]

        def rank(candidate):
            i = self.pids.index(candidate)
            age = self.position - self.last_query[i]
            score = .15 * self.normalizer * self.count[i] * math.exp(-self.decay * age)
            if self.pending[i]:
                typical = self.short[i]
                elapsed = now - self.previous[i]
                urgency = 1 / (1 + abs(elapsed / typical - 1))
                if self.rule == "cutoff":
                    probability = pooled * (self.downweight if self.run[i] >= self.stop else 1.)
                else:
                    probability = pooled if self.rule == "pooled" else continuation[self.run[i]]
                score += probability * urgency / (typical * events_per_unit)
            if self.exact_weight:
                size, mass, _ = views[candidate]
                score *= (.25 + .75 * mass) / max(size, 1)
            return score, self.last_query[i], candidate

        return fit(views, budget_bytes, rank)

    def diagnostics(self):
        return {"reason": self.rule, "observed_bins": list(self.observations),
                "returned_bins": list(self.returns), "pending_count": sum(self.pending)}

    def metadata_bytes(self):
        state = nbytes(self.previous, self.short, self.last_query, self.count, self.pending,
                       self.run, self.confirmed, self.observations, self.returns)
        return self.identity_bytes + state + 64


def make_policy(name, embeddings, settings):
    pids = tuple(embeddings)
    if name in {"retirement-cutoff", "retirement-pooled", "retirement-learned", "retirement-unweighted"}:
        return Retirement(pids, **settings)
    if name == "pin" and not settings:
        return Pin()
    if name == "cost32":
        return Cost(pids, **settings)
    if name in {"cumulative-exact", "age128"}:
        return Aged(pids, **settings)
    if name == "window96":
        return Window(pids, **settings)
    raise ValueError(f"unknown policy extension {name!r}")
