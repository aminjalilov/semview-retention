"""The continuous development calendar and a six-run spaced-report transfer."""

from dataclasses import dataclass, replace
import hashlib
import random


@dataclass(frozen=True)
class Schedule:
    panel: int
    rounds: tuple[int, ...]
    period: float
    idle: float
    jitter: float
    scans: float
    drop: float = 0.
    shared: float = 0.


FAMILIES = {
    "spaced4": Schedule(1, (4,), 13, 70, .17, .05),
    "report5": Schedule(1, (5,), 11, 54, .14, .06),
    "monitor4": Schedule(4, (4,), 15, 76, .14, .09),
    "var_noisy": Schedule(4, (2, 3, 4, 5, 6, 8), 15, 76, .35, .27, .13, .30),
}
FAMILIES["spaced6"] = replace(FAMILIES["spaced4"], rounds=(6,))


def seed_stream(label, seed, family):
    data = f"cs50600-retirement:{label}:{family}:{seed}".encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def trace(family, seed, length, pids):
    if len(pids) != 40 or len(set(pids)) != 40:
        raise ValueError("expected forty distinct predicate identities")
    settings = FAMILIES[family]
    streams = {name: seed_stream(name, seed, family) for name in ("keys", "calendar", "scans")}
    panel_rng, schedule, scans = (random.Random(value) for value in streams.values())
    pool = panel_rng.sample(range(len(pids)), len(pids))
    duration = 2500
    events = []
    for start in range(0, len(pool), settings.panel):
        panel = pool[start:start + settings.panel]
        if panel_rng.random() < settings.shared:
            panel[-1] = panel_rng.choice([key for key in pool if key not in panel])
        period = settings.period * schedule.uniform(.80, 1.20)
        now = 1. + schedule.uniform(0, settings.idle)
        while now < duration:
            rounds = schedule.choice(settings.rounds)
            for turn in range(rounds):
                order = schedule.sample(panel, len(panel))
                for i, key in enumerate(order):
                    if schedule.random() >= settings.drop:
                        events.append((now + i * .42 + schedule.random() * .30, key, False))
                if turn + 1 < rounds:
                    now += period * schedule.uniform(1 - settings.jitter, 1 + settings.jitter)
            now += settings.idle * schedule.uniform(.65, 1.35)
    scan_count = round(len(events) * settings.scans / (1 - settings.scans))
    for _ in range(round(scan_count / 5)):
        start_at = scans.uniform(1, duration)
        for i, key in enumerate(scans.sample(pool, k=scans.randint(2, 8))):
            events.append((start_at + i * scans.uniform(.12, .42), key, True))
    events.sort()
    selected = events[:length]
    order = [pids[key] for _, key, _ in selected]
    ticks = [tick for tick, _, _ in selected]
    if len(ticks) != length or not all(b > a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("the calendar must yield strictly increasing continuous arrivals")
    if len(set(order)) < 35:
        raise ValueError("insufficient realized key coverage")
    return {"sequence": order, "times": ticks, "scan_requests": sum(flag for _, _, flag in selected),
            "arrival_seed": seed, "arrival_streams": streams}
