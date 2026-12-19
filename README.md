# Semantic view retention under a memory budget

Amin Jalilov and Fakhri Mammadli

Cutoff-4 is an online policy for deciding which semantic filter views to retain. The study evaluates how reusing exact labels through SemViews’ `CertifiedFilter` changes the cost of repeated filtering under a memory budget.

## Verify the results offline

From the repository root, run this command with Python 3.10 or later. The verifier uses the standard library.

```sh
python3 -B results/verify.py
```

It verifies the compact exports and recomputes 166 policy summaries and 130 paired contrasts, including their confidence intervals, from 108 traces and 2,088 runs. The [results guide](results/README.md) describes the tables, bootstrap draws, and provenance.

The optional `v2-retirement-query-measurements.zip` and `v2-retirement-query-measurements.zip.sha256` files are intended for the `v1.0.0` release. With the ZIP in a sibling `release-assets/` directory, run this command from the repository root to verify its checksum and reconcile all 1,670,400 query measurements with the compact run summaries.

```sh
python3 -B results/verify.py --archive ../release-assets/v2-retirement-query-measurements.zip
```

## Results

The primary comparison is Cutoff-4 versus Pin-first-K on regular Reviews traces. Pin-first-K keeps views for the first K distinct filters it encounters and merges newly acquired labels into those views on repeat requests. Both policies have 40,000 payload bytes, enough for 16 packed views, and a separate 3,072-byte logical metadata allowance. Charged rows are newly acquired exact labels. The table reports weighted means per 800-request trace, with paired 95% bootstrap intervals for savings versus Pin-first-K.

| Dataset | Cutoff-4 charged rows | Pin-first-K charged rows | Savings (95% CI) | Cutoff-4 precision / recall | Cutoff-4 quality misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reviews | 1,336,609 | 1,705,179 | 21.61% (20.18%–23.14%) | 0.9927 / 0.9794 | 96 / 28,800 |
| GoEmotions | 1,164,948 | 1,372,384 | 15.12% (13.47%–16.78%) | 0.9764 / 0.9674 | 34 / 28,800 |

The regular mix gives spaced-four, report-five, and monitor-four weights of 25%, 25%, and 50%, with 12 matched traces per dataset and workload. It favors a four-round cutoff. Learned was the closest regular rival. Cutoff-4 used 2.11% fewer charged rows than Learned on Reviews and 2.88% fewer on GoEmotions. Cutoff-4 used more charged rows than Pin-first-K in the variable noisy control on both datasets. On six-round Reviews traces, it saved 17.60% versus Pin-first-K and used 7.71% more charged rows than Learned.

Arrivals are synthetic. A quality miss occurs when precision or recall against the recorded reference falls below 0.90. The replay measures label acquisition and logical storage. Live service latency, provider charges, and total process memory are outside its scope. [Frozen policy metrics](results/policy-metrics.tsv) · [Paired contrasts](results/lead-contrasts.tsv)

## How Cutoff-4 scores a view

Cutoff-4 updates its demand counts and short-gap estimates after each request. When the catalog exceeds the payload cap, it ranks views by this score.

```text
score = (0.15 × normalized decayed demand + return bonus) × (0.25 + 0.75 × exact-label fraction) / bytes
```

Each request adds one to its filter’s demand count. The weight of a past request halves every 32 arrivals across all filters, and a fixed normalization scales the count. The score always multiplies normalized decayed demand by 0.15.

While a repeat is pending, the return bonus uses the pooled probability of a repeat within 2.2 typical gaps. Its timing weight peaks one typical gap after the last request. The bonus is divided by the typical gap and the estimated overall arrival rate. Cutoff-4 applies a separate 0.15 multiplier to the return bonus only when `r ≥ 4`, where `r` is the filter’s position in its current short-gap sequence.

A greedy pass keeps each view that fits, breaking score ties by most recent request and then predicate ID in descending order. Cutoff four was selected from three, four, and five on separate Reviews development traces. [Policy implementation](study/final/retirement.py)

## Verify and run

From the repository root on Linux x86-64, use CPython 3.12.12, `curl`, and a CPU. Setup fetches hash-pinned wheels, SemViews source and tapes, and MiniLM files from public sources. It prepares predicate embeddings and 32-dimensional row PCA for 5,000 rows and 40 predicates per dataset. The setup check reports whether the regenerated feature bytes match the historical hashes. The replay runs offline against recorded model outputs.

```sh
python3.12 -m venv --copies .venv
.venv/bin/python -m pip --isolated install --no-cache-dir --only-binary=:all: --require-hashes --index-url https://pypi.org/simple -r requirements.txt
.venv/bin/python -B -m study.setup
.venv/bin/python -B -m study.setup --verify
.venv/bin/python -B -m pytest -q
.venv/bin/python -B -m study.evaluation smoke runs/smoke
```

The smoke run audits the same 96-request Reviews prefix for each policy. Use fresh paths under `runs/` for the full grid. Allow hours and at least 4 GiB of output space. Reissue `run` to resume validated work. The analysis writes `runs/final/analysis.json`.

```sh
.venv/bin/python -B -m study.final.design runs/final-plan.json
.venv/bin/python -B -m study.evaluation prepare runs/final-plan.json runs/final
.venv/bin/python -B -m study.evaluation run runs/final --workers 8
.venv/bin/python -B -m study.evaluation audit runs/final
.venv/bin/python -B -m study.final.analysis runs/final
```

Start at the [workload generator](study/final/workload.py) and [experiment design](study/final/design.py) for the paired trace grid, the [engine](study/runtime/budgeted/engine.py) and [runner](study/evaluation/runner.py) for replay, or the [analysis](study/final/analysis.py) for aggregation. Each new replay records its code, interpreter, dependencies, and feature hashes. CPU and library differences can affect regenerated feature bytes. [Stable design checksums](study/final/design_provenance.json) · [Frozen evidence provenance](results/provenance.json)

## Data and credits

The inputs use Amazon Reviews’23 and GoEmotions examples with model outputs recorded by the SemViews study. The compact results and optional ZIP contain derived measurements. Replay fetches the source inputs and model separately from the pinned public locations. [Amazon Reviews’23](https://amazon-reviews-2023.github.io/) · [GoEmotions](https://aclanthology.org/2020.acl-main.372/) · [Pinned MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The engine uses the operator and tapes from Oktie Hassanzadeh and Dharmashankar Subramanian’s *Semantic Views: Certified Reuse of LLM Labels Across Semantic Queries*. The adapted NumPy planner retains the upstream attribution and Apache 2.0 license. [Paper](https://arxiv.org/abs/2610.12768) · [Pinned SemViews source](https://github.com/semviews/lotus-semviews/tree/b102ced758428a47191a2a83f1890e44bb715e41) · [License](third-party/semviews/LICENSE)
