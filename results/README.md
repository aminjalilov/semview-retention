# Final V2 retirement evaluation

These results come from the completed V2 retirement evaluation, using the workload design and seeds fixed before replay. The export covers 108 cold-start traces, 36 experimental cells, 2,088 policy runs, and 1,670,400 queries across Reviews and GoEmotions. Each run has 800 queries. The primary comparison is Cutoff-4 versus Pin-first-K on regular Reviews workloads at a 40,000-byte payload cap. The regular estimate weights spaced-four, report-five, and monitor-four at 0.25, 0.25, and 0.50. The adverse control uses variable noisy workloads at the same cap.

| Panel | Dataset | Cutoff-4 savings vs Pin-first-K | Paired 95% interval | Cutoff-4 quality misses |
| --- | --- | ---: | ---: | ---: |
| Regular | Reviews | +21.61% | +20.18% to +23.14% | 96 / 28,800 |
| Regular | GoEmotions | +15.12% | +13.47% to +16.78% | 34 / 28,800 |
| Adverse | Reviews | −0.71% | −5.08% to +3.67% | 45 / 9,600 |
| Adverse | GoEmotions | −2.06% | −8.39% to +3.95% | 17 / 9,600 |

Savings are the difference in weighted mean charged rows divided by the baseline mean. A charge is one newly acquired exact row, calculated as merged exact rows minus prior exact rows. A quality miss is a query with precision or recall below 0.90. Wins, ties, and losses count paired traces.

## Files and verification

| File | Contents |
| --- | --- |
| `policy-metrics.tsv`, `lead-contrasts.tsv` | The frozen aggregate tables, copied byte for byte. They cover regular and adverse workloads, individual regular families, the Reviews budget curve, six-round transfer, and the no-retention and keep-all anchors where applicable. Aggregate row counts are per 800-query run unless a window or per-query unit is named. |
| `traces.csv` | One row per trace. The trace name joins to `runs.csv`. The original trace digest, matched pair number, simulation seeds, and realized scan count identify the frozen condition. Seeds are decimal integers and should be read without floating-point conversion. |
| `runs.csv` | One row per run. Columns report charges, prior and merged exact rows, quality means, minima and misses, helper and token counts, retention accounting, peak bytes, and first/last 200-query measurements. Timing is in microseconds. An empty `switch_query` indicates that no switch was recorded. |
| `bootstrap-counts.csv` | Twenty thousand draws from the frozen paired bootstrap. Each cell is a 12-character string of hexadecimal multiplicities for pairs 1–12. Read cells as text to preserve leading zeros. Single-family panels use the first draw stream, as in the original analysis. |
| `provenance.json`, `SHA256SUMS` | Frozen configuration, source evidence digests, release ZIP checksum, and checksums of the repository exports. |

From the repository root, run `python3 results/verify.py` with Python 3.10 or later. The verifier checks file integrity, trace seeds, run IDs, coverage, accounting, 166 policy summaries, and 130 paired contrasts including all reported confidence intervals. It uses the exported bootstrap draws and runs offline without dependencies.

In `provenance.json` and `runs.csv`, original body digests hash canonical JSON (sorted keys, compact separators, UTF-8, without a trailing newline). Original file digests hash the complete original file, including its seal where present. The two aggregate TSV digests match the frozen receipt. `SHA256SUMS` checks the repository exports themselves. At packaging, each source run and its manifest and session bindings were checked. All queries were audited against the frozen run and paired summaries, and the original aggregate tables were regenerated for comparison.

## Optional query measurements

The optional `v2-retirement-query-measurements.zip` (52,501,475 bytes) is designed as a separate GitHub Release asset. If it is attached to a release, download it from the release's Assets section. The ZIP has nine CSVs, one per dataset and workload. Join on `run_id` and use the zero-based `index` within each run. The allowlisted columns include row charges, aggregate TP/FP/FN counts, helper scores, token counts, retention counts and bytes, and timings. The CSVs are sanitized projections of the original query results. They support recalculating the exported cost and quality measurements. To run a new full replay, follow the setup and replay instructions for the pinned upstream inputs. The original raw run records are required only for detailed audits of the original execution, such as per-predicate accounting. [Top-level README](../README.md#verify-and-run)

### ZIP SHA-256

```text
a53251e2868aa617a99158d0e4bff9741fba22fc85c4c83a89013fb59d081759
```

With the ZIP in the repository root, run `python3 results/verify.py --archive v2-retirement-query-measurements.zip`. This checks the ZIP checksum and reconciles all 1,670,400 query measurements with their run summaries. For a checksum-only check, place the ZIP and its `.sha256` sidecar in the same directory and run `sha256sum -c v2-retirement-query-measurements.zip.sha256` there.
