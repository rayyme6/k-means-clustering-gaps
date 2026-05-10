# Comprehensive Benchmark Analysis

This file aggregates raw benchmark tables and detailed analysis used to build the executive summary.

---

## Raw Measurements (Selected)

```
Sequential baseline: 0.462673 s

Task1 (Thread-local):
  1T: 0.456s  (1.014x)
  8T: 0.191s  (2.423x)

Task2 (SoA + sqrt elimination):
  1T: 0.413s  (1.119x)
  8T: 0.267s  (1.732x)

Task3 (Store-to-load optimizations):
  1T: 0.134s  (3.452x)
  8T: 0.196s  (2.366x)

MPI (hybrid):
  1 rank: 1.242s (0.372x)
  2 ranks: 0.597s (0.774x)

Baseline OpenMP with atomics:
  8T: 1.104s (0.418x)
```

---

## Detailed Analysis

- The baseline OpenMP version shows severe contention due to per-point atomic updates on centroids.
- Task 1 solves contention via thread-local accumulation and shows consistent scaling up to 8 threads.
- Task 2 improves memory locality and removes expensive sqrt calls, but achieves lower parallel efficiency than Task 1 at 8T.
- Task 3 produces outstanding single-thread performance due to careful ordering and reduced store-to-load hazards.
- MPI is only beneficial when run across multiple nodes; on a single machine MPI overhead can dominate unless multiple ranks are used effectively.

---

## Verification

All experiments run with deterministic seed and verified with `tools/verify_kmeans_results.py`.

Verification output example:

```
PASS: centroids match within tolerance
```

---

## Graphs & Figures

Refer to `docs/EXECUTIVE_SUMMARY.md` for ASCII charts and summary visualizations.
