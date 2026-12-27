# Drift log — `check_base.sh` runs

One line per rehearsal. A `FAIL` here is **not** a problem to fix immediately; it is the price of staying on the
pinned `BASE` and it tells you which re-export a future upgrade will need.

| date | base tested | series | verdict | detail |
|---|---|---|---|---|
| 2026-12-27 | `b931c3063` (pinned `BASE`) | `batch0-batch1` (4 commits) | **PASS** | all 4 land; round-trip tree identical to the series branch |
| 2026-12-27 | `464a7bde8` (`origin/main` tip) | `batch0-batch1` | **FAIL at patch 1/4** | `error: patch failed` on `engine/src/nemochonk/ncx/ncx_arch.hpp:380`, `ncx_main.cu:223`, `ncx_serve.inc:777` — 138 commits / 462 files of upstream churn since the pin |

## Drift surface, measured the same day

Of the 14 files our stack touches, upstream changed **5** in `b931c3063..origin/main`:

```
engine/src/nemochonk/ncx/ncx_arch.hpp      engine/src/nemochonk/ncx/ncx_kernels.cu
engine/src/nemochonk/ncx/ncx_main.cu       engine/src/nemochonk/ncx/ncx_serve.inc
engine/src/program/generate.cpp
```

(9 files untouched by upstream = genuinely safe; the three above that collide inside our hunks —
`ncx_main.cu` edited 9×, `ncx_serve.inc` 5×, `generate.cpp` 7× — are where any upgrade will hurt.)

**Known weakness this exposes:** `batch0-batch1/0001` bundles 11 PRs into one commit, so drift in any one of them
fails the whole series and the log above cannot say which PR moved. Fix: re-export Batch 0 as one commit per PR
(the inputs are already in `../patches/pr<N>.patch`). Then a `FAIL` names the PR, and the other ten stay valid.
