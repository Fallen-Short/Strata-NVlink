# Drift log — `check_base.sh` runs

One line per rehearsal. A `FAIL` here is **not** a problem to fix immediately; it is the price of staying on the
pinned `BASE` and it tells you which re-export a future upgrade will need.

| date | base tested | series | verdict | detail |
|---|---|---|---|---|
| 2026-12-27 | `b931c3063` = **v0.2.41**, pinned `BASE` | old 4-commit export | **PASS** | all 4 land; round-trip tree identical to the series branch |
| 2026-12-27 | `464a7bde8` (`origin/main` tip) | old 4-commit export | **FAIL at patch 1/4** | `patch does not apply` on `ncx_arch.hpp:380`, `ncx_main.cu:223`, `ncx_serve.inc:777` — could not say *which* PR moved |
| 2026-12-27 | `v0.2.42` `99af04870` | **per-PR (14)** | **FAIL at 0006 = #11187** | 0001–0005 land; `error: patch failed: engine/src/nemochonk/ncx/ncx_main.cu:4007` |
| 2026-12-27 | `v0.2.43` `69d57404c` | per-PR | **FAIL at 0006 = #11187** | same single hunk |
| 2026-12-27 | `v0.2.44` `4e98756a5` (latest release) | per-PR | **FAIL at 0006 = #11187** | same single hunk |
| 2026-12-27 | `464a7bde8` (tip, 3 past v0.2.44) | per-PR | **FAIL at 0006 = #11187** | same single hunk; 138 commits past our pin |
| 2026-12-27 | `b931c3063` = pinned `BASE` | per-PR (14) | **PASS** | all 14 land; tree identical to the old accepted series (`git diff --quiet batch-series-b931c3063 HEAD`) |

## Drift surface, measured the same day

Of the 14 files our stack touches, upstream changed **5** in `b931c3063..origin/main`:

```
engine/src/nemochonk/ncx/ncx_arch.hpp      engine/src/nemochonk/ncx/ncx_kernels.cu
engine/src/nemochonk/ncx/ncx_main.cu       engine/src/nemochonk/ncx/ncx_serve.inc
engine/src/program/generate.cpp
```

(9 files untouched by upstream = genuinely safe; the three above that collide inside our hunks —
`ncx_main.cu` edited 9×, `ncx_serve.inc` 5×, `generate.cpp` 7× — are where any upgrade will hurt.)

**Resolved (same day):** `0001` used to bundle 11 PRs, so the failure above named the batch, not the PR. Batch 0 is
now re-exported one commit per PR (`batch0-batch1/0001..0011`, tree-identical to the old cumulative commit) and the
answer is precise: **ten PRs are still fine on every release through v0.2.44; only #11187's `ev_promo` hunk in
`run_moe_pool` has to be re-exported.** Full release-by-release verdicts in [`../../TESTED-RELEASES.md`](../../TESTED-RELEASES.md).
