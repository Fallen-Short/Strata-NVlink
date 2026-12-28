# Tested upstream releases

Every performance claim in this repo is tied to one upstream commit. Upstream ships **two or three releases a
day**, so this file is the short answer to "does your patch kit still work on today's Strata?" — and equally to
"what has *not* been checked".

Hardware for everything below: **2× Tesla V100-SXM2-16GB (sm_70, SXM2 NVLink)**, Xeon E5-2699 v3, 120 GB RAM,
driver 580.95.05, CUDA 12.8. Model in the measured arms: `NemoChonk-Nano-95B-A7B-Ultra.strata` (`pack_commit 367d1774`),
`NCX_PP_STAGE=64` pinned. Production chat on the same box is unrelated to these numbers (Qwen3.8-Flash-Next
UD-IQ2_XS, stock engine).

## What "tested" means here — the five-step ladder

| step | catches | cost | evidence required |
|---|---|---|---|
| 1 `apply` | **context drift** — a hunk no longer lands | seconds, no GPU | `check_base.sh` prints the failing patch |
| 2 `build` + `nc_unit_test` | toolchain / API drift | ~6 min | `docker_build.sh --smoke` on the GPUs |
| 3 **parity** (`quality_gate.sh`) | **semantic drift that compiles** | ~5 min | `IDENTICAL greedy token streams` |
| 4 bench | perf regressions (±1.8 %) | ~8 min | 4 K / 16 K prefill, decode |
| 5 judgement | is the gain still worth carrying | — | `docs/REPORT.md` §9 |

`apply` alone is a rehearsal. Only a green step 3 lets [`BASE`](BASE) move.

## The verdicts

| upstream | commit | released | 1 apply | 2 build+unit | 3 parity | 4 bench | notes |
|---|---|---|---|---|---|---|---|
| ≤ v0.2.40 | — | ≤ 2026-12-23 | never tried | – | – | – | predates our pin; no reason to go back |
| **v0.2.41** | `b931c3063` | 2026-12-23 | **PASS 14/14** | **PASS** | **PASS** `f3fd7874c1d239839198ae9e3d1867be` | **PASS** | **this is `BASE`.** Images `strata-exp:b0`, `strata-exp:b1` exist; numbers in [docs/REPORT.md §9](docs/REPORT.md) and [docs/CHECKPOINT-BATCH01.md](docs/CHECKPOINT-BATCH01.md) |
| v0.2.42 | `99af04870` | 2026-12-24 | **FAIL at 0006 / #11187** | not built | not run | not run | patches 0001–0005 land |
| v0.2.43 | `69d57404c` | 2026-12-25 | **FAIL at 0006 / #11187** | not built | not run | not run | patches 0001–0005 land |
| v0.2.44 (latest) | `4e98756a5` | 2026-12-25 | original series **FAIL at 0006 / #11187**; re-exported series **7 land / 2 already upstream / 5 conflict** | **PASS** `strata-exp:v44`, `strata-exp:v44a` (both `0.1.96`) | **PARTIAL** greedy identical; **golden differs in all 4 files** | **PASS** — 16384 tok/s: 926.9 stock, 1143.9 with the 7, vs **1530.6** on `BASE` | **tested, not adopted** — see [docs/REPORT.md §9.16](docs/REPORT.md). Keeping `BASE` at v0.2.41: moving would need 5 patches hand-resolved (`#10550 #10579 #10671 #11307 #11308`) and still lands **−25 %** on long-prompt prefill, with golden artifacts changed |
| `origin/main` tip | `464a7bde8` | 2026-12-27 | **FAIL at 0006 / #11187** | not built | not run | not run | 3 commits past the v0.2.44 tag; 138 commits past our pin |

Every non-`BASE` verdict shares one failing hunk:

```
error: patch failed: engine/src/nemochonk/ncx/ncx_main.cu:4007
error: engine/src/nemochonk/ncx/ncx_main.cu: patch does not apply
```

That is `#11187` (ncx: wait on `ev_promo` before non-decode pool staging) — upstream kept editing `run_moe_pool`
in the same place. Since the series is **one commit per PR**, the ladder can say that in 4 seconds; before the
per-PR re-export it could only say "Batch 0 failed".

So, plainly:

- **The kit works on v0.2.41.** That is the release all our numbers describe, and it is the one you should build
  if you reproduce them.
- **The kit as exported does not work on v0.2.42 or later.** One PR needs re-exporting; the other ten are
  demonstrably still fine. Nothing here says the *code* broke — it says the *context* moved.
- **v0.2.44 has now been built, parity-checked and benched on this box** (§9.16) — and it is the only release
  newer than `BASE` that has. v0.2.42 / v0.2.43 have not, and the v0.2.44 result does not transfer: they fail on
  the same `#11187` hunk, but the perf gap we measured comes from the `peer_pool` churn in `prefill/kernels.cu`,
  whose state differs per release. Do not quote this repo as evidence about those two releases.

## To re-prove a release

```bash
cd v100 && ./check_base.sh --ref v0.2.45        # step 1, seconds; names the PR that moved
```

Then re-export just that PR against the new base (`../patches/pr<N>.patch` is the upstream input), rebuild the
series, and continue down the ladder with the commands `check_base.sh` prints. `BASE` moves only after parity.
Log the run in [`v100/series/DRIFT-LOG.md`](v100/series/DRIFT-LOG.md).

## Releases we would like to test and have not

| release | why it matters | what is blocking |
|---|---|---|
| v0.2.42 / v0.2.43 | cheap once v0.2.44 is green — same failing hunk | one `docker_build.sh --smoke` run each (~6 min, GPU must be free of the serving container) |
| any release where a depended-on PR merges | then the PR's patch leaves the series entirely | watch via `upstream/STATUS.md`; all five are still OPEN |

If a pin move is ever forced (an upstream fix we need, or a pack format change), §9.16 sets the order of work:
`#11306` first (lands as-is, worth +23 % at 16K on the fresh base), then `#11307`/`#11308` (another ~33 %, the two
hardest conflicts), and re-derive golden baselines rather than assuming the old ones hold.
