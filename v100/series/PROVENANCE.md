# Patch series provenance

`git am`-able series cut from **`Niko1221/Strata` @ `b931c30634583e5db46bb8ef95433b13d588c249`** (v0.2.41,
`origin/main` as of this snapshot). One commit per PR so a regression can be bisected/reverted instead of
re-derived from a cumulative diff.

## Series

| dir | commit | subject | sha256 |
|---|---|---|---|
| `batch0-batch1/0001-…` | `485ffa530` | Batch 0 cumulative (14 files, +179/−58; **#10671** is inside, so **`NCX_PP_STAGE=64` is required**) | `5139fb65e5998d97586d755ade40b0db91559a81353ce4e051bf12a4a3c85128` |
| `batch0-batch1/0002-…` | `0e02cbea0` | Batch 1 PR #11306 — sm_70 FP16 WMMA grouped expert kernels | `5cf169c1e93cb341478e7185544f9ab191bffceb65c051880a03c7bec83fbd3a` |
| `batch0-batch1/0003-…` | `800d60ca6` | Batch 1 PR #11307 — sm_70 GDP prompt-scan kernels | `6223517c29e11818ad35128833d9d2c874bb217d10e721a77c4027d27e84d097` |
| `batch0-batch1/0004-…` | `826abcbdb` | Batch 1 PR #11308 — sm_70 FP16 WMMA attention/indexer/top-k prefill | `ff7d9894772297d2c7edca9a12353bcb55e7deff8287f53685945462e9ae3731` |
| `batch2/0001-…` | `0f5239c69` | Batch 2 PR #11085 — `STRATA_HC_FAST` hyper-connection read (opt-in, no serve gain measured) | `19b436ab2f490406b99f221212af718716a37f94baad2c405152307c482c1a6b` |

Branches kept in the local clone for reference: `batch-series-b931c3063` (the 4 commits above),
`batch2-hc-b931c3063` (base + Batch 2 only). Neither is checked out.

**Round-trip verification (re-exported 2026-12-27 after correcting the #10842 → #10671 misattribution in the
commit messages; new shas below):** `git am batch0-batch1/*.patch` into a fresh detached worktree at
`b931c3063` reproduced the series branch tree exactly (`git diff --quiet batch-series-b931c3063 HEAD` → clean).
`batch2/0001` also applies cleanly on top of Batch 0+1 (not how the `hc` build was made — see below).

## Which build label = which prefix

| build label | patch set | note |
|---|---|---|
| `base` | none | control / version-skew reference |
| `b0` | `batch0-batch1/0001` | must serve with `NCX_PP_STAGE=64` |
| **`b1`** | `batch0-batch1/0001..0004` | **the accepted arm** (report §9.6/§9.7) |
| `hc` | `batch2/0001` on **plain base** | *not a prefix of the other series*; build it from a base checkout |

Build with the image builder (box: `~/v100`):
`~/v100/baseline/docker/docker_build.sh --label b1 --patches all` (it applies
`v100/batch0_cumulative.patch` then `patches/pr11306/07/08.patch` itself, so this series is an *alternative*,
per-commit entry point — keep the two in sync if you ever re-roll a patch).
Helper: `./apply_series.sh [--dir batch0-batch1|batch2] [--repo …] [--branch arm-name] [--dry-run]`
(refuses a dirty checkout or a base-commit mismatch — a half-applied series looks like an applied one in a bench).

## What those builds measured (box ssh alias `aibox`, `~/strata-baseline`)

`strata-exp:b1` = `4673089456d1`, `strata-exp:b0` = `8636d3a86dd4`, `strata-exp:base` = `739ea53d447e`,
builder `strata-exp-builder:cu128` = `66f503516ee6`; `strata-exp:b1` `/opt/strata-exp/BUILD.json` =
`ref=b931c3063… commit=b931c3063… patches=batch0+batch1 arch=70`.
Results: `~/strata-baseline/results/docker-{base,b0,b0-stage64,b0-stage64-full,b1-stage64}`.
Numbers + parity gate (IDENTICAL greedy streams, md5 `f3fd7874c1d239839198ae9e3d1867be`) in
`v100/checkpoints/BATCH01_CHECKPOINT.md`; full write-up `SM70_V100_NVLINK_OPEN_PRS.md` §9.3–§9.7, §9.12.

## Upstream status snapshot — re-check this before re-rolling any patch

`gh pr view <n> --repo Niko1221/Strata --json number,state,mergedAt` as of **2026-12-27**:

```
10671 OPEN   ncx: pin h_lat/h_ycpu on CUDA, restrict f16tc to sm_70, improve pool staging  <- the NCX_PP_STAGE pin
10842 OPEN   prefill: sum per-stage resident slots across layer splits (Qwen/shared engine; unrelated to the pin)
11306 OPEN   ncx: sm_70 FP16 WMMA grouped expert kernels (bit-identical)
11307 OPEN   ncx: sm_70 GDP prompt-scan kernels (bit-exact)
11308 OPEN   ncx: sm_70 FP16 WMMA attention, indexer and top-k prefill
11085 (Batch 2) and 11172 also OPEN (11172 is ncx-only, `NCX_PEER_SUM=1`)
```

Nothing merged yet, so no patch can be dropped and no upstream release replaces the pin. **10671 is the one that
makes the pin necessary** — its `Engine::pp_begin` hunk in `ncx_main.cu:2712` auto-grows staging slots up to 256
unless `NCX_PP_STAGE` is set, which collapses the 16K super-batch from `S=4` to `S=1` on 16 GB cards
(report §9.3–§9.5, corrected note). To re-check cheaply:

```
for n in 10671 10842 11306 11307 11308 11085; do gh pr view $n --repo Niko1221/Strata \
  --json number,state,mergedAt --jq '"\(.number) \(.state) \(.mergedAt // "-")"'; done
git -C Strata fetch --quiet origin && git -C Strata log --oneline b931c3063..origin/main -- engine/src/prefill engine/src/nemochonk
```

If a PR merges, the correct move is: drop that patch, re-export the series, rebuild, and re-run
`baseline/quality_gate.sh` against the old image — not to edit the old patches.

For testing a *new base* instead of the merged-PR case, use `../check_base.sh --ref <ref>` and record the run in
[`DRIFT-LOG.md`](DRIFT-LOG.md).
