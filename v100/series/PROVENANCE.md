# Patch series provenance

`git am`-able series cut from **`Niko1221/Strata` @ `b931c30634583e5db46bb8ef95433b13d588c249`** (v0.2.41,
`origin/main` as of this snapshot). One commit per PR so a regression can be bisected/reverted instead of
re-derived from a cumulative diff.

## Series

Series `batch0-batch1/` was re-exported **one commit per PR** on 2026-12-27 (it used to be one cumulative Batch 0
commit + three Batch 1 commits, which made a drift failure say "Batch 0 broke" instead of naming a PR — see
[`DRIFT-LOG.md`](DRIFT-LOG.md)). sha256 truncated to 12 for the table; full values:
`sha256sum batch0-batch1/*.patch`.

| patch | PR | commit | one-line | sha256 (12) | apply state on `b931c3063` |
|---|---|---|---|---|---|
| `0001` | #9916 | `ff450c6c0` | keep Pascal/Volta opt-in state local to setup tests | `9931e92829d0` | clean |
| `0002` | #10842 | `bd015dffd` | sum per-stage resident slots for `default_share_has_work` (shared engine, **not** the pin) | `e4f0dbef05fe` | clean |
| `0003` | #10779 | `01472da13` | GDN full XOR warp reduction, stream 4 floats at a time | `25443ce67eb2` | clean |
| `0004` | #10969 | `eac6f8247` | wire fused Q/K prep into the sm_75 GDN TC scan (stops non-finite output) | `f30c41bfc5b4` | clean |
| `0005` | #11246 | `cbeee3e2b` | q4_lite Q4_K/Q5_K gate-up, Q4_K down on fused `mma.sync` prompt kernels | `1ec99dc664b8` | clean |
| `0006` | #11187 | `53373978e` | ncx: wait on `ev_promo` before non-decode pool staging | `b03dc6ee1c70` | clean here; **first hunk upstream rejects** (`ncx_main.cu:4007`) from v0.2.42 up |
| `0007` | #10547 | `7a67c1fd4` | default Pascal DP4A trunk prefill to X8 | `95783d544b06` | clean |
| `0008` | #10840 | `fa2002de9` | restrict Blackwell grouped kernels to the probed device | `aed1e71f89b9` | **hand-merged** (decision below) |
| `0009` | #10550 | `94f6a588c` | enable `trunk_dp` and `expert_i8=2` by default (`ncx_arch.hpp`) | `4d2ca1861fce` | clean with `-3` |
| `0010` | #10579 | `7fcd95acc` | `prefill_super()` for long prompts (fixes upstream #10480) | `933dce816ef3` | **hand-merged** (decision below) |
| `0011` | #10671 | `ec6a4e6bd` | pin `h_lat`/`h_ycpu` on CUDA, `f16tc` only `sm == 70`, grow `pp_begin` staging | `3a73cd5ec766` | **hand-merged** — this commit makes `NCX_PP_STAGE=64` mandatory |
| `0012` | #11306 | `55bacfdcc` | sm_70 FP16 WMMA grouped expert kernels | `95aff3765805` | clean |
| `0013` | #11307 | `10c9945f9` | sm_70 GDP prompt-scan kernels | `c00f2d0edf56` | clean |
| `0014` | #11308 | `526cc5e06` | sm_70 FP16 WMMA attention / indexer / top-k prefill | `ff3c48f373f5` | clean |
| `batch3/peersum/0001` | #11172 | `d94e9da1e` | `NCX_PEER_SUM=1` — peer folds its expert rows into one row per token (≈10× less return traffic); **not bit-identical by design** | `79a094da4bba` | clean on top of `0001..0014`; exactly one `peer->dispatch(` call site to update. **Measured 2026-12-27 on 2×V100 peer-pool + stage 64: prefill −0.56/−0.17/−0.23 % at 8K/16K/24K, decode −0.33 %, greedy identical ×3 rounds, golden activation dumps differ at identical sizes (last bits only) → not adopted, report §9.14** |
| `batch2/0001` | #11085 | `0f5239c69` | `STRATA_HC_FAST` hyper-connection read (opt-in, no serve gain) | `19b436ab2f490406b99f221212af718716a37f94baad2c405152307c482c1a6b` | clean; **not a prefix** of the above |

Branches kept in the local clone for reference: `batch0-perpr-b931c3063` (the 14 commits above),
`batch-series-b931c3063` (the old 4-commit export), `batch2-hc-b931c3063` (base + Batch 2 only),
`batch3-peersum-b931c3063` (= the 14 + #11172; **Batch 3 arms sit on top of `b1`, not on plain base**). None checked out.

### `batch3/peerpp/` is empty on purpose — #10548 needs code that post-dates `BASE`

`NCX_PEER_PP=1` (#10548) super-batches prefill on peer-pool rigs, which is exactly our `--peer-pool` weakness
(§9.1: −16…−38 % prefill). It does not apply at our pin — 8 conflict hunks in `ncx_main.cu` + `ncx_serve.inc`
(`git apply -3`; note `git apply --check -3` reported clean, so never trust the check alone). The reason is a
hard dependency, not context drift: it calls `ncx::next_serve_prefill_chunk(...)` and reads `NCX_SERVE_SUPER`, and
neither exists at `b931c3063` (`git grep -c` = 0 hits at the pin, 5 and 2 at `origin/main`, present in v0.2.44),
arrived with `0cf920432 ncx: NVIDIA CUDA Stage 1 & 2 optimizations (P03, P06-P10, P13, P15, P17, P20, P22)`.
Re-exporting it here would mean writing upstream's serve-super plumbing ourselves, so it waits for `BASE` to move
(see `TESTED-RELEASES.md`). Full triage of all five Batch 3 candidates: §9.13.

**Equivalence proof, not a claim:** the per-PR series was rebuilt from `../patches/pr<N>.patch` (`git apply -3` +
`git commit`, four conflicts resolved by hand), then `git diff --quiet 485ffa530 HEAD` (the old cumulative Batch 0
commit) → **identical tree**, and `git diff --quiet batch-series-b931c3063 HEAD` (Batch 0 + Batch 1) → **identical
tree**. `git am batch0-batch1/*.patch` into a fresh detached worktree at `b931c3063` replays all 14 cleanly, and
`batch2/0001` still applies on top (not how the `hc` build was made — see below).

## The four hand-merged PRs — review these, they are our judgement calls

1. **#10840** (`ncx_expert_grouped.inc` ~276). Main had added its own arch gate; #10840 gates on the device that
   passed the `k_bw_feat` probe. Both kept:
   `const bool bw_path = !dp4a && g_bw_device >= 0 && gdev == g_bw_device && dev_sm == 120 && sc.aq && sc.as;`
   (`g_bw_device` defaults `-1` = off, set only by `set_bw_experts`; `ncx_kernels.cu:638,655,673`). Also refreshed
   the stale `selected by g_bw_on` comment on the `ncx_expert_bw.inc` include.
2. **#10579** (`ncx_serve.inc` ~768). Main added a `pre_tail` split (checkpoint at `[/INST]` for prompts ending in
   `[THINK]`/`[/THINK]`); #10579 added the `prefill_super()` loop. Both kept, super spans capped at `pp_main_end`
   instead of `n`: `if (use_super && (pp_main_end - o) > mtp_tail && (pp_main_end - o) > e.pp_T)`, step clamped
   against `pp_main_end`, checkpoint condition inside the super branch mirrors main's
   `if (o < n && (o % 4096 == 0 || o == pre_tail))`. Uncapped, #10579 swallows the `pre_tail` checkpoint.
3. **#10671** (`ncx_main.cu:2005`). Main meanwhile wrote `pack.is_gguf || (acfg.expert_i8 >= 2 || ...)`. Merged as
   `pack.is_gguf || (pp_aliasing ? (acfg.grouped_i8 >= 2 || acfg.grouped_dp4a >= 2 || bw_active) : (acfg.expert_i8 >= 2 || ...))`
   so GGUF still forces the 8192-byte `aq` stride in both branches.
4. **#10671 remaining hunks** (context had moved): `f16tc` → `arch.sm == 70` (`ncx_main.cu:1882`),
   `cudaHostRegister(h_lat/h_ycpu)` unguarded for CUDA+HIP (`ncx_main.cu:~2768`), `pp_begin` stage-growth block
   (`ncx_main.cu:~3243` and after the budget re-check).

## Which build label = which prefix

| build label | patch set | note |
|---|---|---|
| `base` | none | control / version-skew reference |
| `b0` | `batch0-batch1/0001..0011` | must serve with `NCX_PP_STAGE=64` |
| **`b1`** | `batch0-batch1/0001..0014` | **the accepted arm** (report §9.6/§9.7) |
| `hc` | `batch2/0001` on **plain base** | *not a prefix of the other series*; build it from a base checkout |
| `b3sum` | `batch0-batch1/0001..0014` + `batch3/peersum/0001` | build with `docker_build.sh --label b3sum --patches all --extra-patch …/peersum/0001-*.patch`; serve/bench with `--peer-pool NCX_PEER_SUM=1 NCX_PP_STAGE=64` |

Build with the image builder (box: `~/v100`):
`~/v100/baseline/docker/docker_build.sh --label b1 --patches all` (it applies
`v100/batch0_cumulative.patch` then `patches/pr11306/07/08.patch` itself, so this series is an *alternative*,
per-commit entry point — keep the two in sync if you ever re-roll a patch).
Helper: `./apply_series.sh [--dir batch0-batch1|batch2] [--repo …] [--branch arm-name] [--dry-run]`
(refuses a dirty checkout or a base-commit mismatch — a half-applied series looks like an applied one in a bench).

## What those builds measured (box ssh alias `aibox`, `~/strata-baseline`)

`strata-exp:b1` = `4673089456d1`, `strata-exp:b0` = `8636d3a86dd4`, `strata-exp:base` = `739ea53d447e`,
`strata-exp:b3sum` (= b1 + #11172) = `d9b9296a0224`, builder `strata-exp-builder:cu128` = `66f503516ee6`;
`strata-exp:b1` `/opt/strata-exp/BUILD.json` =
`ref=b931c3063… commit=b931c3063… patches=batch0+batch1 arch=70`, and `strata-exp:b3sum`'s =
`patches=batch0+batch1+0001-Batch-3-PR-11172-upstream-Niko1221-Strata-OPEN-at-ex arch=70` (same ref).
Results: `~/strata-baseline/results/docker-{base,b0,b0-stage64,b0-stage64-full,b1-stage64}` and
`~/strata-baseline/results/b3sum` (the #11172 A/B, report §9.14).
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
