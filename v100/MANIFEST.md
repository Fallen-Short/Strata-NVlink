# v100 — Batch 0 applied

> **Status 2026-12-27: Batch 0 + Batch 1 are accepted but PARKED eval-only** (production chat stays on the stock
> 0.1.84 engine serving Qwen3.8; the accepted arms are the `ncx` NemoChonk engine, and the shipped engine has no
> `NCX_PP_STAGE`). Full revival recipe, accepted numbers, artifact inventory and trap list:
> **`checkpoints/BATCH01_CHECKPOINT.md`**.

Source: `Niko1221/Strata` @ `b931c3063` (v0.2.41). Batch 0 of `../SM70_V100_NVLINK_OPEN_PRS.md` §7 —
11 open PRs, all ≤ ~+40 lines each, no new build flags, no numerics change except #10969.

## Layout

| path | meaning |
| --- | --- |
| `files/` | the 14 modified files, same relative paths as the repo |
| `patches/pr<N>.patch` | original upstream diff per PR (`gh pr diff <N>`) |
| `batch0_cumulative.patch` | all 11 PRs combined against `b931c3063` (14 files, +179/−58) |
| `series/` | the same content as **`git am`-able commits, one per PR** (`batch0-batch1/0001..0014`, `batch2/0001`, `batch3/peersum/0001` = #11172 on top of `b1`; `batch3/peerpp/` is empty — #10548 needs post-`BASE` plumbing, see `PROVENANCE.md`), `PROVENANCE.md` (patch sha256s, the four hand-merge decisions, upstream merge status, re-check commands), `apply_series.sh` and `DRIFT-LOG.md` (per-release apply verdicts; see also `../TESTED-RELEASES.md`) — use these to bisect a regression by reverting one commit |
| `checkpoints/` | `BATCH01_CHECKPOINT.md` (parked eval-only arm: numbers, parity gate, reproduction) + `batch0-worktree-b931c3063.patch` | |
| `install.sh` | copies `files/` into a Strata checkout, refuses on HEAD mismatch or dirty targets |
| `../v100_worktree/` | the git worktree where the patches were applied (`git worktree remove ../v100_worktree` to drop) |

Install: `cd <parent-of-Strata> && ./v100/install.sh Strata` — or `git -C Strata apply -3 v100/batch0_cumulative.patch`.
Rollback: `git -C Strata checkout -- $(cat /tmp/batch0_files.txt)` / `git apply -R`.

## Status of all 11 PRs

| PR | one-line purpose | applied as |
| --- | --- | --- |
| #9916 | keep Pascal/Volta opt-in state local to setup tests (`terminal/tools/test_setup_build_archs.py`, `test_setup_component_start.py`) | clean `git apply` |
| #10842 | prefill: sum per-stage resident slots so `default_share_has_work` is right on layer-split (`share_rules.hpp::clamped_stage_slots`, `generate.cpp`, `share_rules_test.cpp`) | clean `git apply` |
| #10779 | GDN: full XOR warp reduction + stream 4 floats at a time (`prefill/kernels.cu` `gdn_rec_quad2c_kernel`) | clean `git apply` |
| #10969 | wire fused Q/K prep into the sm_75 GDN tensor-core scan (`prefill/kernels.cu`) — stops non-finite output | clean `git apply` |
| #11246 | q4_lite: Q4_K/Q5_K gate-up with Q4_K down on the fused `mma.sync` prompt kernels (`moe_fused_iq.cu`, `prefill_fused_iq_test.cpp`, `prefill_expert_paths_bench.cpp`) | clean `git apply` |
| #11187 | ncx: wait on `ev_promo` before non-decode pool staging (`ncx_main.cu` `run_moe_pool`) | clean `git apply` |
| #10547 | default Pascal DP4A trunk prefill to X8 (`ncx_main.cu` `pp_x16_requested(ncx::ArchClass)`) | clean `git apply` |
| #10840 | restrict Blackwell grouped kernels to the probed device (`g_bw_on` → `g_bw_device`) | **3-way, conflict resolved** |
| #10550 | enable `trunk_dp` and `expert_i8=2` by default in `ncx_arch.hpp` | **3-way (clean with `-3`)** |
| #10671 | pin `h_lat`/`h_ycpu` on CUDA too; `f16tc` only for `arch.sm == 70`; `aq_two_plane` split by `pp_aliasing`; grow `pp_begin` staging to 256 | **4 of 5 hunks hand-applied** |
| #10579 | ncx serve: use `prefill_super()` for long prompts instead of clamping at 4096 (fixes #10480) | **3-way, conflict resolved** |

## Manual merge decisions (review these 4)

1. **#10840 — `engine/src/nemochonk/ncx/ncx_expert_grouped.inc`** (~line 276). Main had meanwhile added an arch
   gate that #10840's base didn't have. Kept **both**:
   `const bool bw_path = !dp4a && g_bw_device >= 0 && gdev == g_bw_device && dev_sm == 120 && sc.aq != nullptr && sc.as != nullptr;`
   (`g_bw_device` defaults `-1` = off; set only by `set_bw_experts` on the device that passed the `k_bw_feat` probe,
   `ncx_kernels.cu:638,655,673`). Also fixed the now-stale comment in the same file (`selected by g_bw_on` → `g_bw_device`).
   Net effect vs main: a second sm_120 card that never passed the probe no longer takes the `sm_120a` grouped path.
2. **#10579 — `engine/src/nemochonk/ncx/ncx_serve.inc`** (~line 768). Main added a `pre_tail` split (checkpoint at
   `[/INST]` when the prompt ends with `[THINK]`/`[/THINK]`), #10579 added the `prefill_super()` super-chunk loop.
   Both kept; the super spans are capped at `pp_main_end` instead of `n`:
   `if (use_super && (pp_main_end - o) > mtp_tail && (pp_main_end - o) > e.pp_T)`, step clamped against
   `pp_main_end`, and the checkpoint condition inside the super branch mirrors main's
   `if (o < n && (o % 4096 == 0 || o == pre_tail))`. Without the cap, #10579 would swallow the `pre_tail` checkpoint.
3. **#10671 — `engine/src/nemochonk/ncx/ncx_main.cu:2005`**. Main had changed the line to
   `pack.is_gguf || (acfg.expert_i8 >= 2 || ...)`. Merged as
   `pack.is_gguf || (pp_aliasing ? (acfg.grouped_i8 >= 2 || acfg.grouped_dp4a >= 2 || bw_active) : (acfg.expert_i8 >= 2 || ...))`
   so GGUF keeps forcing the 8192-byte `aq` stride in both branches.
4. **#10671 remaining hunks** were applied by hand because context lines had moved: `f16tc` now
   `arch.sm == 70` (`ncx_main.cu:1882`), `cudaHostRegister(h_lat/h_ycpu)` unguarded for CUDA+HIP
   (`ncx_main.cu:~2768`), `pp_begin` stage growth block (`ncx_main.cu:~3243` and after the budget re-check).

## Validation run here (aarch64 Orin, CUDA 13.2 — no sm_70 codegen possible)

- `nvcc -c -std=c++20 -arch=sm_87` compiles clean: `ncx_main.cu` (covers `ncx_serve.inc`), `ncx_kernels.cu`
  (covers `ncx_expert_grouped.inc` + `g_bw_device`), `prefill/kernels.cu`, `prefill/moe_fused_iq.cu`
  (needs `-I engine/third_party/ggml`). Only pre-existing warnings.
- `g++ -fsyntax-only -std=c++20 -I engine/include engine/tests/prefill/share_rules_test.cpp` → exit 0 (#10842).
- `python3 -m pytest terminal/tools/test_setup_build_archs.py terminal/tools/test_setup_component_start.py -q` → **12 passed** (#9916).
- `python3 tools/check_no_ggml.py --sources` → `0 problem(s)`.
- Content check: every non-comment added line of all 11 upstream diffs is present in the files, except the
  13 lines that are the intentional merges above.

**Not validated:** sm_70/sm_75 codegen (CUDA 13.2 dropped sub-sm_75 targets), all runtime benches, `ncx golden`
byte-compare, greedy/speculative lossless parity, and `generate.cpp` (my ad-hoc `g++` line hit
`strata::core::r9700_q4_draft_part` — an arch/config-gated symbol unrelated to these hunks; validate with a real
cmake build). Do the real check on the V100 box with CUDA 12.8/12.9:
`cmake -B build -DCMAKE_CUDA_ARCHITECTURES=70` plus one multi-arch build `61;70;75;80;86;89;90;120a`.

## Behaviour to watch when you first run it

- `ncx serve` with a >4096-token prompt now prints the same `PP <o> <n> …` progress but through `prefill_super()`
  (expect fewer PCIe expert loads; #10579/#10480).
- `strata serve` may now *not* arm the CPU prefill share where it used to, and the log line prints a larger slot
  count (per-stage sum) — #10842.
- `h_lat`/`h_ycpu` are pinned on CUDA builds too: if a CUDA run dies inside `cudaHostRegister` (ulimit memlock /
  no CAP_IPC_LOCK), that is #10671, not the model.
- sm_70 builds: `f16tc` no longer turns on for sm_75 cards (#10671) — Turing boxes lose the fp16 trunk; that is the
  intended behaviour of the PR.
- `NCX_PP_STAGE` unset now lets `pp_begin` grow staging slots up to 256 (64 MiB headroom kept) — #10671.

Open: no Batch 0 PR was skipped; Batch 1 (`#11306`/`#11307`/`#11308`) is next in §7 order.

## Measuring this on the V100 box

`v100/baseline/` is the baseline harness (build a `base` binary with `--patches none`, a `b0` binary with
`--patches batch0`, then `bench.sh --arms ...`): `build.sh`, `make_prompts.py`, `bench.sh`, `summary.py`,
`arms.example.tsv`, `README.md`. Batch 1's three patches are pre-fetched into `v100/patches/pr1130[678].patch`
so `--patches batch1` works offline. Batch 0 + Batch 1 were confirmed to stack cleanly on `b931c3063`
(17 files, +992/−87).
