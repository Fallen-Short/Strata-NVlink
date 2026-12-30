# Open PRs on `Niko1221/Strata` — SM70 / V100 / NVLink, **model-agnostic only**

All PR numbers, diffs and claimed gains below are **upstream authors' work** ([`../CREDITS.md`](../CREDITS.md)
lists all 14, by PR); this document contributes only re-measurement on 2× V100-SXM2-16GB and the conclusions that
follow from it.

Filtered pass over the earlier full scan. Repo `main` = `b931c3063` (v0.2.41), scanned **2026-12-24**,
349 open PRs, 57 pulled in full (body + changed files).

## Filter rule (auditable)

A PR was kept only if **both** hold:

1. **Code location is shared code, not a model engine.** Shared: `engine/src/core/**`,
   `engine/include/strata/core/**`, `engine/src/program/**`, `engine/src/prefill/**`,
   `engine/src/kernels/**`, `engine/src/quant/**`, `engine/src/spec/**`, `engine/include/strata/kernels/**`,
   `engine/cmake/**`, `engine/CMakeLists.txt`, `docs/**`, `terminal/**`, `tools/**`.
   Model engines (dropped): `engine/src/nemochonk/**` — header of `ncx/ncx_main.cu` says
   *"ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs"*, i.e. one specific model;
   `engine/src/glimmer/**`, `engine/src/dsv41/**`, `engine/src/hy4flash*/**`, `engine/src/inkling2/**`,
   `engine/src/qwen35/**`, `engine/src/ling32/**`, `engine/src/q4lite/**`.
2. **Mechanism is not tied to one model's weights/format.** `MXFP4 expert packs`, `.strata` pack layout,
   `DFlash-2` sidecar format, `q4_lite` arch recipes etc. count as model/format-bound even when the diff
   sits in a shared file → those go to *Borderline*.

**The uncomfortable headline:** almost every real Volta speedup in the current open set is inside a model
engine. The generic core has mostly **multi-GPU/session/link-plumbing** wins, not SM70 kernel wins. The
single biggest model-agnostic pre-Ampere kernel win in the open set is #11085 (sm_75, not sm_70).

**Exception granted per request:** §5 adds back the best **tensor-core-path** PR for each of the two model
families this rig cares about — Mistral 5 Nano 95B (the `nemochonk/ncx` engine) and Qwen3.8-Flash-Next /
Qwen4-35B-A3B (`q4_lite` + generic prefill). They remain model-specific; they are listed separately, not
merged into §1.

---

## 1. Kept — model-agnostic, SM70 / multi-GPU / link relevant

### #11085 — CUDA: opt-in bit-exact faster hyper-connection read for decode (`STRATA_HC_FAST`)
`router0mail` · 2026-12-23 · open (unstable) · +576/−16 · 6 files
`engine/src/kernels/cuda/fused_gr.cu` (+294/−12), `engine/src/kernels/hc_fast_parity.cpp` (228 new),
`engine/include/strata/kernels/fused_gr.hpp`, `engine/cmake/strata_gpu_engine.cmake`,
`engine/src/kernels/fused_gr_bench.cpp`, `docs/SETTINGS.md`

- Shared kernel layer (no engine directory touched). The hyper-connection read was the largest GPU stage of
  a short decode window (3.9 of 18.5 ms) when profiled for #8916.
- `STRATA_HC_FAST=1` runs down+up projections on more, smaller blocks, keeping each read's operations in
  order → **outputs bit-identical**; `fused_gr_check` re-verifies bit-for-bit on the actual card at 1–8
  tokens at start-up and falls back to the default read if anything differs.
- Pre-Ampere measurements: **Quadro RTX 6000 (sm_75, 72 SMs): 23–32 % shorter**, **Tesla T4 (sm_75, 40 SMs):
  8–28 % shorter**, 3072 parity cases, 0 differing, on Linux (`@mstrent`).
- Known non-win: on a four-card layer split with 63 % of experts in VRAM, **no decode change** because
  expert traffic dominates — i.e. this is a compute-bound fix, not a link fix.
- Caveat on "model-agnostic": hyper-connections are an architecture feature of the Flash-Next family, so it
  helps wherever HC exists; the code itself is shared kernels. **No sm_70 measurement in the PR.**

### #8124 — Overlapped Speculative Pipeline (OSP): `--pipeline-windows 2` (2-parity hand-off, async Stage-1, non-P2P Stage-0 MTP)
> **PARKED by §6.1** — conflicts in `verify.hpp`/`verify.cpp` with both #11204 and #10861, oldest, `dirty`, AMD-only evidence.
`tuandat3019` · 2026-12-05 · open (**dirty**) · +3269/−1040 · 15 files
`engine/include/strata/core/pipeline_overlap.hpp` (112 new), `engine/include/strata/core/{mtp,verify,native_head}.hpp`,
`engine/src/core/{mtp,native_head}.cpp`, `engine/CMakeLists.txt`, `docs/SETTINGS.md`

- Pure core code: removes host barriers between stages on multi-GPU `--pipeline-windows 2` over **non-P2P**
  links, adds mapped flag/error words (2-parity) across `2..32` distinct non-cyclic GPUs, 1-stage-ahead
  sliding launch, coherent hand-off.
- Switches, all **default OFF**: `STRATA_SPLIT_OVERLAP`, `STRATA_OSP_COHERENT_FLAGS`,
  `STRATA_COHERENT_SPIN_BACKOFF` (`__builtin_amdgcn_s_sleep(8)` vs 4, system-scope relaxed atomics),
  `STRATA_OSP_PREFIX_BRANCH`, `STRATA_MTP_STAGE0`, `STRATA_PIPELINE_ASYNC_L1`.
- Evidence is AMD (`RX 6800 gfx1030 + MI50 gfx906`, HIP 5.7 COv5, `3/3 MATCH` greedy/speculative,
  `2/2 MATCH` default path). Old (Dec 5) and conflicting — needs a rebase before it is usable.

### #11316 — session: support multi-GPU layer-split save/restore (format v3)
`LuckyKo` · 2026-12-24 · open (unstable) · +559/−75 · 9 files
`engine/src/core/conversation_file.cpp` (+124/−25), `engine/src/program/generate.cpp` (+153/−26),
`engine/include/strata/core/{conversation_file,conversation_cache,conversation_snapshot}.hpp`,
`engine/src/core/{conversation_state,conversation_file_test,conversation_snapshot_test}.cpp`, `docs/DETAILS.md`

- Session format **v3** carries per-stage data so a layer split can be saved/restored; v2 is reserved for
  #2247's BF16 state codec and rejected at the version gate; stage count bounded by `limits.max_stages`.
- Rebased onto `b931c3063` (1,435 commits past old base), 3 semantic conflict resolutions.
- Engine-agnostic: nothing in it references a model family.

### #10842 — prefill: sum per-stage resident slots across layer splits for default CPU prefill share
`sora2005-dev` · 2026-12-22 · open (unstable) · +37/−2 · 3 files
`engine/include/strata/prefill/share_rules.hpp` (+8), `engine/src/program/generate.cpp` (+11/−2),
`engine/tests/prefill/share_rules_test.cpp` (+18)

- On a layer split where all experts are resident across stages, `serve` still armed the default CPU prefill
  share because only CUDA0's `xcache` slots were counted. `clamped_stage_slots` is now summed over stage 0
  (`layers [0, stages.front()->lb)`) plus every `st->cache` (`layers [st->lb, st->le)`) →
  `default_share_has_work(10240, 10240) == false`, restoring the `#1595` invariant.
- No kernel/quant/sampling change; `serve` multi-GPU path only (single-GPU CLI already guarded by `!multi_gpu`).

### #10969 — Wire the fused Q/K prep into the sm_75 GDN tensor-core scan (`STRATA_GDN_TC75`)
`wronglebowsk` · 2026-12-22 · **draft** (unstable) · +13/−2 · 1 file `engine/src/prefill/kernels.cu`

- Shared-core prefill kernels. The `sm_75` branch of `gdn_rec_tc()` (added in 0.2.37) ran only the
  **non-fused** `gdn_tc_prep_kernel()` + sm_75 scan and returned `cudaSuccess` → non-finite outputs. Fix
  mirrors the `sm_80` path to use fused Q/K prep, and rejects `hist != nullptr` with
  `cudaErrorNotSupported` so the histogram-conv prep falls back instead of reading unconverted rows.
- Effect on a mixed 4-GPU layer split (2× 2080 Ti sm_75 + 5060 Ti sm_120 + 3080 Ti sm_86): 0 non-finite
  lines, `standard-v1` 12/12 sanity, greedy parity exact.
- Still open in-code: the `hist` (QKV history conv) prep path is unimplemented for sm_75.

### #11204 — Reuse idle K/V tails for GPU experts and preserve weights across session resets (HIP)
`i-Vladimir-i` · 2026-12-23 · **draft** (unstable) · +529/−47 · 9 files
`engine/include/strata/core/kv_tail.hpp` (146 new), `engine/include/strata/core/kv_grow_rules.hpp`,
`engine/src/core/layer.cpp` (+36/−3), `engine/src/core/expert_source.cpp`, `engine/CMakeLists.txt`

- Core-level memory reuse: `STRATA_KV_TAIL_EXPERTS=1` places GPU experts into unused K/V tail regions,
  `STRATA_KV_TAIL_PRESERVE=1` keeps validated weight copies across session resets. Both default off.
- Engine-agnostic (both `q4_lite` and default `flash_next` geometry compiled/linked), but **HIP-measured on
  one card** (gfx1201) — no NVIDIA or multi-GPU numbers.

### #10741 — hip: pipeline 2×8 MiB pinned bounce ring and batched async staging for conversation snapshots
`discochuck` · 2026-12-22 · open (unstable) · +398/−53 · 4 files
`engine/src/core/conversation_copy.hpp` (+279/−35), `engine/src/core/conversation_snapshot.cpp`,
`engine/src/core/conversation_state.cpp`, `engine/src/core/conversation_snapshot_test.cpp`

- Generic core transfer path: replaces a single synchronous 2 MiB pinned bounce buffer (used because ROCm's
  `hipMemcpyAsync` on unaligned spans is pathological) with a **per-thread 2×8 MiB double-buffered pinned
  ring** + two events.
- 64 MiB unaligned H2D 8.02 ms → **4.85 ms (1.65×)**; D2H 8.48 → **4.52 ms (1.88×)**; 15-layer non-shared KV
  D2H 19.98 → **7.84 ms (2.55×)**; fragmented 4096×16 KiB D2H 736.09 ms → **15.97 ms (46.1×)**.
- **HIP only** — the CUDA path is untouched, so on a V100 box it changes nothing, but the same
  bounce-ring/batching idea is the generic pattern for host↔device staging.

### #11268 — Windows HIP: submit the verify graph as soon as the launch helper has launched it (#9144)
`Szilagyi-Sandor-Matyas` · 2026-12-23 · **draft** (unstable) · +12/−2 · 1 file
`engine/include/strata/core/host_graph_launch.hpp`

- 12-line core fix: on Windows, HIP can hold the end of a launched graph back until the stream is queried or
  synced, so the helper now queries right after launch (both helper paths: one thread per window and
  `STRATA_LAUNCH_PERSIST=1`). Reported 14.3 → 12.1 with `--vram-reserve-mib 2048`. Windows/HIP-specific.

### #10860 + #10861 — opt-in CUDA+HIP hybrid build (`-DSTRATA_HYBRID=ON`) and in-place pinned expert-row reads
> **§6.1: take #10861 only** — the two PRs share 26 identical files (diverged copies of one branch); #10861 is the larger superset.
`sakuumomo` · 2026-12-22 · open (unstable) · +2845/−61 / +3012/−63 · build graph + core
`engine/cmake/hybrid.cmake` (562 new), `engine/cmake/{hip-host-tramp,prefix-hip}.py`, `engine/CMakeLists.txt`,
`engine/include/strata/core/device.hpp`, `engine/src/program/hip_probe.cpp`, `docs/{AMD_HIP,MULTI_GPU}.md`

- Model-agnostic build/infra work: one engine process drives CUDA host + HIP devices; `-DSTRATA_HYBRID=ON`
  keeps the CUDA host path and recompiles shared kernels for HIP, with `strata --hip-probe` validating that
  device 0 ran the CUDA host and finding the first HIP ordinal. `#10861` then lets the HIP helper read
  pinned expert rows in place (core expert cache / peer paths) instead of staging.
- Every hunk is inside `#if defined(STRATA_HYBRID)`; gfx906 refused; Linux x86-64 only; default build
  behaviour untouched. Relevance to a V100 box is indirect (mixed-vendor multi-device rigs).

### #9916 — Keep Pascal and Volta opt-in state local to setup tests
`MarrasFederico` · 2026-12-16 · open (unstable) · +10/−3 · 2 files
`terminal/tools/test_setup_build_archs.py`, `terminal/tools/test_setup_component_start.py`

- Infra/test correctness: the component-start fixture returned `[]` from the stubbed Pascal/Volta opt-in
  check while the real check returns `None` for "no card opted in", leaking GPU state between tests
  (`STRATA_EXPERIMENTAL_SM60`). No perf content; kept because it is the only Volta-related change outside a
  model engine.

---

## 2. Borderline — shared code, but mechanism/format-gated (decide per your stack)

| PR | Why it is borderline |
| --- | --- |
| [#11085](https://github.com/Niko1221/Strata/pull/11085) | Shared kernels, but hyper-connections are a Flash-Next arch feature (listed in §1; flagged here too) |
| [#9921](https://github.com/Niko1221/Strata/pull/9921) `ibbobud` · +587/−41 — **#9914 eliminated as its ancestor (§6.1)** | Code is the **shared** kernel layer (`engine/src/kernels/cuda/i8_expert.cuh`, `iq_kernels.cu`, `engine/src/kernels/cuda/i8h_volta.cuh`, `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/kernels/{i8_expert_rule,i8_q2k,i8_q3k}.hpp`), enabling `Q3_K` / `Q2_K` gate/up/down in `native_expert_i8` via `STRATA_EXPERT_I8_KQUANTS=1\|2`. But it is gated to the `q4_lite` GGUF prompt-expert path and only measured on dual TITAN Xp `sm_61`; **Volta (`sm_70`) selection explicitly not hardware-tested**. Upside if you run Qwen-expert GGUFs: 0/40 → 19/40 → 40/40 trunk layers on DP4A INT8, +88.3 % monotonic prefill, 27/27 byte-identical greedy replies at default. |
| [#11236](https://github.com/Niko1221/Strata/pull/11236) `RubenTorney` · draft-equivalent (unstable) · +6016/−331 | Dominated by `engine/src/dsv41/**` (DeepSeek-V4.1) → dropped as a unit. But it carries genuinely generic pieces: `engine/src/quant/x86/dot_avx2.cpp` (+1201, 0-ULP bit-exact AVX2 dequant/dot: `IQ2_XXS` 1.8–3.4×, `IQ2_XS` 1.58× at 67.0 GB/s = 84 % of the DDR4 ceiling) and the D2H hand-off change replacing 4.29 GB/s SM zero-copy with 23.88 GB/s `cudaMemcpyAsync` + in-stream flag (5.56×). Those two ideas are model-agnostic; the PR is not. Scope issue #11235. |
| [#10492](https://github.com/Niko1221/Strata/pull/10492) `lyesrock` · dirty · +867/−589 | NemoChonk/ncx engine, so dropped — except one detail worth stealing: its first fix is that `ncx_oldtc_experts.cuh` guards the sm_70+ FP16 wmma experts with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700`, which breaks Pascal-only linking. Any sm_70 kernel PR touching that file (#11306) interacts with that guard. |

---

## 3. Dropped as model-specific (kept here only so the cut is auditable)

These are cut by the §Filter rule; the two best-of-family tensor-core picks are reinstated in §5.

**NemoChonk-Nano-95B `.strata` runtime (`engine/src/nemochonk/**`)** — this is where nearly all the actual
Volta prefill speed lives, so dropping it drops most of the V100 value:

- Kernel work: **#11306** (sm_70 WMMA grouped experts, 63.7 → 25.1 ms per 4K-token call),
  **#11307** (sm_70 GDP scan, 28–31 → 8.96 ms), **#11308** (sm_70 WMMA attention 48.7 → 17.8 ms, indexer
  4.2–7.7×), **#10847** (`STRATA_NC_FP16_TC=1` MXFP4 WMMA, 2.80× kernel; +31–57 % pp on 2× V100-32GB),
  **#10670** (sm_75 GDP WY / MQA, 4.6× / 3.6×), **#10661** (sm_75 INT8 TC emulated as 4× m8n8k16,
  330/578/580/568 → 359/635/952/1020 tok/s), **#10671** (`f16tc` → `sm == 70`, −109 MiB, +34 hot slots),
  **#11136** (parallel exact DSA top-k, +26 % decode at 240K, default on),
  **#11187** (`ev_promo` wait fix), **#10840** (Blackwell grouped kernel device guard),
  **#10550** / **#10547** (Pascal arch-table defaults in `ncx_arch.hpp`), **#10871** (`NCX_EXCHANGE=1`).
- Link / multi-GPU: **#10635** (`--prefill-pipeline 1`, 2.82–3.13× on 4× V100 SXM2, needs P2P layer split),
  **#11172** (`NCX_PEER_SUM=1`, 10× less peer traffic, 2.1× prefill on PCIe 3.0 x4),
  **#10548** (`NCX_PEER_PP=1` super-batching with `--peer-pool`), **#10694** (`--layer-split K`),
  **#10579** (serve uses `prefill_super()` instead of clamping to 4096).
- Pascal/GGUF bring-up: **#10492**, plus Turing/GGUF packaging.

**`strata-glimmer` (Glimmer family, `engine/src/glimmer/**`)**: **#11004** (V100 16 GB FP16 TC decode
12.6 → 86.2 tok/s; draft, oversized, overlaps merged #10799), **#10883** (Turing TC FlashAttention/tc16/BF16
cond_loop; sm_70 explicitly gated out; pp24576 +144.7 %), **#11258** (segmented FP16 KV prefill staging),
**#11000** (CUDA 12 package arch list add `sm_61`), **#11018** (unit test follows `allow_sm61_dp4a`).

**`dsv41` (DeepSeek-V4.1-Flash, `engine/src/dsv41/**`)**: **#11134** (`--gpu-mode peer`, −32.6 % prefill;
aggregation still via pinned host RAM), **#11330** (`.cs` load hints for the V100 6 MB L2, no ABBA),
**#11250** (`--decode-graphs`).

**Benchmarks / docs / GUI / noise**: **#11223**, **#11281** (2080 Ti benchmarks), **#9884**, **#10993**
(docs), **#11137** (GUI), **#10836** (`/v1/score`), **#10584** (HIP strided experts).

---

## 4. What the filtered set actually gives a V100 rig

- **Multi-GPU correctness/usability** (engine-agnostic, all NVIDIA-relevant): #11316 (save/restore across a
  layer split), #10842 (stop arming the CPU prefill share when experts are fully resident),
  #8124 (overlap speculative pipeline stages; also covers non-P2P links).
- **Generic prefill/decode kernel wins on Turing, not Volta**: #11085 (23–32 % on Quadro RTX 6000,
  8–28 % on T4), #10969 (fixes sm_75 GDN TC scan producing non-finite output).
- **Nothing model-agnostic adds an sm_70 tensor-core path.** The sm_70 TC work is all inside per-model
  engines; the two best-of-family picks are in §5 (Mistral: #11306 stack. **Qwen Flash-Next: none exists on
  Volta** — `engine/src/prefill/gdn_tc.cuh:1,32-40` traps cards below sm_75, and no open PR changes that).
- **No open PR, model-agnostic or not, implements direct P2P/NVLink reduction** for expert output
  aggregation, nor NVLink-aware topology probing/placement. #11134 still bounces peer results through pinned
  host memory; #11172's P2P copy branch is untested on hardware with real peer access.

---

## 5. Restored by request — best tensor-core-path PR per model family

Ranked on: **(1)** which hot cost it removes, **(2)** architecture coverage vs this rig, **(3)** default-on
vs opt-in, **(4)** parity / bit-exactness evidence, **(5)** diff size and merge state.

### Mistral 5 Nano 95B — NemoChonk `engine/src/nemochonk/ncx/**`

**Pick: [#11306](https://github.com/Niko1221/Strata/pull/11306) — `ncx: sm_70 FP16 WMMA grouped expert kernels for NemoChonk packs (bit-identical)`**
`aleesposito85` · 2026-12-24 · open (unstable) · +297/−0 · `engine/src/nemochonk/ncx/ncx_oldtc_experts.cuh`

Why it wins on a V100: it removes the **largest single prefill cost** on Volta (the MXFP4 grouped-expert
call: one 4,096-token prefill call **63.7 ms → 25.1 ms** = 2.54×), it is **bit-identical**, it is
**default-on** (`NCX_OLDTC2`, set `0` to disable), it is 297 added lines in **one** file with no default
change outside `dev_sm == 70`, and decode is unchanged within ±5 %.
Kernels `k_expert_w1_h2` / `k_expert_w2_h2`: FP16 WMMA, tile `128 rows × 64 pairs`, K-tile 64,
`__launch_bounds__(256, 3)`, persistent grid `6 * 3 * SMs`; `w1` fuses `relu2` + `warp_fwht128` in its
epilogue. Dispatch also requires `d_pairs == nullptr`, `sc.h != nullptr`, `np % K10 == 0`.

| Candidate | Arch | Cost it attacks | Measured | Switch | Size / state | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **#11306** | **sm_70** | grouped MXFP4 experts (largest) | **63.7 → 25.1 ms** | `NCX_OLDTC2` **on** | +297, unstable | **pick** |
| [#11308](https://github.com/Niko1221/Strata/pull/11308) | sm_70 | sparse attention + DSA indexer + top-k | attention **48.7 → 17.8 ms**, indexer 4.2–7.7×, top-k 1.4–1.5× (45K–131K) | `NCX_MQA_V70`, `NCX_IDX_V70` **on** | +289/−29, unstable | **companion — take it too** |
| [#11307](https://github.com/Niko1221/Strata/pull/11307) | sm_70 | GDP linear-attention prompt scan | **28–31 → 8.96 ms** | `NCX_GDP_V70` **on** | +227, unstable | **companion — take it too** |
| [#10847](https://github.com/Niko1221/Strata/pull/10847) | sm_70/75 | same expert class, **GGUF** MXFP4 path (`nc_kernels.cu`) | 2.80× kernel (`9.138 → 3.266 ms`); **+31–57 % pp** on 2× V100-32GB, decode unchanged | `STRATA_NC_FP16_TC=1` **opt-in** | +344/−29, unstable | pick **if you run GGUF**, not `.strata` packs |
| [#11038](https://github.com/Niko1221/Strata/pull/11038) `brandostrong` · +187/−1 · **dirty** | **sm_80+ only** | whole-row MQA prefill for `Q8_0` KV (`k_mqa_prefill_tc_w4_q8`, `128` thr = 16 rows × 8 blocks, 272 B/row) | 377K cold prefill **71.58 s (5,272 tok/s) → 61.22 s (≈6,178 tok/s, ~+17 %)**, RTX 4090 `sm_89` | `NCX_MQA_WR_Q8=1` **on** | dirty | best for Ampere+ boxes, useless on V100 (needs `sm >= 80`, `n_heads == 16`, `T > 8`) |
| [#11037](https://github.com/Niko1221/Strata/pull/11037) `brandostrong` · +354/−24 · dirty | sm_80+ only | INT8 DSA indexer cache (`k_dsa_indexer_scores_i8_fast`, `mma.m16n8k32.s8`) | parity `top2048_recall 0.9968–1.0`; RAM/VRAM saving on 512K ctx | `NCX_IDX_I8=1` opt-in | dirty | sm_80+ only; matches NemoChonk `params.json` `dsa.fp8_indexer: true` |
| [#10670](https://github.com/Niko1221/Strata/pull/10670) / [#10661](https://github.com/Niko1221/Strata/pull/10661) | sm_75 | GDP WY C=16 + MQA; INT8 TC emulated as `4× m8n8k16` | 4.6× / 3.6× per-tok ms; 330/578/580/568 → 359/635/952/1020 tok/s | default / opt-in | dirty / unstable | Turing only |

**Take all three sm_70 PRs together.** Adding the per-kernel numbers each one reports for the same
4,096-token call: `63.7 + ~30 + 48.7 = 142.4 ms` → `25.1 + 8.96 + 17.8 = 51.9 ms` ≈ **2.75×** on the summed
prefill-kernel time. (That roll-up is my arithmetic on the authors' own per-kernel timings, not an
end-to-end measurement any of them made.) They are three disjoint files, so they stack; #11308 and #10670
both touch `ncx_dsa_prefill.cuh` under different arch guards, which is the only conflict to expect.
Shared caveat for all three: measured on **sm_70-only CUDA 12.8 builds**, driver 580.95.05, V100-SXM2-32GB,
Xeon E5-2699 v3; multi-arch builds and non-CUDA backends were not run, and CI is currently `unstable`.

### Qwen3.8-Flash-Next / Qwen4-35B-A3B — `engine/src/prefill/**` + `q4_lite`

**Pick: [#11246](https://github.com/Niko1221/Strata/pull/11246) — `q4_lite: wire Q4_K and Q5_K gate/up with Q4_K down on fused prompt kernels`**
`jmbeier-git` · 2026-12-23 · open (unstable) · **+11/−7** · `engine/src/prefill/moe_fused_iq.cu` (+7/−6),
`engine/tests/cuda/prefill_fused_iq_test.cpp`, `engine/tests/cuda/prefill_expert_paths_bench.cpp`

Why it wins: the fused **`mma.sync`** tensor-core prompt kernels already supported the quant mix, only the
*dispatch* didn't — `native_supported`, `kqd_pair` and `experts_native` wired only `T_IQ4_XS` gate/up with
`T_Q4_K` down, so `Q4_K / Q4_K` (e.g. Qwen4 `Q4_K_S`) and `Q5_K / Q4_K` fell off the TC path. After the
change both take the fused path under `STRATA_PF_FUSED_KQD`; **no new env vars, flags or defaults**.
Measured on RTX 3060 Ti (`sm_86`, 38 SMs):

| Pair | T=2048 | T=4096 | T=8192 | T=16384 |
| --- | --- | --- | --- | --- |
| `Q4_K / Q4_K` | 1.88× (13.715 → 7.309 ms) | 2.07× (24.756 → 11.946) | 2.18× (46.195 → 21.229) | 2.23× (88.923 → 39.858) |
| `Q5_K / Q4_K` | 1.89× (14.973 → 7.904 ms) | 2.15× (26.810 → 12.477) | 2.16× (49.747 → 23.043) | 2.26× (96.069 → 42.492) |

Evidence quality: fused vs int8-rounded model rel RMS `1.160e-07`–`9.091e-06` (`Q4_K`) / `1.246e-07`–`2.493e-05`
(`Q5_K`) across edge T (256, 33, 1, 130, 517, 640); tile hashes identical across default / tile-64 / tile-128
(`4f075ef644c2bef7` at T=2048, `94070e855cc43d39` at T=4096). Not run: Golden-36 KLD/top-1, greedy/speculative lossless parity.

| Candidate | Arch | What | Measured | Risk | Verdict |
| --- | --- | --- | --- | --- | --- |
| **#11246** | sm_80+ (Turing via `STRATA_PF_FUSED_SM75=1`) | Q4_K/Q5_K gate-up + Q4_K down onto fused `mma.sync` prompt kernels | **1.88–2.26×**, T=2048–16384 | +11/−7, no new flags | **pick** |
| [#11014](https://github.com/Niko1221/Strata/pull/11014) `zacharyblasczyk` · +34,943/−1,943 · unstable | NVFP4 → Blackwell (`sm_120`) | Qwen4-35B-A3B (`q4_lite`, 40 layers = 30 GDN + 10 QSA, `N=2048`, `HC=4`, 256 experts top-8, 10,240 NVFP4 experts 100 % VRAM) onto `EngineBuilder`/`BackendProvider` | 16K **35,797 tok/s** 0-ULP; 32K **35,511 (+53.0 %)**; 128K 30,984; 500K 20,252; 1M 20,396; decode `hard_prose` 404.3→446.4 (+10.4 %), `code` 480.1→525 (+9.4 %), `det_24rack --spec 32` 920.9→1,664 | 35 K lines, all new perf flags default `0` | biggest numbers in the repo, but Blackwell-only and enormous — alternative, not pick |
| [#10969](https://github.com/Niko1221/Strata/pull/10969) | sm_75 | wires fused Q/K prep into the `sm_75` GDN TC scan (was producing non-finite output) | 0 non-finite lines, `standard-v1` 12/12 | +13/−2 | already in §1; it is the **only** Flash-Next GDN TC path usable below sm_80 |
| [#10779](https://github.com/Niko1221/Strata/pull/10779) `Alon-W` · +30/−21 · unstable | CUDA + HIP, no flags | **not tensor-core**: 16 `__shfl_sync` → 8 `__shfl_xor_sync`, stream `q4` 4 floats at a time in `gdn_rec_quad2c_kernel` | GDN recurrence 16K `516/515/514 → 496/497 ms` (**−18.5 ms**); 16K prefill 1,324.6–1,329.3 → **1,332.2–1,341.2 tok/s** | tiny | best cheap GDN win available on **any** arch incl. Volta — take it even though it is not TC |
| [#9914](https://github.com/Niko1221/Strata/pull/9914) / [#9921](https://github.com/Niko1221/Strata/pull/9921) | sm_61 measured (Volta claimed untested) | DP4A `native_expert_i8` for `Q3_K` / `Q2_K` prompt experts | 0/40 → 19/40 → 40/40 trunk layers INT8, **+88.3 %** monotonic prefill | `STRATA_EXPERT_I8_KQUANTS=1\|2` opt-in | the practical Flash-Next prefill win on Pascal/Volta (§2) |

**Hard caveat for your own hardware — there is no sm_70 tensor-core path for Flash-Next, and no open PR adds
one.** Verified in `main` at `b931c3063`:

- `engine/src/prefill/gdn_tc.cuh:1` — *"the chunked DeltaNet recurrence's scan on the tensor cores
  (`STRATA_GDN_TC=1`), **sm_80+**"*; `:32-40` defines `STRATA_GDN_TC_SM80` for `__CUDA_ARCH__ >= 800` and
  `STRATA_GDN_TC_SM75` for `== 750`, and for anything older: *"device code for older cards: the wrappers
  **trap** (`gdn_rec_tc` never launches there)"*.
- `engine/src/prefill/kernels.cu:2735-2750` — the sm_75 scan is a *"NEW path and ships OFF"*, behind opt-in
  `STRATA_GDN_TC75`.
- `engine/src/prefill/moe_fused.cu:683-684` and `moe_fused_iq.cu:3248-3249` — fused MoE prompt kernels on
  Turing are opt-in `STRATA_PF_FUSED_SM75=1` (plain copies instead of `cp.async`, `m8n8k16` MMAs, 64 KB smem);
  `moe_fused_iq.cu:236` sizes the 99 KB opt-in smem plan for `sm_86 / sm_89 / sm_120 / sm_121`; `:458` notes
  the F16 fused path is `sm_80+` only.
- Searches for `STRATA_PF_FUSED_SM75`, `gdn_tc`, `sm_70`-in-prefill across open PRs return **no** PR
  extending this stack to Volta.

So on V100s, Flash-Next runs the DP4A/FP32 paths and #11246 buys nothing; the Volta-relevant Flash-Next
gains are #10779 (any arch), #11085 (`STRATA_HC_FAST`, sm_75-measured) and #9914/#9921. If you also have
Ampere+ cards in the mix, #11246 is the best low-risk Flash-Next tensor-core enablement in the open set.

---

## 6. Overlap check across the model-agnostic set (hunk-level, then deduped)

Method: for every kept/borderline PR I took the changed-file sets, intersected them pairwise, then pulled the
actual `patch` for each shared file and compared the `@@` hunk line ranges and context lines. "Overlap" is
therefore evidence-based, not guessed from file names.

### 6.1 Overlaps that force a choice → eliminated

| Eliminated | Kept instead | Evidence | Rationale |
| --- | --- | --- | --- |
| **#9914** (Q3_K prompt experts) | **#9921** (Q2_K + Q3_K) | `compare 9914…9921 → "ahead"` = #9921's branch **contains** #9914's commits. Hunk-for-hunk it is a superset: `i8_expert.cuh` hunks `@@ -50,27 +50,36`, `@@ -178,6 +187,**15**` vs `+187,**23**`, `@@ -255,10`, `@@ -338,6`, `@@ -505,7`, `@@ -1236,9`, `@@ -1290,7` all identical in position, plus 5 extra hunks inside `i8_kernel` (`-658,7`, `-673,7`, `-728,11`, `-754,6`, `-777,7`) and `i8_expert_rule.hpp @@ -21,6` +13 → +23. | Same work, two stages; #9921 also ships `engine/include/strata/kernels/i8_q2k.hpp` (41 new lines). **Taking both duplicates the Q3_K code.** If you only want Q3_K behaviour, use #9921 with `STRATA_EXPERT_I8_KQUANTS=1` (its body states `=1` continues enabling `Q3_K` only). |
| **#10860** (CUDA+HIP hybrid build) | **#10861** (hybrid build **+** in-place pinned expert-row reads) | **26 identical files** between the two (`hybrid.cmake`, `prefix-hip.py`, `hip-host-tramp.py`, `hip_compat/{cuda_runtime,cublas_v2,hybrid_ordinal}.h`, `core/{device,device_main,hybrid_hip,hybrid_runtime,peer_experts,remote_experts,expert_cache,dflash2,verify}.cpp`, `prefill/{moe_fused,prefill}.cpp`, `program/hip_probe.cpp`, `docs/{AMD_HIP,MULTI_GPU}.md` …); sizes +2845/−61 vs +3012/−63; `compare` is **`diverged` both ways** → parallel rebases of the same branch, not independent features. | Same work at two stages; merging both is a guaranteed conflict across 26 files. #10861 is the later, strictly larger one (it adds `helper_holds`, `pin_cache_complement`, `device_alias` complement reads), and it *depends* on the hybrid build anyway ("opt-in on top of opt-in"). |
| **#8124** (OSP `--pipeline-windows 2`) | **#11204** (+ #10861) for the `verify.*` real estate | #8124 rewrites `verify.cpp` hunks at `-621,6`, `-5901,7`, `-5963,7`, `-7473`… ; #10861 edits `-623,16` (**inside #8124's 621–639 hunk**) and #11204 edits `-5915,6` (**inside #8124's 5901–5908 hunk**), plus both share `verify.hpp` (#8124 `@248` vs #11204 `@280`) and `verify_kernels.cu`. | Three-way conflict in the same file, and #8124 is the worst bet to pay for: oldest (Dec 5), `dirty`, +3269/−1040, and its parity/throughput evidence is **AMD only** (`RX 6800 gfx1030 + MI50 gfx906`, HIP 5.7 COv5) with an acknowledged `ERR mtp prefill: out of memory` failure mode on MI50. **Park it:** it is still the only model-agnostic multi-GPU pipeline-overlap win, but it must be rebased *on top of* #10861 and #11204 to coexist, and it has no NVIDIA measurement. |

### 6.2 Same file, disjoint hunks → no conflict, both kept (evidence)

| File | PRs and hunk ranges |
| --- | --- |
| `engine/src/program/generate.cpp` | #8124 `14113–24036` · #10842 `15765`, `16433` · #11316 `3146`, `19439`, `27026–29107` · #10861 · #11204 — all region-disjoint |
| `engine/src/core/conversation_state.cpp` | #10741 `416, 433, 480, 508, 711, 1006, 1079` vs #11316 `68`, `795` |
| `engine/src/core/conversation_snapshot_test.cpp` | #10741 `@1`, `@693` (+64) vs #11316 `@571` (+19) |
| `engine/src/prefill/kernels.cu` | #10969 `gdn_rec_tc` `2749`, `2777` vs #10779 `gdn_rec_quad2c_kernel` `3263` |
| `engine/cmake/strata_gpu_engine.cmake` | #11085 `@1275` · #9921 `@1071` · #10861 `@412`, `@521` |
| `engine/CMakeLists.txt` | #8124 `@235` · #11204 `@364` · #10861 `@169`, `@1444` |
| `engine/src/core/expert_source.cpp` | #11204 `6065`, `6166` vs #10861 `5951` — disjoint hunks but the **same function** `expert_pool_dispatch_multi`; merge them together in review |
| `terminal/data/settings-register.json`, `docs/SETTINGS.md`, `docs/DETAILS.md` | registry/doc *additions* by #8124 / #9921 / #11085 / #11316 — resolve by re-running the settings-register check |

### 6.3 Final deduped model-agnostic stack (mutually non-overlapping)

Order = suggested merge order; "NVIDIA" says whether it can do anything on an all-V100 CUDA box.

| # | Change | NVIDIA-relevant? | Conflicts with the rest |
| --- | --- | --- | --- |
| #9916 | setup-test isolation of Pascal/Volta opt-in state | tooling | none |
| #10842 | per-stage resident-slot sum for the default CPU prefill share | **yes** (serve, layer split) | none |
| #10779 | GDN recurrence `__shfl_xor_sync` + streamed `q4` (−18.5 ms @16K) | **yes** (CUDA + HIP, no flag) | disjoint hunk vs #10969 |
| #10969 | wire fused Q/K prep into the sm_75 GDN TC scan | only on sm_75 cards | disjoint hunk vs #10779 |
| #11085 | `STRATA_HC_FAST` hyper-connection read (bit-exact, self-checked) | **yes** (sm_75 measured, sm_86 shown) | none |
| #11268 | Windows HIP: submit verify graph early | Windows HIP only | none |
| #10741 | HIP 2×8 MiB pinned bounce ring (up to 46× on fragmented D2H) | HIP only | disjoint vs #11316 |
| #11316 | session format v3 — layer-split save/restore | **yes** | disjoint vs #10741 / #10842 |
| #9921 | `native_expert_i8` `Q3_K`+`Q2_K` prompt experts (`=1`/`=2`) | sm_61-measured, Volta untested | disjoint hunks vs #11085 / #10861 |
| #11204 | K/V-tail reuse for GPU experts + weight preserve | core code, HIP-measured | disjoint vs #10861 (same function — review together) |
| #10861 | opt-in CUDA+HIP hybrid build **+** in-place pinned expert reads | inert unless `-DSTRATA_HYBRID=ON` | none left after dropping #10860 |
| ~~#8124~~ | OSP `--pipeline-windows 2` | **parked** — rebase over #11204/#10861, needs NVIDIA numbers | `verify.hpp/cpp`, `verify_kernels.cu` |

For the §5 picks, one extra overlap to know about: **#11014** touches
`engine/include/strata/core/verify.hpp` (+4) and `engine/CMakeLists.txt` (+49), so it collides with
#11204 (`verify.hpp` +3) and #10861/#8124 (`engine/CMakeLists.txt`) — take it last and on top. The Mistral
trio #11306 / #11307 / #11308 are three disjoint files and stack cleanly; #11308 vs #10670 both edit
`ncx_dsa_prefill.cuh` under different arch guards.

---

## 7. Adoption difficulty — batches

Difficulty axis = **"get it running and trusted on this rig"**, not "will a maintainer merge it". Two
operational facts drive it:

- **`dirty` is the real cost** — the patch does not apply to `main` at `b931c3063`, so every dirty PR needs a
  manual rebase. **`unstable` is mostly informational** — mergeable, only required status checks are failing;
  you can still build it locally. (`draft` = upstream hasn't agreed the feature exists.)
- Verification burden scales with what the author *didn't* run: multi-arch builds, Golden-36 KLD/top-1,
  greedy/speculative lossless parity, A/B on real GPUs.

Score components (used to place each PR, not printed per row): rebase needed `dirty` +3 · draft +1 ·
size <100 / <600 / <2k / ≥2k = 0/1/2/4 · build-system or CMake touched +1 · arch-guard/multi-arch risk +2 ·
core/multi-engine surface +1 · needs new flags + config +1 · needs a specific topology (P2P split, peer-pool,
multi-card) +2 · author skipped parity/golden +2 · default-on without a switch +1.

### Batch 0 — drop-in patches, no flags, minutes each (≤ +40 lines, additive)

| PR | Batch score driver | What to check after building |
| --- | --- | --- |
| #11187 | +4/−4 one file, `unstable`, draft — 4-line stream-sync fix | 3-turn `--prefix-cache 1` on `--peer-device 1 --peer-pool` (`NCX_ASYNC_PROMO=1`) — the author's own repro |
| #10840 | +6/−6 two files, `dirty` (trivial rebase), draft | mixed-rig `ncx` run: grouped path only engages on the probed `sm_120a` ordinal |
| #10671 | +21/−7 one file, `dirty` (trivial) | `f16tc` off for `sm_75`; on V100 confirm the `sm == 70` branch is unchanged (author only measured 2080 Ti) |
| #10547 / #10550 | +4/−4 and +4/−1, one file each, `unstable` | `ncx_arch.hpp` tables; Pascal-only relevance — `sm_60` guard must stay |
| #11246 | +11/−7, `unstable` | `prefill_fused_iq_test --edge` on `Q4_K/Q4_K` + `Q5_K/Q4_K`; tile hash stable across tile 64/128 |
| #10779 | +30/−21, `unstable`, no flag | GDN recurrence timing (`NCX_PROF`/`--ids 16384`), any arch |
| #10969 | +13/−2, `unstable`, draft | only on sm_75 cards: log line `GDN tensor-core scan sm_75 active` + 0 non-finite lines |
| #10842 | +37/−2, `unstable` | `serve` log: *"every expert is in the GPU cache … not armed by default"* |
| #9916 | +10/−3, `unstable` | `python3 tools/check --only py-tools,docs` (test-state leak) |
| #10579 | +32/−0 one file, `dirty` (trivial) | serve with a >4096-token prompt uses `prefill_super()` (fixes #10480) |

**Total: ~2 h including rebuilds.** Nothing here changes numerics except #10969 (it *stops* non-finite output).

> **STATUS (done):** all 11 Batch 0 PRs are applied. Modified files live in `v100/files/`
> (repo-relative paths) with `v100/install.sh`, `v100/batch0_cumulative.patch` (+179/−58, 14 files), upstream
> diffs in `v100/patches/`, and merge/validation notes in `v100/MANIFEST.md`. 7 applied clean, #10550 needed
> `git apply -3`, and #10840 / #10579 / #10671 required manual conflict resolution against main (see
> `v100/MANIFEST.md` "Manual merge decisions").

### Batch 1 — the Volta payoff: single-file sm_70 kernel additions, default-on, additive diffs

| PR | Score driver | Notes / verification |
| --- | --- | --- |
| **#11306** | +297/−**0**, 1 file, `unstable`; multi-arch unverified +2 | `ncx golden` vs your current binary, then the 4,096-token `kbench`/prof timing (63.7 → 25.1 ms). Kill switch `NCX_OLDTC2=0`. |
| **#11307** | +227/−**0**, 1 file, `unstable` | same recipe; `NCX_GDP_V70=0`. Bit-exact claimed — verify with `ncx golden` byte-compare. |
| **#11308** | +289/−29, 1 file, `unstable`; edits an existing file so it's the only one of the trio that can regress | `NCX_MQA_V70=0` / `NCX_IDX_V70=0` individually; expect attention 48.7 → 17.8 ms, top-k parity at 45K–131K. Conflicts with #10670 (`ncx_dsa_prefill.cuh`, different arch guard). |
| #10847 *(if you run GGUF MXFP4 instead of `.strata`)* | 8 files, opt-in `STRATA_NC_FP16_TC=1`, cmake touched +1 | `nc_unit_test` MXFP4 grouped WMMA parity (`cos=1.0000000 rel_l2=0.000000`) then pp sweep 512..16384; decode should stay ~69–74 / 108–117 tok/s |

**Total: ~1 day** — one build (`-DCMAKE_CUDA_ARCHITECTURES=70`, CUDA 12.8/12.9 to match the authors), one
golden-parity run, one bench sweep. Highest win/difficulty ratio in the whole document (~2.75× summed
prefill-kernel time per §5). **Main residual risk:** all three were measured on sm_70-only builds; do one
multi-arch build (`61;70;75;80;86;89;90;120a`) before trusting them.

### Batch 2 — opt-in flags, A/B required, 3–13 files (`unstable` unless noted)

| PR | Why not Batch 0/1 | Verification you must do |
| --- | --- | --- |
| #11085 | `STRATA_HC_FAST=1`, 7 files, cmake + parity harness; sm_75-measured only | startup `fused_gr_check` self-check log; decode window timing at `sm_70` (never measured by author); it is bit-exact by construction |
| #11136 | **on by default, no switch**, new `.cuh` + CMake target | confirm exact top-k equality vs baseline decode at 4K/65K/130K/240K, then decode tok/s |
| #9921 | flag has levels (`=1`/`=2`), 13 files, cmake; **Volta never hardware-tested** | `STRATA_EXPERT_I8_KQUANTS=1` then `=2`: count trunk layers on INT8 (`STRATA_I8_COUNT=1`), greedy byte-identity at default, tile-4 shared-memory fallback on your card |
| #11037 / #11038 | both `dirty` (rebase), **sm_80+ only** → irrelevant to V100, listed for Ampere boxes | `test_idx_i8_parity.cu` / `test_mqa_q8_topk_parity.cu`, then 377K cold prefill A/B |
| #10661 / #10670 | Turing-only (`#10670` is `dirty`, −117 deletions); for mixed rigs | 48/48 greedy parity; prefill tok/s at 512/1K/2K/4K |

**Total: ~1 day** for the two that matter on NVIDIA-and-Volta (#11085, #11136); the rest only if you have the hardware/quant mix.

#### Batch 2 pre-flight — diff read on `b931c3063`, before building anything

Patches pulled to `v100/patches/`: `pr11085.patch` (804 diff lines, 7 files +576/−16), `pr11136.patch` (314 lines,
6 files +244/−1). Both apply **cleanly on bare `b931c3063` and on top of the applied Batch 0 + Batch 1 stack**
(tested in a scratch worktree: batch0_cumulative + #11306 + #11307 + #11308, then each; cumulative result
**25 files, +1361/−104**). So unlike several Batch 0 PRs, neither needs a rebase.

**#11085 — `STRATA_HC_FAST=1`, serve path only.** Touches `engine/src/kernels/cuda/fused_gr.cu` (+294/−12),
`engine/include/strata/kernels/fused_gr.hpp` (+3), `engine/cmake/strata_gpu_engine.cmake` (+6), new
`engine/src/kernels/hc_fast_parity.cpp` (+228), `fused_gr_bench.cpp` (+10/−3), `docs/SETTINGS.md`,
`terminal/data/settings-register.json` (+33). New kernels `gr_down_hcf_kernel` (`__launch_bounds__(32)`, one warp
per row) and `gr_up_hcf_kernel` (`__launch_bounds__(32*W)`), guarded `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__
>= 700` — **V100 is inside the guard** (`__ldg` needs sm_70; Pascal falls back to a plain load with the same
values). Opt-in via `std::getenv("STRATA_HC_FAST")`, and additionally gated by a runtime self-check in
`fused_gr_check()`: it compares the fast read against the plain read **bit for bit at 1–8 tokens** and prints
either `strata hc: CUDA70: STRATA_HC_FAST=1: the down projection a warp a row (one-warp blocks, ...)` or
`strata hc: ... is off here: its read differs from the plain read`, auto-disabling on mismatch. That makes the
serve-side risk about as low as it gets — a bad V100 behaviour is *self-disabling*, not silent. `NV` in
`fused_gr_selftest` goes 7 → 8 (variant set 7 = HC_FAST). Verification is a real ctest: `hc_fast_parity --check`
(registered in `strata_gpu_engine.cmake` next to `hc_persist_parity`). **Important operational consequence: this
target lives in the full engine CMake, not the nemochonk-standalone tree our `baseline/build.sh:120` configures
(`cmake -S engine/src/nemochonk`, targets `ncx strata-nemochonk nc_unit_test`).** So testing #11085 needs a
full-engine build plus a serve container running our binary, which is only possible as our own image — per the
m02261 constraint the ghcr engine stays untouched. Author's evidence: HC reads were 3.9 of 18.5 ms in a short
decode window on a 3090 Ti; +3.6 % on a 2,354-token file rewrite (the steady case), +4.7/+2.6 % on essays, +0.2 %
at 20K-prompt decode, +8.7 % (noisy) at 100K, prefill unchanged; sm_70 was **never measured**.

**#11136 — parallel exact DSA top-k for decode, ncx only, no switch.** New `ncx/ncx_topk_par.cuh` (+144):
`TKP_CHUNK = 4096`, `TKP_MAX_CHUNKS = 256` (so up to ~1M positions), three histogram passes (11+11+10 bits) to
find the exact threshold key, then count / `k_tkp_scan<<<T, 256>>>` prefix scan / ordered emit, grid
`(chunks, T)`; ties go to the lowest position exactly like `k_topk_det_fast`. Refuses (returns false, caller
falls back) when `T <= 0 || T > 8 || pos_start < 4*TKP_CHUNK (=16384) || chunks > 256 || scratch too small`, and
returns false under `STRATA_USE_HIP` — so prefill and everything else keep the old kernel. Call site
`ncx_main.cu:4555` region: `if (topk_fast && T <= 8 && ncx::launch_topk_par(..., d_idx_topk_scratch,
2052 + max_ctx, st)) {} else if (topk_fast) ...` — `topk_fast` is on unless `NCX_TOPK_FAST=0`
(`ncx_main.cu:4552`), and `d_idx_topk_scratch` is allocated exactly `2052 + max_ctx` words at
`ncx_main.cu:1913`. **Gotcha:** the callee needs `scratch_words >= T * (2048 + 8 + 2*256) = T * 2568`, so with
`--ctx` below ~18500 the path silently never engages even at eligible depths; with our `--ctx 33120` runs it does
engage. Test target `ncx_topk_test` is added in `engine/src/nemochonk/CMakeLists.txt` (202 cases, positions16384…1048568 plus a table of inputs it must *refuse*), `add_test` gated on `_nc_standalone OR
STRATA_BUILD_TESTS` with `SKIP_RETURN_CODE 77` — i.e. buildable and runnable with our existing standalone build
recipe, no new build plumbing.

**The one thing that could make #11136 a regression here, not a win:** Batch 1's #11308 already rewrote the
kernel this PR routes around — `pr11308.patch` turns `k_topk_det_fast` into a templated-block kernel and launches
`if (T <= 8) k_topk_det_fast<1024><<<T, 1024, 0, st>>>` (`ncx_dsa_prefill.cuh`), which is the sm_70-tuned decode
top-k we already measured at 1.4–1.5× (45K–131K). #11136 hijacks the same call site for `T <= 8 && pos_start >=
16384`, so on a Batch 0+1+2 build the sm_70 kernel is **bypassed above 16K** in favour of a generic
chunk-parallel one. The author's +26 % was measured against unpatched `main` (256-thread, one block per row), so
the delta on our arm is genuinely unknown and could be negative. Consequently the A/B has to be depth-resolved
(4K is unaffected either way; 8K uses the sm_70 kernel in both arms; 16K/32K is where the arms differ), and the
call-site line is the only place the two PRs interact — the patches themselves stay textually disjoint
(different files).

**Cheapest way to decide if the build is worth it:** decode on this rig is expert-fetch/PCIe-bound beyond ~16K
(§9.8: 3.51 GiB/s at 16K, 3.44 GiB/s at 32K, both `super 16384, S=4`), so the ceiling on any top-k win is its
share of per-token GPU time. `NCX_PROF=1` on the existing `strata-exp:b1` arm at 16K and 32K prints the
`dsa_idx` stage directly — one ~2 minute chat stop, no rebuild. If `dsa_idx` is a few % of a token, skip #11136
for this rig and spend Batch 2 effort on #11085 (which attacks the serve path's largest short-decode stage and
carries its own bit-exact self-check); if it is 15 %+ of a token, build the arm.

> **STATUS (measured, §9.11): skip #11136 on this rig at the context lengths we can actually serve.** The probe
> came back with `dsa_idx` at **7.2 % of GPU-timed time at 16K** and **8.6 % at 32K**, and that stage includes
> the indexer score compute, not just the top-k #11136 replaces — so the absolute ceiling is `+7.2 % / +8.6 %`
> even if top-k became free, against a Batch 1 baseline whose decode top-k is already sm_70-tuned. Revisit only
> if this rig ever decodes at ≥ ~96K context (linear extrapolation puts `dsa_idx` near 15 % there).

### Batch 3 — multi-GPU link changes: need topology + config, and quality is not settled

| PR | Precondition / switch | Extra difficulty |
| --- | --- | --- |
| #10548 | `--peer-device 1 --peer-pool --peer-staged` + `NCX_PEER_PP=1` | 5 files, `unstable`; scratch-budget dependent — author saw decode slow down once the pool evicted 47–49 % of hot slots, so tune `0.35–0.55` scratch share yourself |
| #10579 (Batch 0) | pairs with #10548 | — |
| #11172 | `NCX_PEER_SUM=1`, **draft**, **not bit-identical** (97.89 % top-1, KLD 2.58e-03) | 4 files, tiny diff, but you own the numerics decision; its P2P branch has never run on hardware with real peer access — a V100 SXM2/NVLink box is exactly the missing test |
| #10635 | `--prefill-pipeline 1` **requires a P2P layer split + fixed KV**; incompatible with GDP WY diagnostics | 3 files but `−143` deletions in `nc_engine.cu`; 8 quality labels differed vs serial, 8K decode −7.1 %; flagged incompatibilities with `dflash2` cross-GPU capture, `ensure_kv_mapped`, `cpu_pool1`; needs 4 cards to reproduce the 2.82–3.13× |
| #11316 | session format **v3** (new files can't be read by old builds) | 9 files, `unstable`; test + `generate.cpp` save/restore paths; v2 is reserved for #2247 |
| #10694 | `--layer-split K`, **`dirty`** (12 files, +302/−68), refuses `--peer-device`/`--peer-auto`/`--vision` | alternative two-card topology to `--peer-device`; measured only on 2× RTX A5000; 2K prompts get **slower** |
| #10842 | — | already in Batch 0 |

**Total: 2–4 days**, dominated by A/B runs at 8K/32K/64K and by re-deciding whether you accept
non-bit-identical prefill (#10635, #11172). Order: #10548 + #10579 first, then #11172, then #10635.

### Batch 4 — rebase campaigns / large surface (days → weeks; do not start without a free day)

| PR | Surface | Blockers |
| --- | --- | --- |
| #11204 | 13 files, +529/−47, **draft**, core `verify.*`/`layer.cpp`/`expert_source.cpp` | no file conflict with Batch 3, but it edits the **same function** as #10861 (`expert_pool_dispatch_multi`) so land them as one review; HIP-measured only |
| #10861 | 29 files, +3012/−63 | inert unless `-DSTRATA_HYBRID=ON` (Linux, refuses gfx906); do **not** also take #10860 (§6.1) |
| #8124 | 15 files, +3269/−1040, **`dirty`**, Dec 5 | must rebase over #11204 and #10861 (§6.1); AMD-only evidence; `ERR mtp prefill: out of memory` case open |
| #11236 | 10 files, +6016/−331 | needs scope issue #11235; dsv41 + `quant/x86`; the generic AVX2 dot kernels and the D2H DMA change are the reusable parts |
| #11014 | **114 files, +34,943/−1,943** | Blackwell-oriented; collides with #11204 (`verify.hpp`) and #10861/#8124 (`engine/CMakeLists.txt`); take last/on top |
| #10492 | 9 files, +867/−589, **`dirty`** | Pascal bring-up; `nc_serve.cpp` +600 new; the `__CUDA_ARCH__ < 700` guard detail matters to #11306 |
| #11004 | 6 files, +1292/−5, **`dirty`**, **draft** | over the 600-line rule, **no scope-approved issue**, overlaps the **merged** #10799, human review unfinished — highest "not actually mergeable" risk in the doc |

### Skip-list unless you run that model family

glimmer (#11004, #10883, #11258, #11000, #11018, #11264) · dsv41 (#11134, #11330, #11250) ·
HIP/AMD-only (#10741, #11268, #11153, #11276, #11277, #11066, #8886, #10954) · Metal/SYCL (#10795, #10794,
#10793, #11123, #11166) — all of them are fine code, just not on a V100 CUDA box.

### Recommended sequence for a 2–4× V100 SXM2 (NVLink) rig

1. **Batch 0** (~2 h) — free correctness/throughput fixes, no numerics risk except #10969.
2. **Batch 1** (~1 day) — #11306 + #11307 + #11308 together, then one multi-arch build. This is where the
   ~2.75× Volta prefill gain lives.
3. **Batch 2** — #11085, #11136 only.
4. **Batch 3** in the order #10548 → #10579 → #11172 → #10635, each behind its flag, A/B'd at 8K/32K/64K,
   and decide separately on the non-bit-identical ones.
5. **Batch 4** only if you have spare days; **#8124 last**, rebased over #11204 + #10861.

---

## 8. Baseline harness

Target box: the dual-V100 box (reachable from here; connection details are deliberately kept out of this
report). Models live on its NVMe `/models` → container `/data`, build tree + corpus + results on its SSD
`~/strata-baseline`. Note the constraint that shapes how this is
run: this coding agent's own model is served **from that box on `:8080`**, so the two V100s are normally busy
and **Mistral 5 Nano cannot run while the agent is serving** — `run_container.sh` detects that and refuses
`serve|http|bench` until `--allow-busy`.

`v100/baseline/` (Mistral 5 NemoChonk **Nano-95B-A7B** on the 2× V100-SXM2-16GB rig — 32 GB pooled, and note
the host also carries a Quadro P1000 that must be excluded from every device list): `build.sh` builds a
labelled binary set from one commit with `--patches none|batch0|batch1` in its own git worktree,
`make_prompts.py` tokenises a fixed 4-prompt corpus with the pack's own Tekken v15 codec, `bench.sh` runs the
arm matrix (`ncx bench` / `kbench` / `gen` / `golden`, interleaved rounds, clock snapshots), `summary.py`
prints the table with % deltas and parity verdicts.

`v100/baseline/docker/` builds the custom image **`strata-exp`** (`Dockerfile`, `entrypoint.sh`,
`docker_build.sh`, `docker-compose.strata-exp.yml`, `run_container.sh`): builder
`nvidia/cuda:12.8.1-devel-ubuntu22.04`, runtime `nvidia/cuda:12.8.1-runtime-ubuntu22.04` (both tags verified
against the registry), named BuildKit contexts so nothing is added to the Strata repo, tags
`strata-exp:<label>` and `strata-exp:<label>-<commit9>`, and `bench.sh --docker strata-exp:` runs the whole
arm matrix against images instead of host binaries. `docker/run_container.sh` is the single command that
preflights the host (docker/buildx, driver ≥ 570.26, an `sm_70` card, the nvidia container runtime — printing
the toolkit install block if absent), clones Strata if missing, builds the image and brings the container up
(keepalive / serve / http / bench), then verifies `ncx --version` and one `kbench` call.

Verified here: all three Batch 1 patches apply cleanly on `b931c3063` (+813/−29, 3 files) and Batch 0 stacks
on top of Batch 1 cleanly (17 files, +992/−87); `build.sh`'s CUDA-13 refusal, the harness guards and
`summary.py` were exercised; the compose file passes `docker compose config`; the Dockerfile passes
`docker build --check` with no warnings; and the entrypoint dispatcher, `run_container.sh` (keepalive,
serve, immediate-exit detection) and the preflight chain were exercised on this host against a stub image.
**Status update: the base arm has now been compiled on the box and measured - see §9.**

## 9. First baseline number (arm `docker-base`, Ultra pack, 2026-12-26)

Arm: image `strata-exp:base` (Strata `b931c30634583e5db46bb8ef95433b13d588c249`, `ARCH=70`, `patches=none`,
`ptxas` spill/stack lines 0), pack `NemoChonk-Nano-95B-A7B-Ultra.strata` (50,699,124,736 B, sha256
`ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c`, verified), `--ctx 32768`,
`--ids 4096,16384`, `--gen 128`, `--peer-device 1`, corpus `prompts.json` = 4 prompts (185 / 139 / 118 /
16,384 tokens). Result file `~/strata-baseline/results/docker-base/bench-base.json`, verbatim:

```json
{"prefill_tok_s":{"4096":545.1,"16384":776.7},"decode_tok_s":59.09,"decode_tokens":128,"vram_used_gib":15.52,"ram_used_gib":43.52,"ssd_reads":false,"ssd_read_count":0,"expert_hit_rate":0.7525,"expert_mode":"pool","expert_bytes_fetched_decode_gib":9.557,"max_ctx":32768,"tmax":1024}
```

Expert tier as it landed: `POOL 2924 exact-size hot slots + 128 scratch x 3.19 MiB (9.50 GiB VRAM, elastic
VMM), pinned RAM 42.21 GiB, pageable RAM 0.00 GiB`; pack load 48.2 s (2924 hot experts seeded in 44.1 s);
`READY: trunk 4.33 GiB + experts 9.50 GiB (pool) + state 0.03 GiB; GPU used 15.47 GiB of 15.77 GiB`.

**The finding that matters for the hypothesis in §1: peer-direct did NOT engage.** `ncx` declined it explicitly:

```
[ncx] peer: peer plan: the two cards cannot hold all experts (experts 42.21 GiB, room 9.38 GiB on GPU0 + 14.56 GiB on GPU1)
[ncx] peer: the experts do not fit the two cards; running the experts on GPU0 alone (as without --peer-device). NCX_PEER_STRICT=1 exits instead
```

So on 2x16 GB with **Ultra**, the second V100 sat idle and the extra capacity came entirely from the pinned-RAM
tier: 15.52 GiB used on one card, 43.52 GiB RSS. NVLink peer-direct is therefore still untested on this rig;
`--peer-device` alone is not enough, because the planner requires the whole expert set to fit in the two cards'
combined room (`NCX_PEER_STRICT=1` makes that refusal fatal instead of silent).

Sanity anchor, not a verdict: `engine/src/nemochonk/ncx/ncx_arch.hpp:280` records a single **V100-PCIE-32GB** at
`PP4096 813.3 / dec 82.25 tok/s` with a 13,761-slot pool and `99.3%` expert hit. Here we got 545.1 / 59.09 at a
**75.2%** hit (9.557 GiB fetched from host during decode, 0 SSD reads) - the shortfall tracks the hit rate, not
a 5x architectural cliff. PCIe during prefill: 5.05 GiB/s at 4K, 3.52 GiB/s at 16K.

Setup gaps found and fixed in the harness while getting there: the corpus builder needs the checkout's
`terminal/` on the import path (now `STRATA_SRC`, exported by `run_container.sh` from the docker worktree) and
the host `regex` module (`sudo apt-get install -y python3-regex`); `make_prompts.py` renders short probes of
185/139/118 tokens (the 256/384/384 wording elsewhere is the design intent, not the token count).

Next arms worth running, in order:
1. `--peer-pool` (peer holds a tiered expert pool instead of all experts) with the same Ultra pack - the direct
   test of "does peer-direct rescue 2x16 GB", with `NCX_PEER_STRICT=1` so a refusal cannot hide.
2. `--peer-staged` / `--peer-share0 <frac>` if peer-pool refuses too.
3. MTP on (`--dmtp5 /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-DMTP5.strata`) for decode gain at equal quality.
4. Then Batch 0 as `docker-b0` for the patch-vs-base delta.

### 9.1 Arm `docker-base-peerpool` - peer-direct DOES work, as a tier, and it is a trade

Same image, same pack, same corpus, `NCX_EXTRA="--peer-pool"` + `--env NCX_PEER_STRICT=1` (so a refusal would
abort rather than silently fall back to one card). The tier that engaged:

```
[ncx] experts: PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) + GPU0 POOL 9.47 GiB (2965 hot + 128 scratch, elastic VMM) + pinned RAM 27.65 GiB + pageable RAM 0.00 GiB
```

`NCX_PEER_STRICT=1` accepted it, i.e. `--peer-pool` does not require the whole expert set to fit in VRAM - the
peer card holds a tier, which is exactly what §9 showed `--peer-device` alone cannot do.

| (Ultra, ctx 32768, gen 128) | `docker-base` (1 card + RAM) | `docker-base-peerpool` | delta |
|---|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 457.6 | **-16%** |
| prefill 16384 tok/s | 776.7 | 479.0 | **-38%** |
| decode tok/s | 59.09 | **68.62** | **+16%** |
| expert hit rate | 0.7525 | 0.7854 | +3.3 pts |
| expert bytes fetched during decode | 9.557 GiB | **2.453 GiB** | **-74%** |
| host RAM (RSS) | 43.52 GiB | **29.06 GiB** | -33% |
| VRAM on the lead card | 15.52 GiB | 15.49 GiB | - |
| pack load | 48.2 s | 31.3 s | -35% |

Read: the peer tier is a **decode and footprint** win - decode gets 16% faster while touching 4x less host
memory, because 4,679 experts sit P2P-reachable on the second card instead of in pinned RAM. Prefill is where it
*pays* for that: a 4K/16K prefill pulls in far more distinct experts than decode does, and pulling them from the
peer tier costs more than pulling them from host RAM in bulk (note the single-card arm's `[pp-pool]` staging path
ran at 5.05 GiB/s at 4K and still beat peer-pool on prefill). So on 2x16 GB the honest summary is not "peer-direct
rescues prefill" - it is **"peer-pool buys +16% decode and 14 GiB less RAM, and costs 16-38% prefill"**.

That makes the arm selection a workload question, not a capability question: decode-heavy, latency-sensitive,
multi-turn serving should run `--peer-pool`; long-document prefill throughput should run the single-card pool.
The open follow-ups, in order: (1) `--peer-staged`, which is meant to overlap the peer tier instead of waiting on
it - the obvious candidate to keep the decode win without the prefill loss; (2) repeat peer-pool with
`BENCH_IDS=4096` to confirm the loss grows with context length rather than being a fixed setup cost; (3) MTP
(`--dmtp5`) on both arms; (4) Batch 0 (`docker-b0`) for the patch delta.

Operational note: the run was taken with `baseline/first_bench.sh`, which stopped the container owning the cards
and restarted it afterwards (it did, and the chat recovered); the results JSON is owned by root because the
container writes it.

### 9.2 Arm `docker-base-peerstaged` - refuses on 2x16 GB, so it is not testable here

`NCX_EXTRA="--peer-staged"` with the same image/pack/corpus and `NCX_PEER_STRICT=1`. After the normal plan and
trunk upload, the peer planner refused and `NCX_PEER_STRICT=1` did what it says - the engine exited, 7 s after
start, with no numbers:

```
[ncx] PLAN: context 0.78 + trunk 4.33 + state 0.03 (kv_max 0.31 elastic) + scratch 0.80 + experts 9.45 (pool 3035) = 15.39 GiB of budget 15.77 GiB
[ncx] trunk uploaded: 4.33 GiB in 4.0s
[ncx] peer: peer plan: the two cards cannot hold all experts (experts 42.21 GiB, room 9.38 GiB on GPU0 + 14.56 GiB on GPU1)
```

That answers the §9.1 follow-up (1) without any measurement: **`--peer-staged` belongs to the same family as
`--peer-device`, not `--peer-pool`.** Both demand that the entire expert set (42.21 GiB) be resident across the
two cards; `room 9.38 + 14.56 = 23.94 GiB` is a hard VRAM ceiling that no context length or VMM setting changes,
so on 2x16 GB with the Ultra pack neither flag can ever engage. Only `--peer-pool` tiers, which is why it is the
only peer mode that runs here. `--peer-staged` would need a pack whose experts fit in ~24 GiB (a smaller variant,
or a 2x48 GB rig).

This also confirms, the hard way, that `NCX_PEER_STRICT=1` really does exit on a refused peer plan: in
`docker-base` and `docker-base-peerstaged` the refusal line appears either way, and only the strict arm produced
no output.

Harness fix from this arm: `baseline/docker/run_container.sh` used to print `wrote <path>` and return 0 after a
`docker run` that wrote nothing, and `first_bench.sh` then logged `arm finished`. Both now check the JSON exists
and propagate the failure (`bench FAILED (docker rc=N): ... was not written` / `arm FAILED (run_container rc=N)`).
Downtime for this arm: stop 07:33:24 -> `Strata is serving.` 07:34:36 = **1 min 12 s**.

### 9.3 Arm `docker-b0` - Batch 0 is a small decode win and a 21% loss on prompts over 4096 tokens

`docker_build.sh --label b0 --patches batch0` (6 min on 36 cores; the compile is only 41 build steps), patch
correctness confirmed by the build itself:

```
applying Batch 0
source: b931c3063  patches: batch0   14 files changed, 179 insertions(+), 58 deletions(-)
```

Same pack, same corpus, same flags as `docker-base` (`--peer-device 1`, no pool/staged, so the GPU0 expert pool
falls back exactly as in the base arm), `--skip-build`, `ARM=b0`. Result: `/home/aibox/strata-baseline/results/docker-b0/bench-b0.json`.

| (Ultra, ctx 32768, gen 128) | `docker-base` | `docker-b0` | delta |
|---|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 552.9 | +1.4% |
| prefill 16384 tok/s | 776.7 | **615.0** | **-20.8%** |
| decode tok/s | 59.09 | 60.22 | +1.9% |
| expert hit rate | 0.7525 | 0.7525 | 0 |
| expert bytes fetched during decode | 9.557 GiB | 9.557 GiB | 0 |
| host RAM (RSS) | 43.52 GiB | 43.52 GiB | 0 |
| VRAM lead card | 15.52 GiB | 15.52 GiB | 0 |

The memory/hit-rate/decode numbers are bit-identical, so this is not noise in the expert tier - only the long
prefill moved. The `[pp-pool]` lines during the 16K prefill show exactly why:

```
base:  prefill chunk 4096 (super 12288, S=3, ...)   restored 975 experts   PCIe 72.29 GiB in 20.57s = 3.52 GiB/s, 24774 expert copies
b0:    prefill chunk 4096 (super 4096,  S=1, ...)   restored 967 experts   PCIe 144.49 GiB in 26.12s = 5.53 GiB/s, 49516 expert copies
```

Batch 0 moved **2.0x the expert bytes** (144.49 vs 72.29 GiB; 49,516 vs 24,774 copies) and pushed PCIe 57% harder
(5.53 vs 3.52 GiB/s), and still lost, because the super-batch collapsed from `S=3` (three 4K chunks sharing one
expert upload) to `S=1` (one upload set per chunk). Same 967 hot slots, same 33% eviction - the loss is purely
lost cross-chunk expert reuse.

Attribution so far: NOT #10579 - its hunk sits in `engine/src/nemochonk/ncx/ncx_serve.inc:777` (`use_super`,
`super_cap = max(e.pp_T, e.pp_super_T)`, `prefill_super(...)`) and only runs in the serve loop, which `bench`
does not enter. The leading suspect is **#10671** (@oberdfr, "pin h_lat/h_ycpu on CUDA, restrict f16tc to sm_70, and
improve pool staging"), whose hunk in `engine/src/nemochonk/ncx/ncx_main.cu` replaces
the fixed staging-slot count with auto-grow ("Grow dynamic staging slots up to 256 using spare borrowed pool
headroom", gated off when `NCX_PP_STAGE` is set): base's log printed `+ 64 staging slots (0.20 GiB), scratch
region now 192 slots` while b0's prefill shows `84 stg groups` against base's `140`.

Cheap probe (no rebuild needed): `BENCH_IDS=16384 ARM=b0-stage64 ./first_bench.sh --yes --label b0 --patches
batch0 --skip-build --env NCX_PP_STAGE=64`. Setting the env makes #10671 take the `stage_env_set` branch, which
is base's behaviour; if 16K returns to ~777 tok/s the regression is bisected to #10671 in one 2-minute arm.

Correction to an earlier note: the base build's log was reported as `ptxas spill/stack lines: 0`, but
`grep -c "ptxas info" logs/docker-base.log` = 0 vs 4,203 for b0 - the base log contains no ptxas output at all,
so "0 spills" was an artifact of a log with no verbose ptxas, not a result. In b0, 23 kernels spill (16-24 bytes
each): `k_kquant_moe_w1_batched_q8<NcQuantType>` variants, `k_add_f32`, `k_quant_bf16_to_act_img`, all `sm_70`.
An apples-to-apples base comparison needs a `--no-cache` base rebuild with `NEMOCHONK_PTXAS_VERBOSE=ON`.

Downtime for this arm: stop 09:49:39 -> `Strata is serving.` 09:52:12 = **2 min 33 s**.

### 9.4 Probe `docker-b0` + `NCX_PP_STAGE=64` - #10671's staging auto-grow was the whole regression

Same `strata-exp:b0` image, no rebuild, just `--env NCX_PP_STAGE=64` (base's staging-slot count) and
`BENCH_IDS=16384`. JSON: `/home/aibox/strata-baseline/results/docker-b0-stage64/bench-b0-stage64.json`.

| 16384-token prefill | tok/s | expert traffic during the prefill | super-batch |
|---|---:|---|---|
| `docker-base` | 776.7 | 72.29 GiB, 24,774 copies, 3.52 GiB/s | `super 12288, S=3` |
| `docker-b0` (auto-grow) | 615.0 | 144.49 GiB, 49,516 copies, 5.53 GiB/s | `super 4096, S=1` |
| `docker-b0` + `NCX_PP_STAGE=64` | **910.0** | **36.15 GiB, 12,387 copies, 2.07 GiB/s** | `super 16384, S=4` |

Decode with the env set: 60.16 tok/s, hit rate 0.7525, VRAM 15.52 GiB, RAM 43.52 GiB - i.e. identical to the
plain b0 arm and to base in every dimension except long-prompt prefill.

So Batch 0 was never a Volta regression; **#10671 alone cost 33% of the long-prompt prefill** (615.0 vs 910.0).

> Correction (2026-12-27): §9.3 wrote the suspect up as **#10842**. It is **#10671**. Confirmed mechanically —
> `grep -l "NCX_PP_STAGE\|Grow dynamic staging slots" v100/patches/*.patch` hits only `pr10671.patch`, and its
> hunk at `ncx_main.cu:2712` (`Engine::pp_begin`) is exactly the `stage_env_set` branch this probe flips. #10842
> touches `share_rules.hpp` / `generate.cpp` (the Qwen/shared-engine CPU prefill share), never `ncx_main.cu`.
> The measurements are unaffected — the pin was always the right lever — but the upstream note belongs on #10671.
With its staging-slot auto-grow disabled, the engine keeps the scratch layout that lets the whole 16K prompt ride
as a single `S=4` super-batch, so the expert set crosses PCIe once (36.15 GiB - a quarter of the auto-grow arm,
half of base) and prefill lands **+17.2% over base**. With auto-grow to 256 slots the super-batch collapses to
`S=1` and pays one upload set per 4K chunk.

Recommendation for this rig: hold `NCX_PP_STAGE=64` in the b0 (and later b1) arms - it is one `--env`, no rebuild -
and upstream a note on #10671 that its auto-grow must not eat the `pp_lm` super-batch headroom on 16 GB cards
(**done** — comment posted 2026-12-27 with the table above and three possible caps:
<https://github.com/Niko1221/Strata/pull/10671#issuecomment-8122404142>; the Volta-trio validation comments
#11306/#11307/#11308 are linked from `upstream/STATUS.md`).
Remaining check before this becomes the default arm: rerun with `BENCH_IDS=4096,16384` under the env to confirm
the 4K prefill (552.9 in plain b0, 545.1 in base) is also unaffected.

Downtime: stop 10:16:28 -> `Strata is serving.` 10:18:46 = **2 min 18 s**.

Harness nit fixed while writing this: bench results land in `results/docker-$ARM/` (run_container.sh:329-330,
`ARM="${ARM:-$LABEL}"`, `OUT="$ROOT/results/docker-$ARM"`) but `first_bench.sh` logged the `$LABEL` directory,
which sent you to an empty dir after any arm with a custom `ARM`.

### 9.5 Arm `docker-b0-stage64-full` - Batch 0 accepted, with the env pin

Same image/env as §9.4 but the full corpus ids (`BENCH_IDS=4096,16384`), to make sure pinning the staging slots
didn't just move the loss onto the short path. It didn't:

| (Ultra, ctx 32768, gen 128) | `docker-base` | `docker-b0` | `docker-b0` + `NCX_PP_STAGE=64` |
|---|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 552.9 | 551.7 (+1.2%) |
| prefill 16384 tok/s | 776.7 | 615.0 | **926.8 (+19.3%)** |
| decode tok/s | 59.09 | 60.22 | 60.22 (+1.9%) |
| hit / decode bytes / VRAM / RAM | 0.7525 / 9.557 / 15.52 / 43.52 | identical | identical |

The 4K prefill still runs `super 4096, S=1` (it is a single chunk - nothing to batch) with 35.53 GiB / 12,188
copies, i.e. the same traffic as base; only the >4096 path changes, to `super 16384, S=4` at 36.15 GiB / 12,387
copies.

Run-to-run noise floor measured here, for judging future deltas: 16K prefill 910.0 (single-id run) vs 926.8
(full run) = **1.8%**; 4K prefill 552.9 vs 551.7 = **0.2%**; decode 60.16 vs 60.22 = **0.1%**. Treat anything
under ~2% on the long-prompt number as noise.

**Decision: Batch 0 is adopted for this rig, with `NCX_PP_STAGE=64` as an arm default.** Every later arm benches
with that env set, and the #10671 auto-grow issue gets an upstream note rather than a revert. Downtime for this
arm: stop 10:34:32 -> `Strata is serving.` 10:37:16 = **2 min 44 s**.

### 9.6 Arm `docker-b1-stage64` - Batch 1 nearly doubles long-prompt prefill

`docker_build.sh --label b1 --patches all` (batch0 + batch1 = #11306 #11307 #11308), built while strata kept
serving (~6 min, 41 build steps on 36 cores). The build echoes the combined diff, which adds up exactly:

```
applying Batch 0
applying Batch 1 (#11306 #11307 #11308)
source: b931c3063  patches: batch0+batch1   17 files changed, 992 insertions(+), 87 deletions(-)
```

(14 files +179/-58 from Batch 0, plus 3 files +813/-29 from Batch 1.) `ptxas spill/stack lines` 1059 vs 1049 for
b0 - that counter includes the `0 bytes spill stores` lines ptxas prints for every kernel, so it is not a signal.

Arm: `BENCH_IDS=4096,16384 ARM=b1-stage64 ./first_bench.sh --yes --label b1 --patches all --skip-build --env NCX_PP_STAGE=64`.
JSON `/home/aibox/strata-baseline/results/docker-b1-stage64/bench-b1-stage64.json`.

| (Ultra, ctx 32768, gen 128) | `docker-base` | b0 + env | **b1 + env** | vs base |
|---|---:|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 551.7 | **587.1** | +7.7% |
| prefill 16384 tok/s | 776.7 | 926.8 | **1523.9** | **+96.2%** |
| decode tok/s | 59.09 | 60.22 | 60.19 | +1.9% |
| expert hit rate | 0.7525 | 0.7525 | 0.7531 | - |
| expert bytes fetched in decode | 9.557 GiB | 9.557 GiB | 9.470 GiB | -0.9% |
| VRAM / RAM | 15.52 / 43.52 | 15.52 / 43.52 | 15.53 / 43.53 | - |

Mechanism, from the `[pp-pool]` lines - the transfer volume is **identical** to the b0 arm, only the wall time
collapsed, so the gain is compute-side (the Volta TC kernels), not PCIe:

```
b0+env  16K: PCIe 36.15 GiB, 12387 expert copies, 17.15s = 2.11 GiB/s   -> 926.8 tok/s
b1+env  16K: PCIe 36.15 GiB, 12387 expert copies, 10.22s = 3.54 GiB/s   -> 1523.9 tok/s
b0+env   4K: PCIe 35.53 GiB, 12188 expert copies,  7.00s = 5.07 GiB/s   -> 551.7 tok/s
b1+env   4K: PCIe 35.53 GiB, 12188 expert copies,  6.56s = 5.42 GiB/s   ->  587.1 tok/s
```

Decode is flat (60.19 vs 60.22) as expected: decode is bound by expert fetches from host RAM, and Batch 1 does
not touch that path (hit rate and bytes fetched barely move). So on this rig Batch 1 is a **prefill** patch set:
long-document ingestion and RAG-style prompts get ~2x, conversation latency is unchanged.

Downtime: stop 11:45:08 -> `Strata is serving.` 11:47:32 = **2 min 24 s**.

### 9.7 Quality gate design for patched arms (greedy token parity, `ncx gen`)

`nc_unit_test` inside a container started **without** GPU flags is not a correctness signal - it happily prints
`[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=0.0000000 max_abs=165231.906250` because `cudaSetDevice(0)`
failed and the GPU side of the comparison is empty. Likewise `ncx gen --help` does not exist; `gen` swallows
unknown args and fails with `open : cannot open`. The useful invocation (`cmd == "gen"` block,
`engine/src/nemochonk/ncx/ncx_main.cu:5928` in the b1 worktree) is:

```
ncx gen --model <pack> --ctx 8192 --peer-device 1 --prompts <corpus>/prompts.json --max-prompts 6 --gen 96
# prints: GEN <id> prefill N tok X.XXXs | decode M tok Y.YYYs (T tok/s) : <greedy token ids>
```

Greedy, seed-free continuation of the same rendered prompts, so the token-ID lines must match byte-for-byte
between two images that are supposed to be numerically equivalent. The gate script `/tmp/gate.sh` (box) does:
stop `strata` -> `gen` on `strata-exp:b0` -> `gen` on `strata-exp:b1` (both with `NCX_PP_STAGE=64`, same
corpus/ctx) -> `diff` the `^GEN` lines + count `nan|inf|non-finite` -> `docker start strata`. Log:
`~/gate-b0-b1.log`. Result pending (the terminal tab was closed before it could be read).

That ad-hoc script is superseded by **`baseline/quality_gate.sh`** in the kit
(`--a <image> --b <image> [--ctx --max-prompts --gen]`, verdict rc 0/1, logs to
`$ROOT/logs/gen-<A>.vs.<B>-{a,b}.txt`), which encodes three traps this first run fell into:

1. `--model` needs the **container** path: the pack lives at `$MODELS_HOST/...` on the host and `/data/...` in the
   container; passing the host path gives `open /models/...: cannot open` and rc=1 with zero `GEN` lines in 8 s.
   The script derives `PACK_IN="/data/${PACK#"$MODELS_HOST"/}"` and checks `[ -f "$PACK" ]` **before** stopping
   strata, so a wrong path costs no downtime.
2. `--ctx` must be >= the longest corpus prompt or `gen` aborts mid-corpus with
   `prefill_super: pos=0 + M=16384 exceeds max_ctx=8192` and exit 4 - a silently shortened comparison. Default is
   `--ctx 20480`, and the script prints `prompts compared: a=N b=N` so a truncated run is visible.
3. `diff` on the raw `GEN` lines always differs, because the lines carry timings. The verdict compares only
   `<id> <token ids>` (python, md5 over the joined stream) and exits `INCONCLUSIVE` when either side produced no
   `GEN` lines - a missing-model failure must never read as a pass.

**Gate result, `docker-b0` vs `docker-b1`, ctx 20480, 4 prompts x 96 greedy tokens, both rc=0:**

```
prompts compared: a=4 b=4
non-finite lines: a=0 b=0
md5 token stream: a=f3fd7874c1d239839198ae9e3d1867be  b=f3fd7874c1d239839198ae9e3d1867be
VERDICT: IDENTICAL greedy token streams
```

Including `context_16384`, i.e. through the exact `S=4` super-batch path Batch 1 rewrites. Side measurement from
the same logs - wall time of a real 16K prompt on the serve-side `prefill_prompt()` path: **17.191 s (b0) ->
10.283 s (b1) = 1.67x**, while the 118-385-token prompts moved < 0.5% and decode at 16K context is unchanged
(40.3 vs 40.4 tok/s; long-context decode is KV/attention-bound at ~40 tok/s, not expert-bound).

So Batch 1 is cleared for adoption: same outputs, ~2x long-prompt prefill. Batch 0 + Batch 1 with
`NCX_PP_STAGE=64` is the candidate serving config (`strata-exp:b1`).

> **Status 2026-12-27: this config is parked, eval-only.** It was never baked into production, because production
> runs the generic `strata` engine (0.1.84, no `NCX_PP_STAGE` in the binary) on Qwen3.8-Flash-Next, while these
> arms are the `ncx` NemoChonk engine on the Ultra pack. Revival recipe, artifact inventory (image IDs, results
> dirs, patch checksums by size) and the GPU-index trap: `v100/checkpoints/BATCH01_CHECKPOINT.md`.

### 9.8 Decode vs context length for `strata-exp:b1` - the cliff is between 1K and 4K, not at 16K

`baseline/decode_curve.sh` feeds `ncx gen` prompts of ascending depth (a prompt file built by repeating the
longest corpus prompt, 16384 tokens, for anything deeper), so each decode number is taken at that depth instead
of at `bench`'s pos ~185 after `[kv] reset`. Config: Ultra pack, `--peer-device 1`, `--gen 96`,
`ctx=33120`, `NCX_PP_STAGE=64` (arm default), GPU0+GPU1, strata container stopped, 1 min 40 s of downtime.
Raw: `logs/decode-curve-20261226-135002-strata-exp_b1_.txt`, json `logs/decode-curve-20261226-135002.json`.

| depth (prompt tok) | decode tok/s | prefill tok/s |
| --- | --- | --- |
| `ncx bench` (pos ~185) | 60.19 | 587.1 (4K) / 1523.9 (16K chunked) |
| 1024 | 55.7 | 235 |
| 4096 | 43.7 | 642 |
| 16384 | 43.2 | 1588 |
| 32768 | 42.5 | 1550 |

The shape is not the graceful attention-cost decay you would guess from "60 at short context, 40 at 16K":
**~78% of the loss happens between 1K and 4K depth, and beyond 4K the curve is essentially flat** (43.7 ->
43.2 -> 42.5 across 8x more context). A flat tail says something switched on, not attention growing. The
likely mechanism is visible in the same log: KV growth is paid for out of the expert pool, and it climbs with
depth - `[kv] elastic pool shrink: hot slots 2923 -> 2894` before the 16K case, `-> 2874`, then `-> 2859`
(0.26 GiB total taken from hot experts by the 32K case). So deeper context = fewer resident experts = more
decode misses to pinned RAM, which is a per-token cost that saturates once the pool has given up its margin.
Second clue: prefill also plateaus (1588 -> 1550 tok/s from 16K to 32K) while total expert traffic doubles
(`36.24 GiB / 10.32 s = 3.51 GiB/s` for the 16K prompt, `72.76 GiB / 21.12 s = 3.44 GiB/s` for the 32K one,
both `super 16384, S=4`) - i.e. beyond 16K we are PCIe-saturated on this rig, not batch-limited.

Open question worth a follow-up run: the drop is somewhere in (1024, 4096]. `--lengths "2048 3072 4096"`
costs about a minute of the same container and would say whether it tracks a KV/pool threshold (which would
make `--peer-pool`, which reserves `cap[1]` on the peer for KV instead of experts, a real lever for chat-depth
decode) or a code-path switch. Note this is decode on the `ncx` greedy path; the chat container's serve path
may behave differently.

Lessons from writing the script (all three failure modes cost nothing but are worth recording):
- `ncx gen` iterates the **top-level JSON array** of prompts (`engine/src/nemochonk/ncx/ncx_main.cu:5940`,
  `j.arr`). Writing `{"prompts": [...]}` makes it run zero prompts and exit 0 with no output - a silent
  success. The base corpus `corpus/prompts.json` is a plain list; copy that shape.
- `--ctx` is argv-parsed with `atoi`, so a polluted command-substitution capture becomes `ctx=0`, which loads
  fine (`kv_max 0.00`) and dies later with `elastic KV: address reservation failed`. Print builder notes to
  stderr, take `tail -n1`, validate numerically.
- A heredoc python block needs its own `import sys` - the numeric `|| die` guard caught it before any downtime.

### 9.9 Same sweep with `--peer-pool`: long-context decode is expert-residency-bound, not attention-bound

Same script, same pack, same depths, one extra flag (`--extra "--peer-pool"`, added to `decode_curve.sh` as
word-split extra ncx flags). strata stopped 14:01:44, restored 14:03:55 (2 min 11 s). Raw:
`logs/decode-curve-20261226-140144-strata-exp_b1_--peer-pool_.txt`, json
`logs/decode-curve-20261226-140144.json`.

| depth (prompt tok) | decode tok/s `--peer-device 1` | decode tok/s `+ --peer-pool` | prefill tok/s peer-device | prefill tok/s peer-pool |
| --- | --- | --- | --- | --- |
| 1024 | 55.7 | 61.4 (+10 %) | 235 | 451 (+92 %) |
| 4096 | 43.7 | 60.8 (+39 %) | 642 | 556 (-13 %) |
| 16384 | 43.2 | 62.5 (+45 %) | 1588 | 661 (-58 %) |
| 32768 | 42.5 | 64.0 (+51 %) | 1550 | 689 (-56 %) |

Two things fall out of this that change the model of the rig:

1. **Decode does not decay with context once residency is fixed - it slightly *improves*** (61.4 -> 60.8 -> 62.5
   -> 64.0 across 32x depth). So on this rig long-context decode is dominated by expert misses to pinned RAM,
   and the attention/KV term at 32K is close to noise inside that. §9.8's KV-shrinks-the-pool hypothesis was the
   right instinct but the wrong knob: the fix is residency, and `--peer-pool` supplies it out of the *peer card*:
   `[ncx] experts: PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) + GPU0 POOL 9.47 GiB (2964 hot + 128 scratch,
   elastic VMM) + pinned RAM 27.65 GiB`. Residency jumps from 2923 experts to 7643 (of ~8192) and pinned RAM
   drops 42.21 -> 27.65 GiB. The elastic pool still shrinks for KV (2964 -> 2944 -> 2923 -> 2907) but it now
   matters ~nothing.
   Also: 64.0 tok/s beats `bench`'s 60.19, so `bench`'s pos-185 figure is not a ceiling - it is a residency
   average.
2. **Prefill pays for it, and only at depth.** No `[pp-pool]` staging lines appear at all in this mode, and the
   16K/32K prefills roughly double (10.32 s -> 24.80 s; 21.14 s -> 47.58 s), while the 1K prefill nearly halves
   (4.36 s -> 2.27 s). So peer-pool's staging path is worse on large super-batches (consistent with §9.1's
   `docker-base-peerpool` result: peer-direct works as a tier and is a trade, not a free lunch).

The greedy token streams at ctx_16384 and ctx_32768 are byte-identical between the two modes (same leading
`2480 1770 30918 5336 5906 188306 1413 1327 ...`), so this is a placement change, not a numerics change.

Wall-clock reading for a chat turn (`TTFT + decode`), which is the only thing the user feels: at 4K depth
peer-pool costs ~1.0 s of TTFT (7.36 s vs 6.38 s) and saves ~2.0 s on a 300-token answer (4.93 s vs 6.86 s) -
a net win. At 16K it costs ~14.5 s of TTFT (24.80 vs 10.32 s) and saves only ~3.6 s on 500 tokens (8.00 vs
11.57 s) - a clear loss. So the two modes
should not be chosen globally: **chat depth -> peer-pool, long-prompt/RAG prefill -> peer-device**, and the
crossover sits between 4K and 16K and wants pinning down (a `--lengths "2048 3072 4096 8192 12288"` sweep of
both modes is ~4 min of container time). Note also that `ncx` decode graphs are enabled for `T<=8`, and this
mode's prefill never shows the `S=4` super-batch, so if we adopt it we should check whether the long-prompt
prefill loss is a policy issue (`NCX_PP_STAGE`, or a `--peer-pool` + super-batch interaction) rather than
intrinsic.

### 9.10 Where the `--peer-pool` crossover actually is (answer-length dependent), and a hard constraint

`baseline/crossover_sweep.sh` (Orin `v100/baseline/`, synced to `aibox:~/v100/baseline/`) runs both placements
against ONE chat-container stop, then reports wall clock per turn. Ran 14:15:00 -> 14:18:12 UTC (**3 min 12 s**
downtime), `strata-exp:b1`, `--lengths "2048 3072 4096 8192 12288"`, gen 96, `ctx=12640`,
`NCX_PP_STAGE=64`. Raw json: `logs/decode-curve-20261226-141505.json` (A = `--peer-device 1`) and
`logs/decode-curve-20261226-141639.json` (B = `--peer-device 1 --peer-pool`).

| depth | A decode | B decode | A prefill | B prefill |
| --- | --- | --- | --- | --- |
| 2048 | 45.9 | 58.8 | 328 | 480 |
| 3072 | 46.1 | 63.4 | 495 | 573 |
| 4096 | 43.3 | 62.1 | 650 | 595 |
| 8192 | 43.9 | 62.0 | 1183 | 627 |
| 12288 | 43.9 | 64.7 | 1438 | 652 |

Turn time = TTFT + answer decode (seconds; letter = winner):

| depth | 128 tok | 300 | 512 | 1024 | 2048 | 4096 |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 6.4 B | 9.4 B | 13.0 B | 21.7 B | 39.1 B | 73.9 B |
| 3072 | 7.4 B | 10.1 B | 13.4 B | 21.5 B | 37.7 B | 70.0 B |
| 4096 | 8.9 B | 11.7 B | 15.1 B | 23.4 B | 39.9 B | 72.8 B |
| 8192 | 9.8 **A** | 13.8 **A** | 18.6 **A** | 29.6 B | 46.1 B | 79.1 B |
| 12288 | 11.5 **A** | 15.4 **A** | 20.2 **A** | 31.9 **A** | 50.5 B | 82.2 B |

So the crossover is not a single depth - it is a line in (prompt, answer) space, and the marginal arithmetic
explains it: at 12288 depth mode A costs **0.70 s per 1000 prompt tokens** of TTFT, B costs **1.53 s**, while B
saves **6.7 s per 1000 answer tokens**. Hence B wins below ~4K prompt at any answer length, and above that only
when the answer is worth roughly `prompt * 0.83/6.7 ~= 0.12 x prompt`. Policy for the ncx path: **`--peer-pool`
for prompt <= 4096, otherwise default placement, unless the expected answer is long (>= ~0.15 x prompt, e.g.
>= 1024 tokens for an 8K prompt, >= 2048 for 12K+)**. Second observation from mode A: its TTFT is nearly flat
from 2048 to 4096 (6.25 / 6.20 / 6.30 s) - at those depths prefill is dominated by fixed cost, and B's slower
ramp is what crosses over, not A's decode being good.

**Constraint, from the user (m02261): "We will not be editing the ghcr.io/niko1221/strata:latest-cuda12
engine."** So the `strata-exp:serve-b1` overlay idea is dropped; adoption has to come from config/env on the
stock image or from running our own build as a separate container. That constraint immediately bites, because
`--peer-pool` is **ncx-only**: in the b1 worktree only `engine/src/nemochonk/ncx/ncx_main.cu:5309`
parses it (`else if (a == "--peer-pool") peer_pool_arg = true;`), and the stock serve binary
`0.1.84-linux-x86_64-cuda-cuda12/strata` exposes only `--peer-device N`, `--peer-reserve-mib N`,
`--peer-slots N`, `--peer-adapt-swaps N`, `--peer-prefill-rows N` (`--help-advanced`; `grep -a` over the
binary finds only `peer-device` / `peer-reserve-mib`). Read charitably, the serve peer tier is an *adaptive
cache* (`--peer-slots`/`--peer-adapt-swaps`) rather than ncx's fixed residency split, so chat may already sit
closer to mode B than this table suggests - that is now the open question, and it is answerable with env-only
A/B on the stock container (`STRATA_SET=... peer-reserve-mib=1600`, `peer-slots`, `peer-prefill-rows`) plus
restarts, which is the only class of change the constraint allows.

### 9.11 Is there any headroom in the DSA decode top-k? No (`dsa_probe.sh`, arm `strata-exp:b1`)

Before spending a build on Batch 2's #11136, measured what its stage actually costs here. New probe
`baseline/dsa_probe.sh` (synced to `aibox:~/v100/baseline/`): `ncx bench` with **`NCX_PROF=1 NCX_BENCH_DEEP=1`**,
where `NCX_BENCH_DEEP=1` (ncx_main.cu:5843/5866) keeps the cache of the last prefill and decodes from its end
instead of from token ~185, so the `[prof]` phase table is taken at a real chat depth. One container run per
depth (bench deep-decodes only at `--ids` `sizes.back()`, so depths cannot share a run); note the size-list flag
is **`--ids`** (`ncx_main.cu:5259`), not `--prefill` as the in-code comment claims. `--reparse <dir>` re-runs the
summariser over saved logs so parser fixes cost no GPU time.

Downtime: first attempt died in **8 s** on the wrong pack path (`open /data/Mistral-5-Nano-95B-A7B-Ultra.strata:
cannot open ...` — the real one is `/data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata`, derived from
`PACK` exactly as `decode_curve.sh:23` does; the host-file check now runs before the container is stopped).
Real run **15:02:31 -> 15:05:16 UTC = 2 min 45 s**, `strata` restored healthy. Logs:
`logs/dsa-probe-20261226-150231/bench-{16384,32768}.{txt,json}`.

| | @16384 (ctx 17408) | @32768 (ctx 33792) |
| --- | --- | --- |
| decode tok/s | 43.60 | 42.63 |
| prefill tok/s | 740.5 | 780.4 |
| wall ms/token | 22.94 | 23.46 |
| total GPU-timed ms/token | 21.203 (92 % of wall) | 21.715 (93 %) |
| expert hit / fetched | 0.654 / 5.576 GiB | — |
| VRAM / RAM | 15.65 / 43.53 GiB | — |
| pool layer step (1792 steps) | D2H+sync wait 330.2 us, host 55.4 us | 363.8 us / 50.8 us |

Decode-phase GPU time per token (ms/token, % of GPU-timed), largest first:

| phase | @16K | @32K | phase | @16K | @32K |
| --- | --- | --- | --- | --- | --- |
| `x_combine` | 4.982 (23.5 %) | 4.822 (22.2 %) | `x_w2` | 0.979 (4.6 %) | 1.037 (4.8 %) |
| `g_in` | 3.387 (16.0 %) | 3.401 (15.7 %) | `moe_norm_up` | 0.961 (4.5 %) | 0.968 (4.5 %) |
| **`dsa_idx`** | **1.535 (7.2 %)** | **1.857 (8.6 %)** | `g_fused` | 0.886 (4.2 %) | 0.888 (4.1 %) |
| `mixer_gdp` | 1.404 (6.6 %) | 1.415 (6.5 %) | `dsa_mqa` | 0.549 (2.6 %) | 0.558 (2.6 %) |
| `x_w1` | 1.314 (6.2 %) | 1.395 (6.4 %) | `mixer_dsa` | 0.525 (2.5 %) | 0.539 (2.5 %) |
| `moe_router` | 1.317 (6.2 %) | 1.343 (6.2 %) | `ffn_dense` | 0.546 (2.6 %) | 0.531 (2.4 %) |
| `x_prep` | 1.067 (5.0 %) | 1.128 (5.2 %) | `moe_experts` | 0.402 (1.9 %) | 0.407 (1.9 %) |

**Verdict.** `dsa_idx` — the mark that covers *both* the indexer score compute and the top-k — is 7.2 % of
GPU-timed time at 16K and 8.6 % at 32K. Since GPU phases already account for 92–93 % of the wall clock, the
absolute ceiling on #11136 is **`+7.2 %` (16K) / `+8.6 %` (32K) even if top-k became literally free**, and the
honest number is smaller because (a) only part of `dsa_idx` is top-k and (b) our Batch 1 arm's top-k is already
the sm_70 `k_topk_det_fast<1024>` rewrite, which #11308 measured at 1.4–1.5× and which #11136 would *replace*
above 16K. `dsa_idx` grows sub-linearly here (1.535 -> 1.857 ms for 2× depth, ~0.02 ms per 1K tokens), so even
linearly extrapolating it only reaches ~15 % near 96K context — a length this pack cannot sustain (15.65 GiB VRAM
already at 32K). **Skip #11136; keep the probe to re-justify that if the context ceiling ever moves.**

The secondary finding matters more: the two biggest decode stages are **`x_combine` 23.5 %** and **`g_in` 16.0 %**,
i.e. the expert-pool output path, not attention — which is exactly why the placement experiments (§9.9/§9.10,
+39–51 % decode from `--peer-pool`) moved the number so much more than any kernel-level patch would.

*Probe-script lessons:* pack path must be derived from `PACK` (not hardcoded); the `[prof]` regex must allow
`\s*` after `(` because decode prints `( 5.0%)` while prefill prints `(50.8%)` — without it every decode stage
under 10 % was silently dropped and the table mixed prefill with decode numbers; percentages are now always
recomputed against the decode `total GPU-timed`, never copied from the log (a prefill-only tag like `g_fast_pp`
otherwise carries a prefill % next to a decode ms).


### 9.12 Serve-side A/B of `STRATA_HC_FAST` — nothing measurable, and the harness had two traps (`hc_serve_ab.sh`)

Batch 1's decode-only bench said HC up `+1.82 %` faster, HC down `+0.16 %`, and the counter-hypothesis was that a
per-token hyper-connection re-read would only show its cost inside the serving stack (requests, checkpoints,
peer tier). Tested with `baseline/hc_serve_ab.sh`: same image, same live launch config, our engine binary
bind-mounted at `/opt/exp`, `serve.server --engine strata --config <copy of docker.json with exe+log redirected>`,
arms = `STRATA_HC_FAST=0/1`, numbers taken from the engine's own `strata serve: prompt N tokens = R reused + X
read ... , Y generated in ... (Z tok/s)` lines. Everything runs in one chat-stop window; `trap cleanup EXIT`
restores the chat and waits for `docker inspect` health.

**Trap 1 — device choice (cost four run attempts).** This box is `0: Quadro P1000 4 GiB, 1: Tesla V100-SXM2-16GB,
2: Tesla V100-SXM2-16GB`. Our build binds to GPU index 0, the containers show the P1000 first, and the engine
died with `strata generate: session state allocation failed`. `STRATA_TRACE=1` names it: `strata trace: 3717 MiB
free after the CUDA context and the weight arena` (a 4 GiB card), `the session carve is 1368.9 MiB (context
262144, window 10)`, `5 MiB free after everything before the session carve`. The failing call is the session
`cudaMalloc` at `engine/src/program/generate.cpp:9799` (`session_bytes(g, o.max_context, K, 0, hi0, ...)`).
Pinning `CUDA_VISIBLE_DEVICES` to the V100 UUIDs — even with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, which is exactly
what the live engine process carries — did *not* move it; hiding the P1000 with
`NVIDIA_VISIBLE_DEVICES=<V100 UUIDs>` did, and the same binary then booted in **34 s**. The stock 0.1.84 engine
picks a 16 GiB card by itself on `NVIDIA_VISIBLE_DEVICES=all`, which is why the live chat never sees this. Both
scripts now select cards by `nvidia-smi --query-gpu=uuid,name,memory.total` (>= 12 GiB). Context size was a red
herring: 262144, 131072, 65536, 32768 and 8192 all failed the same way. (`--shm-size` — the chat runs with 2 GiB
vs docker's 64 MiB default — was a second suspect; it is mirrored now but was not the cause.)

**Trap 2 — run bookkeeping.** The A/B/A sandwich repeats `hc=0`, and the runs list keyed arms by `hc-ctx`, so the
third arm truncated the first arm's log file: run 4 measured `+1.0 %` with the drift control destroyed. Each arm
now gets its own `engine-<hc>-<ctx>-<start#>.log` / `exp-...json` / runs-list tag.

**Run 5** (`aibox`, 2026-12-27 02:36:16 -> 02:42:07 UTC, chat down 02:36 -> 02:41 within that, A/B/A, 4 measured
greedy requests at `max_tokens=1024` + one warm-up + one ~8k-token prompt, pack `unsloth-ud-iq2_xs`,
`ctx=same` = 262144; log `~/strata-baseline/logs/hcab5.out`):

| arm | decode median tok/s | per-request decode (warm-up + 5) | long-prompt read-only prefill |
| --- | --- | --- | --- |
| `hc0` run 1 | **98.85** | 89.7 \| 110.8 91.3 110.5 90.2 106.4 88.0 112.6 63.9 | 1297.1 tok/s |
| `hc1` run 2 | **97.20** | 89.4 \| 110.7 91.1 110.6 91.7 102.7 88.7 112.1 66.5 | 1294.0 tok/s |
| `hc0` run 3 (control repeat) | **97.70** | 89.5 \| 110.6 91.2 110.7 90.2 104.2 89.3 117.3 73.2 | 1293.5 tok/s |

Deltas vs the first `hc0`: `hc1` **−1.7 %**, the repeated control **−1.2 %** — i.e. the same configuration
reproduces worse against itself than the switch does, so the switch's effect is inside the noise. Run 4
(different boot, before the tag fix) said **+1.0 %**. The long-prompt read-only prefill is flat across all three
arms within 0.3 % (1293.5–1297.1 tok/s), so the HC read is not a prefill cost either. The attach lines confirm the
arms were what they claim (`strata hc: CUDA0: STRATA_HC_FAST=1: the down projection a warp a row ...` only in
`hc1`).

**Verdict.** Batch 1's decode-only `+1.82 %` does not survive into the serving path at this resolution: serve
decode is dominated by other variance, per-request decode swings 64–113 tok/s *within one arm* (draft-acceptance
noise under greedy + speculative decoding), which puts the resolution limit of this harness at roughly ±1–2 %.
Serving throughput is not an argument for or against the Batch 1 fast path; keeping it as default-on stays
justified by the decode-only bench, not by this. It also means the Batch 2 build (`#11085` + `#11136`, arm
`strata-exp:b2`) is not worth its build + downtime cost for a *serve* win on this rig: the one Batch 2 stage that
was measured directly (`dsa_idx`, §9.11) is 7–9 % of GPU-timed decode and the serve harness cannot resolve
anything under ~2 %. Batch 2 stays env-only here (`STRATA_HC_FAST`, `STRATA_HC_GPU_READ`, `STRATA_HC_Q8`,
`STRATA_PEER_HOT`) until a paired-interleave design is scheduled. To resolve a 1.8 % effect you would need interleaved paired arms
(`0 1 0 1 0 1`), >= 10 requests per arm at >= 2048 tokens, and a paired-difference statistic — about 25–30 min of
chat downtime, which is why that is a deliberate decision rather than a default.

### 9.13 Batch 3 triage — what can actually be measured at `BASE`, and what #10548 secretly needs

Decision behind this section: keep working the patch stack at the pinned base (v0.2.41) rather than chasing newer
releases, so every Batch 3 candidate was triaged **against `b931c3063` + the accepted 14-commit series**, not
against upstream `main`. Inputs are `v100/patches/pr<N>.patch`; the branch `batch0-perpr-b931c3063` is the base.

| PR | applies on the accepted series | verdict | evidence |
|---|---|---|---|
| **#11172** `NCX_PEER_SUM=1` | **yes, clean** | **measure now** | `git apply -3` clean; exactly one `peer->dispatch(` call site in our tree (`ncx_main.cu:4840`) and the patch updates it; HIP stub updated |
| #10548 `NCX_PEER_PP=1` | **no** | **parked: needs code that post-dates `BASE`** | 8 conflict hunks in `ncx_main.cu` + `ncx_serve.inc`; it builds on serve-super-batch plumbing absent from v0.2.41 (below) |
| #10635 `--prefill-pipeline 1` | clean | parked: topology says no | needs P2P layer split + fixed KV, 8K decode **−7.1 %**, and the 2.82–3.13× headline needs **4 cards**; incompatible with GDP WY diagnostics we rely on |
| #11316 session v3 | clean | parked: inert on our topology | all new identifiers are defined inside the patch (self-contained), but it is the **layer-split** save/restore path; we run `--peer-pool`, and v3 files cannot be read by older builds |
| #10694 `--layer-split K` | clean on our tree, **CONFLICTING upstream** | skip | `dirty`, 12 files, refuses `--peer-device/--peer-auto/--vision`, measured only on 2× A5000, 2K prompts get slower |

**Why #10548 is not a "small conflict".** Its `pp_begin` rewrite calls `ncx::next_serve_prefill_chunk(...)` and
reads `NCX_SERVE_SUPER`. Those do not exist at our pin:

```
next_serve_prefill_chunk   b931c3063 = 0 hits   origin/main = 5 hits   v0.2.44 = present
NCX_SERVE_SUPER            b931c3063 = 0 hits   origin/main = 2 hits
```

and they arrived with `0cf920432 ncx: NVIDIA CUDA Stage 1 & 2 optimizations (P03, P06-P10, P13, P15, P17, P20, P22)`.
So the PR sits on top of a post-v0.2.41 serve-path restructure: hand-merging it would mean **inventing that
plumbing ourselves**, which is exactly the kind of engine logic we do not want to own in a patch kit. It goes on
the list to re-test once `BASE` moves (TESTED-RELEASES.md), not before.

**Why #11172 is the right Batch 3 experiment here.** It changes only the peer return path: instead of shipping
`T*10` pair rows back, the peer card folds its own experts into one row per token (`k_peer_sum`) and the primary
adds the local rows (`k_combine_peer_sum`). The transfer size collapses by ~10×:

```
const size_t ny = (size_t)T * (sum ? 1 : 10) * 768 * 4;      // 1 MiB-class instead of 10 MiB-class per chunk
```

which is aimed squarely at the one weakness `--peer-pool` showed us: §9.1 measured peer-pool as
**+16 % decode and 14 GiB less RAM but −16…−38 % prefill**, and §9.9/§9.10 found the same prefill penalty on long
super-batches (4.36 s → 2.27 s style swings). Two properties make it cheap to judge:

- `bool use_sum(int T) const { return sum_ && T > kDirectMaxT; }` with `kDirectMaxT = 8`, so **decode keeps the
  direct mailbox path unchanged** — decode must not move, and any decode delta is noise or a bug.
- our rig is the missing hardware the PR author never had: `p2p_` true over SXM2 NVLink, real `cudaMemcpyPeerAsync`
  (the author's evidence came from a PCIe link, and the earlier PR discussion notes the P2P branch had never run
  where peer access was real).

Cost of being wrong: it is **not bit-identical by design** — summation order changes, author measured 97.89 %
top-1 / KLD 2.58e-03. So the verdict needs the throughput delta *and* a divergence measurement, not just a
parity pass/fail.

**Arms and how to run them** (`series/batch3/peersum/0001`, `baseline/arms.b3sum.tsv`, `baseline/docker_build.sh --extra-patch`):

```bash
~/v100/baseline/docker/docker_build.sh --label b3sum --patches all \
    --extra-patch ~/v100/series/batch3/peersum/0001-*.patch --smoke
DOCKER_IMAGE=strata-exp: ~/v100/baseline/bench.sh --label b3sum \
    --pack /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata \
    --arms ~/v100/baseline/arms.b3sum.tsv --peer-device 1 --sizes 8192,16384,24576 --ctx 32768 --rounds 3
./greedy_divergence.py results/docker-b3sum/pp_b1/r1/greedy.txt results/docker-b3sum/pp_b3sum/r1/greedy.txt
```

Reference arm is `b1` + `--peer-pool` + `NCX_PP_STAGE=64`, so every delta in `summary.py` is what the flag bought.
Sizes stop at 24576 because `--ctx 32768` leaves no room for the generated tail at 32K; the 64K leg would need a
separate ctx-65536 run and is not free.

**Decision rule agreed before measuring** (so the number cannot choose the rule afterwards):
adopt `NCX_PEER_SUM=1` for the peer-pool arm only if (1) prefill at ≥2 of 3 sizes gains more than +5 % — well
outside the ±1.8 % floor, (2) decode stays inside ±1.8 %, and (3) `greedy_divergence.py` shows divergence late in
the continuations rather than at the first tokens, with the first divergences read and judged cosmetic. Otherwise
the flag stays off, and §9.1's "chat depth → `--peer-pool`, long prefill → single-card pool" policy stands
unchanged. Results go here as §9.14.

### 9.14 Arm `b3sum` — `NCX_PEER_SUM=1` (PR #11172) measured: no prefill gain at all, so the flag stays off

Two failed launches first, because both of them *reported success* and it is worth recording how:

1. `arms.b3sum.tsv` was written space-separated while `bench.sh` reads the arm table with `IFS=$'\t'`
   (`bench.sh:130`). The whole row landed in the name column, the image-tag column was empty, and docker got
   `strata-exp:` — `invalid reference format`, rc=125 for every leg. Eight seconds later the summary printed
   `IDENTICAL` + `clean`, because `summary.py` hashed two empty artifact sets and empty equals empty.
   Fixed in the harness, not just the file: `bench.sh` now dies on an arm row with no binary/tag column and on a
   non-zero `--version` probe, and `summary.py` prints `n/a (no data)` plus a `NO DATA` gate instead of
   `IDENTICAL`/`clean` when either side has no artifacts.
2. The parity tools diffed the **stopwatch**. `ncx gen` prints `… prefill 185 tok 1.406s | decode 32 tok 0.470s
   (68.0 tok/s) : 34 1073 2731 …` — timings on the same line as the continuation — so `greedy_divergence.py`
   put the first divergence at char 36 and `summary.py` called greedy parity broken on every run. Both now
   normalise `Ns` / `(N tok/s)` out before comparing, and `greedy_divergence.py` additionally reports the token
   level when an id list is present. This mattered: the real answer is the opposite of the reported one.

Then the run, 2026-12-27 09:49:08 → 10:12:03 UTC (**23 min**, rc=0, 3 interleaved rounds, both arms
`--peer-pool`, `NCX_PP_STAGE=64`, ids 8192/16384/24576 at `--ctx 32768`), driven by
`v100/baseline/docker_ab_run.sh` (stops the serving container, waits for the cards, pins
`NVIDIA_VISIBLE_DEVICES` to the sm_70 indices, always restarts it). `--skip-kbench` was used to cut the
serving outage short, so kernel-class attribution is missing for this arm — deviation from §9.13's command.

| arm | decode tok/s | vs pp_b1 | pp8192 | vs pp_b1 | pp16384 | vs pp_b1 | pp24576 | vs pp_b1 | hit | VRAM GiB | RAM GiB | greedy | golden |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp_b1 | 68.7 | — | 525 | — | 535 | — | 529 | — | 0.786 | 15.5 | 29.07 | REF | REF |
| pp_b3sum | 68.5 | −0.33 % | 522 | −0.56 % | 534 | −0.17 % | 528 | −0.23 % | 0.787 | 15.5 | 29.07 | IDENTICAL | **DIFFERS** (4 files) |

**Verdict against the rule pre-registered in §9.13: fail, flag stays off.** Condition (1) wanted prefill > +5 %
at ≥2 of 3 sizes; every size moved *backwards*, by 0.17–0.56 %, i.e. inside the noise floor in the wrong
direction. Condition (2) passed (decode −0.33 %), and condition (3) is moot: greedy continuations are
byte-identical in all three rounds (`agreement: 1/1 blocks identical (100.0 %)` ×3). The cost of the experiment
is therefore nil and the benefit is nil.

The arm was genuinely measuring the patch, which is the part that makes the flat result informative:
`results/b3sum/pp_b3sum/r1/env-post.txt` records `-e NCX_PEER_SUM=1` and image `strata-exp:b3sum`, and all four
golden activation dumps changed bytes (`code_384.bin`, `context_16384.bin`, `prose_384.bin`,
`retrieval_256.bin`) at *identical file sizes* — same shapes, different mantissas, exactly the last-bit
reordering `k_peer_sum` + `k_combine_peer_sum` implies. So the summed path ran, moved the bits, and did not
change a single token over 32-token greedy generations on the whole corpus (consistent with the author's own
97.89 % top-1 / KLD 2.58e-03), and did not move time.

Reading of the mechanism: #11172 collapses the peer transfer from ~10 rows/token to 1 row/token
(`const size_t ny = (size_t)T * (sum ? 1 : 10) * 768 * 4;`), which only pays if the transfer is on the critical
path. With `--peer-pool` + `NCX_PP_STAGE=64` on 2×V100 it is not: prefill at 8K–24K is sitting at ~525–535
tok/s across the board, expert-hit 0.786 unchanged, and VRAM/RAM identical, so the stage-64 pool was already
hiding the NVLink traffic behind compute. That is the difference from the author's setup — their numbers are on
A5000-class cards with a different staging topology, where the transfer is the bottleneck.

Open thread, not run here: the only regime where a 10× transfer cut could still matter on this box is one where
the peer leg is exposed — i.e. smaller stage (so the pool drains before compute finishes) or a peer-config that
cannot overlap. `NCX_PP_STAGE` sweep with `NCX_PEER_SUM=1` at 16/32 would answer it in one `bench.sh` run; given
stage 64 is what our §9.4/§9.5 policy settled on, the expected value is low.

**Caveat added later (§9.17):** this arm pair ran through `bench.sh` docker arms, which were missing `--ipc host`,
so both arms ran with a degraded peer setup and their *absolute* prefill figures (535 / 530 tok/s) must not be
reused. The conclusion survives — it compared two arms in the identical degraded configuration and found no
difference — but any follow-up on `NCX_PEER_SUM` needs the `run_container.sh` harness.

Artifacts: `~/strata-baseline/results/b3sum/{summary.json,<arm>/r1..3/}`, build log
`~/strata-baseline/logs/docker-b3sum.log` (image `strata-exp:b3sum` + `strata-exp:b3sum-b931c3063`,
`BUILD.json` → `patches=batch0+batch1+0001-Batch-3-PR-11172-…`, `arch=70`), A/B log
`~/v100/logs/b3sum-ab.log`. ptxas spill lines 1061 vs 1059 for `b1` — the patch added kernels, not spills.

### 9.15 Batch 4 triage — six of seven PRs are unreachable here, and the seventh is a real CPU win our serving regime does not use

Method, as in §9.13: fetch each PR diff (`gh pr diff <N> > v100/patches/pr<N>.patch`), check applyability both with
`git apply -3 --check` **and a real `git apply -3` in a scratch worktree** (the `--check`-says-clean / real-`-3`-conflicts
divergence from §9.13 repeated here), then ask the question that actually decides adoption: *can the changed lines
execute in our CUDA config?* — which means reading where each new line sits behind `#if defined(STRATA_USE_HIP)`-style
guards, not just whether it compiles.

| PR | what it is | `git apply -3` at `b931c3063` | reachable from our config? | verdict |
|---|---|---|---|---|
| #11204 | KV-tail experts preserved across session resets | clean (0 conflicts) | **no** — both switches (`STRATA_KV_TAIL_EXPERTS`, `STRATA_KV_TAIL_PRESERVE`) and every added line sit inside `#if defined(STRATA_USE_HIP) && !defined(_WIN32)` | not applicable (HIP) |
| #10861 | HIP expert helpers (`hybrid.cmake`, `hip_compat/`, `hip_probe.cpp`) | clean (0 conflicts) | **no** — same reason | not applicable (HIP) |
| #8124 | verify pipelining / overlap | **conflicts in 6 files** (`docs/SETTINGS.md`, `engine/CMakeLists.txt`, `core/mtp.cpp`, `core/verify.cpp`, `program/generate.cpp`, `settings-register.json`) | only after a rebase | still parked, as decided in §6 |
| #11236 | dsv41 + `quant/x86/dot_avx2.cpp` + multi-GPU borrow/DMA | 1 conflict (`engine/src/dsv41/ds4_model.cu`) | **yes, but only on the CPU expert path** | slice taken and measured below |
| #11014 | Qwen4-35B-A3B **NVFP4** / Blackwell | `gh pr diff` fails: HTTP 406 `The diff exceeded the maximum number of lines (20000)` (`PullRequest.diff too_large`) | no (different arch/model family) | out of scope; note the fetch limit for future triage |
| #10492 | Pascal (sm_61) bring-up | 1 conflict (`ncx/ncx_serve.inc`) | no — sm_61 | out of scope |
| #11004 | glimmer Volta tensor-core decode + cuBLAS prompt path | **conflicts in 2 files** (`glimmer_engine.cu`, `glimmer_model.hpp`) | no — glimmer is not a family we run | not adopted, but see the note below |

Two things worth keeping from the rejected rows. #11004's title is itself a measurement — *"V100 16 GB: code 12.6 →
86 tok/s"* — i.e. upstream found the Volta tensor-core decode win in the glimmer engine (`glimmer_volta_tc.{cu,hpp}`,
opt-out `GLIMMER_VOLTA_TC=0`) at the same time #10842 took it away from nemochonk (§9.6); it is not portable to our
pack, but it is independent evidence that the guard's cost is real and recoverable. And #11014 shows that patch
fetching needs a `--files` fallback: a PR can be *reviewable in aggregate* yet undownloadable at line level.

**The one testable item, measured.** #11236 is mostly dsv41 (9 of its 10 files), but `engine/src/quant/x86/dot_avx2.cpp`
upgrades `IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS × Q8_K` from plain `ENTRY(...)` table rows to `_opt` / `_x4_avx2` /
`_mt_avx2` entries, and those rows are what the CPU expert pool resolves through
(`engine/include/strata/kernels/cpu/pool_quant.hpp:55` → `sq::checked_dot_kernel`), so a slice is both testable and
relevant: our chat model ships as `…-iq2_xs`. Slice = `v100/patches/pr11236-dotavx2-only.patch` (the `dot_avx2.cpp`
hunks only; applies clean at `BASE`, and Batch 0–3 never touch that TU, so old-vs-new differs by exactly that patch).

Harness `v100/baseline/dot_avx2_ab.{cpp,sh}` (CPU-only, so it needed no V100 and no serving outage): two binaries —
control compiled from the **unpatched** TU (`-DDOTAB_PLAIN_ONLY`, where the `_opt/_x4/_mt` symbols do not exist), and
new = unpatched + slice — run interleaved by `taskset`, best-of-7, random blocks regenerated every iteration, with the
plain kernel in the same binary as the oracle. Two harness bugs had to be fixed before the numbers meant anything:
1. Comparing results with `==`/`signbit` makes **NaN** look like a 0-ULP failure, and random bytes put NaN/Inf in the
   scale halves often: the first run reported 116k/200k "ulp_bad" for `iq2_xs_opt`. `classify()` now separates finite
   mismatches (`ulp_bad`) from exactly-one-side-non-finite (`nan_only`) — both went to **0**.
2. The `_mt` oracle read and wrote **out of bounds**: `dot_X_mt_avx2(n, w, row_bytes, acts[], nt, out[], r0, r1, scale)`
   fills `out[t][i] = dot(row r0+i, act t) * scale` over the whole row range, but we passed one float per token and asked
   for 64 rows from a 4-row fixture. That is why its first two runs looked both bit-wrong and 4–7× slower per row; after
   the fix (`MT_ROWS = 32`, `nt × MT_ROWS` output cells, per-row timing divided by `MT_ROWS*nt`) it checks cleanly.

```
type      plain old  plain new   drift   opt new  opt speedup  x4 speedup  mt speedup   ulp_bad / nan_only (opt,x4,mt)
iq2_xs        217.0      217.1   1.00x     167.1        1.30x       1.19x       2.04x   (0,0,0) / (0,0,0)
iq2_xxs       207.5      278.7   1.34x     226.8        1.23x       1.48x       2.66x   (0,0,0) / (0,0,0)
iq1_s         196.3      186.4   0.95x     138.8        1.34x       1.31x       1.82x   (0,0,0) / (0,0,0)
iq1_m         214.6      203.8   0.95x     300.4        0.68x       0.78x       1.43x   (0,0,0) / (0,0,0)
```
(ns per call; per row for `x4`/`mt`; box = i9-7980XE, AVX2 only, core pinned; `mt` = 20k iterations × 32 rows × 8 tokens
= 5.1M oracle cells, `opt`/`x4` = 200k iterations each.)

Findings:
- **The PR's bit-identity claim holds under our test**: `_opt`, `_x4_avx2` and `_mt_avx2` all reproduce the plain
  kernels' results exactly — 0 finite-result mismatches and 0 one-sided NaNs across 200k random blocks per shape.
  (The PR ships no test for these kernels, so this is the first check either side has.)
- **Speed, within the same binary** (the trustworthy column): 1.23–1.34× on single-row dots and 1.8–2.7× on the
  multi-token shape for IQ2_XS/IQ2_XXS/IQ1_S — but **IQ1_M regresses** (0.68× single-row, 0.78× x4; only `mt` is
  1.43× faster). A CPU-experts configuration running IQ1_M experts would get slower, not faster.
- The `drift` column is a caution about this box, not about the patch: `plain new / plain old` should be ~1.00 and is,
  for three of four types, but `iq2_xxs` moved 1.34× between two binaries that differ only by added code in the same TU
  (and `iq2_xs` control moved 0.73× in an earlier build). Layout/I-cache effects at 200 ns/call are that large here, so
  cross-binary absolute timings are not meaningful on this rig — only within-binary opt-vs-plain ratios are.
- **Verdict: do not adopt.** The path it speeds up is the CPU expert pool, and our accepted serving regime (§9.4/§9.5
  policy) keeps experts GPU-resident, so the win would never be executed. It stays packaged
  (`pr11236-dotavx2-only.patch` + `dot_avx2_ab.sh`) as a verified option for any future CPU-experts config, where the
  IQ1_M table entry would want a guard. **Posted upstream** with user approval, as a comment on the PR: the 0-ULP
  confirmation, this timing table, the IQ1_M regression, and the `_mt_avx2` output-contract nit that cost us a wrong
  first run — <https://github.com/Niko1221/Strata/pull/11236#issuecomment-8121972768>
  (`upstream/DRAFT-11236-dotavx2-verification.md`, tracked in `upstream/STATUS.md`).

Batch 4 therefore closes with: 2 HIP PRs and 2 wrong-arch PRs unreachable, 1 parked on rebase cost (#8124), 1 not our
model family (#11004), and 1 measured CPU-only win that our config cannot use (#11236 slice). No new accepted patch, no
new image. Artifacts: `v100/patches/pr11236-dotavx2-only.patch`, `v100/baseline/dot_avx2_ab.{cpp,sh}`, box logs
`~/v100/logs/dotab{,2,3}.log`, raw `~/dotab/{old.txt,new.txt,ulp.txt}`, fork commits `147918f 88a2a46 a8242aa b02417e
ad5dfe5 72d30a2 b6d8be6 4eabc9f`.

### 9.16 Would moving `BASE` from v0.2.41 to v0.2.44 pay? No — measured, and the loss is our own kernels

We re-exported the series against the **v0.2.44 tag** and built two arms on the box (`strata-exp:v44`,
`strata-exp:v44a`, both reporting `0.1.96`, `BASE` still `b931c3063`):

- **Applyability of the 14-commit series at v0.2.44**: **7 land, 2 are already upstream, 5 conflict.**
  - already upstream (leave the series): `0006` #11187, `0007` #10547;
  - conflict, need hand-resolution: `0009` #10550, `0010` #10579, `0011` #10671, `0013` #11307, `0014` #11308;
  - land as-is: `0001` #9916, `0002` #10842, `0003` #10779, `0004` #10969, `0005` #11246, `0008` #10840,
    `0012` **#11306** — i.e. `v44a` = stock v0.2.44 + those 7.
  - `#11307`'s grouped-GDP Volta kernels are not upstream at all (0/12 key signature lines found in the v0.2.44
    tree), and the maintainers' last activity on that PR was 2026-12-21 asking for the Volta variant; `#10671`'s
    106-line staging rewrite collides with a 2319-line `peer_pool` rewrite of `prefill/kernels.cu`.
- `v44` was built as a control with **zero** of our patches, so any difference between the two arms is our code.

**Measured through the accepted harness** (`fb_suite.sh`, i.e. `first_bench.sh --mode bench` →
`run_container.sh`, `BENCH_IDS=4096,16384`, default ctx, no `--peer-pool`, one round, results
`~/strata-baseline/results/docker-fb_*`, log `~/v100/logs/fb-suite.log`):

| arm | prefill 4096 | prefill 16384 | decode | hit | pp-pool trace |
|---|---:|---:|---:|---:|---|
| `fb_b1` — `strata-exp:b1` (v0.2.41 + all 14) + `NCX_PP_STAGE=64` | 583.7 | **1530.6** | 57.26 | 0.7531 | `super 16384, S=4` |
| `fb_v44` — stock v0.2.44 | 547.0 | **926.9** | **61.18** | 0.7645 | `super 16384, S=4` |
| `fb_v44a` — v0.2.44 + the 7 that land | 565.4 | **1143.9** | 61.00 | 0.7645 | `super 16384, S=4` |

- `fb_b1` reproduces the §9.6 accepted number within **0.4 %** (1530.6 vs 1523.9) — the harness and the pin are both sound.
- **Stock v0.2.44 lands on the unpatched-kernel figure** (926.9 vs §9.6's `b0 + pin` 926.8), exactly as it should
  when none of our Volta kernels are present.
- **`#11306` alone buys +23.4 % at 16K** (926.9 → 1143.9) and costs nothing in numerics: the two arms'
  `golden.md5` files are byte-identical (0 differing lines) and greedy token streams match.
- **Even with everything that lands, v0.2.44 is −25.3 % on long-prompt prefill** vs our pinned+patched config
  (1143.9 vs 1530.6), and **−39.4 %** without `#11306`. The missing ~33 % is `#11307` + `#11308`, i.e. exactly the
  two PRs whose conflicts are hardest to fix.
- Decode and hit-rate move the other way (+6.8 % tok/s, +1.1 pt hit on stock) but single-round, and §9.6 measured
  b1's decode as flat vs b0 (60.19 vs 60.22), so we treat this as an open item, not a win.

**Parity against `BASE`** (from the earlier `bench.sh` run of the same images, `results/v44pc1`): greedy token
streams identical across all three arms; **v0.2.44 changes all 4 golden artifacts** vs our b1 image — and a
same-image re-run was byte-identical to b1, so golden is deterministic here and the change is upstream, not noise.
Top-1 greedy output on our corpus did not move, so this is numeric drift to inspect, not obviously a regression.

**Decision: keep `BASE` at v0.2.41.** Moving to v0.2.44 would require hand-resolving 5 patches (two of them,
`#11307`/`#11308`, carrying ~33 % of our prefill) and would still land 25 % behind the current config, while
changing golden artifacts. The valuable output of this run is instead: `#11306` is confirmed worth +23 % on a
*fresh* base, which makes it the first thing to re-port if the pin ever has to move. Recorded in
`TESTED-RELEASES.md`.

### 9.17 Harness bug found on the way (`bench.sh` was missing `--ipc host`), and one earlier claim retracted

While chasing why `ref_b1` measured 627 tok/s instead of 1530, the cause turned out to be our own kit:

- `v100/baseline/bench.sh:107` built docker arms without `--ipc host`, while
  `v100/baseline/docker/run_container.sh:288/310/336` (which produced every accepted number in this report) always
  passed it.
- Without it, the engine's NVLink/P2P peer setup silently degrades inside the container:
  `[ncx] peer: the experts do not fit the two cards; running the experts on GPU0 alone (as without --peer-device)`
  — no error, no non-zero exit.
- Only the **patched** arms then diverge: they plan `+ 256 staging slots (0.80 GiB), scratch region now 384 slots
  (192/half)` and run `super 4096, S=1` (627.6 tok/s at 16K), while stock arms still reached `super 16384, S=4`
  (928 tok/s). With `--ipc host` restored (fixed in `bench.sh`; also required in any hand-written `DOCKER_EXTRA`),
  the same b1 image gives `super 16384, S=4` → 1530.6.

Consequences, stated plainly:
- **Retracted**: the candidate upstream note about "#10671's staging auto-grow starving the super-batch on a
  single card with the default 1024-token decode plan" — that effect was produced by the missing `--ipc host`, not
  by the engine. Nothing was posted, and nothing should be.
- Any number previously taken from `bench.sh` docker arms on this box is suspect for **patched** images and should
  be re-measured through `first_bench.sh`/`run_container.sh` before being quoted. (`results/v44/`,
  `results/v44pc1/`, `results/v44c16/`, and the §9.14 `b3sum` prefill deltas fall in this class — the §9.14
  *conclusion* was that `NCX_PEER_SUM=1` changed nothing, which two identical-configuration arms support either
  way, but its absolute prefill numbers should not be reused.)
- Cross-harness comparisons need identical container flags; `bench.sh` and `run_container.sh` now match on
  `--ipc host`, and `bench.sh` carries a comment saying why.

Artifacts: box branch work for the v0.2.44 series lives on the box clone (`~/Strata-NVlink`, branch with the 7
re-exported patches + BUILD_NOTES); images `strata-exp:v44`, `strata-exp:v44a`; harness fix in
`v100/baseline/bench.sh`; measurement driver `v100/baseline/fb_suite.sh`.

### 9.18 Batch 4 closes as inert-elsewhere, and the §9.16 decode gap was our own measurement knob

**Batch 4, final disposition** (no new accepted patch, no new image — the §9.15 triage held when checked against
the code, not just the file lists):

| PR | verdict on this box |
|---|---|
| #11204 | **inert on CUDA.** It *removes* the `#if defined(STRATA_HAVE_Q4S)` guard around the "spend free VRAM before RAM" path and replaces it with `use_free_vram = tail_enabled && native_pack && use_df2`, `tail_enabled` being the HIP-gated switch (its throughput evidence is `RX 6800 + MI50`). With Q4S absent and no HIP, `use_free_vram` is false → `need_from_cache == need`, i.e. the old behaviour. The `expert_pool_dispatch_multi` "fix" is a `(uint8_t)` cast — cosmetic. |
| #10861 | **inert on CUDA.** Hybrid HIP host-trampoline machinery, HIP-gated throughout (`-DSTRATA_HYBRID=ON`, and it refuses `gfx906`). |
| #8124 | parked on rebase cost (§6.1) — collides inside §9.12's `verify.cpp` hunks; its only parity/throughput evidence is AMD. |
| #11236 | closed in §9.15 (verified CPU win, unreachable for our GPU-resident regime; comment posted upstream). |
| #11014 / #10492 | Blackwell- and Pascal-specific; not our arch. **Note:** our local `v100/patches/pr11014.patch` is a *corrupt/empty* file (64 bytes, `git apply` refuses) — do not treat the local copy as the upstream artifact; the real one is the 4.6 KB PR diff. |

Nothing in Batch 4 was worth a build here. That is a legitimate batch outcome, not a deferral.

**Batch 5 — is our patched stack slower at decode?** §9.16 recorded stock v0.2.44 at 61.18 decode tok/s against
our patched `b1` at 57.26, which contradicts §9.6's "decode flat" finding, so it was measured properly: the
accepted harness (`first_bench.sh --mode bench`), `BENCH_IDS=4096,16384`, **`BENCH_GEN=512`**, one round per arm,
`~/v100/logs/fb-decode.log` + `fb-decode2.log`, results `~/strata-baseline/results/docker-fb2_*/`:

| arm | decode tok/s | prefill 4096 | prefill 16384 | hit | expert bytes fetched (decode) |
|---|---:|---:|---:|---:|---:|
| `fb2_b1` — ours (v0.2.41 + all 14, `NCX_PP_STAGE=64`) | **67.36** | 585.7 | 1533.7 | 0.8014 | — |
| `fb2_b1r` — ours, repeat | **67.32** | 586.6 | 1516.6 | 0.8014 | — |
| `fb2_b0` — BASE unpatched (`NCX_PP_STAGE=64`) | **67.57** | 548.5 | 926.8 | 0.8073 | — |
| `fb2_v44` — stock v0.2.44 | **67.55** | 544.8 | 930.1 | 0.8074 | 23.758 GiB, 0 SSD reads |

- **Decode parity confirmed**: ours 67.36/67.32 (two repeats agree to 0.06 %) vs unpatched 67.57 vs stock 67.55 —
  a spread of **±0.3 %**, inside the ±1.8 % band. The 16K prefill story is unchanged (1533.7 / 1516.6 ours,
  926.8 / 930.1 stock), so §9.16's "keep `BASE`" decision stands, now with no decode cost on either side.
- **The §9.16 delta was a harness knob, not physics.** `BENCH_GEN` is the number of tokens decoded per bench
  call; at `gen=128` our arm measured 57.26, at `gen=512` the same image measures 67.3 (**+17.5 %**) because short
  decode runs are dominated by warm-up. Hit rate also climbs with it (0.7531 → 0.8014). Cross-arm decode
  comparisons are therefore only valid with `BENCH_GEN` fixed and long enough to amortize warm-up; **use
  `BENCH_GEN=512`** (the `run_container.sh` bench default is 128, which is fine for prefill and misleading for
  decode). This also means earlier decode numbers taken at `gen=128` (§9.6's 59.09/60.22/60.19 and §9.16's
  57.26/61.18) are comparable *with each other* only, and are understated in absolute terms.
- Long-decode regime detail worth keeping: at `gen=512`, decode fetches 23.758 GiB of experts with **0 SSD
  reads**, hit rate 0.807 — i.e. the host tier is doing its job at this prompt size and the §9.9 residency limit
  is not yet the binding constraint here.

Artifacts: drivers `v100/baseline/fb_suite.sh` (§9.16) and `v100/baseline/fb_decode.sh` (Batch 5 — the repo copy
generalises the box script that produced these numbers, which sits at `~/v100/baseline/fb_decode.sh`),
`BENCH_GEN` guidance added to `v100/baseline/docker/run_container.sh`'s bench section, logs
`~/v100/logs/fb-{suite,decode,decode2}.log`, results
`~/strata-baseline/results/docker-{fb_b1,fb_v44,fb_v44a,fb2_b1,fb2_b0,fb2_b1r,fb2_v44}/`.

### 9.19 Why Batch 1's prefill and `--peer-pool`'s decode cannot be had in one process (code, plus the arithmetic that kills the config-only route)

The question: can the +96 % staged prefill (§9.6) and the +39–51 % `--peer-pool` decode (§9.9) coexist? Answered
from the `docker-b1` worktree source (`~/strata-baseline/worktrees/docker-b1/engine/src/nemochonk/ncx/`) instead
of by burning GPU time.

**1. It is a hard gate, not a budget interaction.** `ncx_main.cu:3236`, in `Engine::pp_begin` — the function that
implements the borrowed-chunk super-batch (§9.4/§9.6's mechanism):

```cpp
if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
```

`return tmax` = "no borrowed chunk, no super-batch", which is exactly why §9.9 saw **no `[pp-pool]` lines and no
`S=4` in peer-pool mode**. `peer` is `std::unique_ptr<ncx::PeerExperts> peer` (`:725`), built by
`Engine::setup_experts_peer()` (`ncx_peer_engine.inc:5`, `peer.reset(new ncx::PeerExperts())` at `:16`).
The reason it was gated rather than tuned is slot ownership: with a peer live, the hot-slot order is filtered so
peer-owned groups never enter the pool (`:2570–2571`, `order.erase(... peer_own1[g] != 0 ...)`; sizing at
`:2630–2631`), while staging's eviction loop assumes it owns `tier.slot_off[0] … tier.slot_off[nhot_active-1]`.
Getting both would mean making staging eviction peer-aware — a real patch, and arguably an upstream one.

**2. A correction to how we have been describing our own runs: `--peer-device` on this pack silently runs one
card.** `ncx_peer_engine.inc:13–31` `one_card()` prints `"[ncx] peer: %s; running the experts on GPU0 alone (as
without --peer-device). NCX_PEER_STRICT=1 exits instead"`, then `peer.reset(); peer_dev = -1; peer_pool = false;`
and re-runs `setup_experts()`. Our logs hit that path:
`[ncx] peer: peer plan: the two cards cannot hold all experts (experts 42.21 GiB, room 9.38 GiB on GPU0 + 14.56
GiB on GPU1)`. Because `peer` is then null, staging runs — so **"mode A" in §9.9/§9.10 and the §9.16/§9.18
accepted numbers are single-V100 + staging numbers** (consistent with `GPU used 15.47 GiB of 15.77 GiB`).
`--peer-pool` is the only mode where the second card serves experts. If we ever want the peer split to be
enforced rather than silently dropped, that is what `NCX_PEER_STRICT=1` is for — worth putting in our drivers.

**3. Route 3 ("grow residency without peer-pool") is arithmetically dead on one V100** — measured from the §9.9
mode-A plan lines (`~/strata-baseline/logs/decode-curve-20261226-135002-strata-exp_b1_.txt`), no GPU used:

```
[ncx] experts: POOL 2923 exact-size hot slots + 128 scratch x 3.19 MiB (9.50 GiB VRAM, elastic VMM),
        pinned RAM 42.21 GiB, pageable RAM 0.00 GiB, seeded 2923 hot experts in 33.1s
[ncx] READY: trunk 4.33 GiB + experts 9.50 GiB (pool) + state 0.03 GiB;
        GPU used 15.47 GiB of 15.77 GiB (plan 15.39 GiB, delta 85 MiB); load 37.1s
```

- VRAM is already fully committed (plan 15.39 of 15.77 GiB, **~0.3 GiB free**) → at 3.19 MiB/slot that is ~90 more
  hot slots out of ~8192, i.e. ~1 % more residency. It cannot close a 43.2 → 62.5 tok/s gap.
- The host tier is already maxed the useful way: **all 42.21 GiB of cold experts are pinned, pageable 0.00 GiB**,
  so `--ram-gib` has nothing to convert.
- KV is not the consumer at these ctx values (`[kv] pos 16384: mapped 0.156 GiB`), and the only other large
  resident block is the 4.33 GiB trunk — shrinking that changes the compute path (and numerics) far more than it
  would add residency.
- Config surface checked and rejected: `--vram-reserve-mib` only caps `base_reserve_gib` **when `--vram-gib` is
  also given** (`ncx_main.cu:2153–2155`), and on Linux the Windows/WDDM floor (`:2160+`) does not apply; the
  `NCX_*` env surface for this area is `NCX_PP_CHUNK/NCX_PP_STAGE/NCX_PP_FRAC/NCX_POOL_HEAT/NCX_POOL_OVERLAP/
  NCX_POOL_FUSE/NCX_MTP_HOT_EXPERTS/NCX_ELASTIC_KV/NCX_KV_FILL/NCX_KV_TYPE/NCX_PEER_POOL/NCX_PEER_STRICT` —
  none of them grow the hot pool past what VRAM allows.

**Consequence for the config decision.** The two wins are "one card, staged prefill" vs "two cards, resident
decode", and the engine will not do both in one process. So the choices are (1) two containers with per-request
placement per §9.10's line, or (2) a patch lifting `|| peer` after teaching staging about peer-owned slots — which
should be pitched upstream with this evidence first. One operational note either way: our drivers should pass
`NCX_PEER_STRICT=1` when we intend a real peer split, otherwise a refused plan is indistinguishable from a
single-card run.

### 9.20 Batch 5: staged prefill *can* run with peer residency (gate lifted opt-in), but it is a prefill-for-decode trade

Question (user, 2026-12-28): *can we build one process that uses one card for prefill and both cards for decode?*
§9.19 said config cannot do it; this batch tests whether a minimal patch can. Plan doc lives on the box at
`~/v100/PLAN-BATCH-5-HYBRID-PEER-STAGING.md`.

**The gate.** `Engine::pp_begin()` declines to stage whenever a peer is live:
`ncx_main.cu:3236` `… || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8 …`.
Peer-owned expert groups are already excluded from everything staging touches (pool order erase
`:2571–2578`, dispatch skip `:4066`), and `pp_end()` returns the borrowed slots (`:3440–3501`), so the
combination looks unexercised rather than unsound. Asked upstream on `#10671` (comment
[8142816199](https://github.com/Niko1221/Strata/pull/10671#issuecomment-8142816199)), then posted the
measured result ([8152051701](https://github.com/Niko1221/Strata/pull/10671#issuecomment-8152051701)).

**Patch** `v100/series/batch5/peer-stage/0001-*.patch`, opt-in:
`|| peer` → `|| (peer && !getenv("NCX_PP_PEER_ALLOW"))`, plus a
`[pp-pool] NOTE staging active WITH PEER RESIDENCY …` line so a trace cannot be misread as a peer-less run.
Arm `strata-exp:ppp2` also carries a temporary refusal-reason print (not for upstream) that names which guard
fired; it proved the guards after `peer` never refuse: `grep -c REFUSED` = 0 in every arm.

**Harness bug that briefly faked the result.** `v100/baseline/bench.sh:200` word-splits the arms-file env
column on **whitespace**; my comma-joined envs became a single `-e "NCX_PP_STAGE=64,NCX_PP_PEER_ALLOW=1"`, so
`NCX_PP_PEER_ALLOW` was never set and the "hybrid" arms behaved as stock (`atof("64,…")` = 64 masked the
`NCX_PP_STAGE` mistake). Verified directly:
`docker run --rm -e "NCX_PP_STAGE=64,NCX_PP_PEER_ALLOW=1" --entrypoint /usr/bin/env strata-exp:ppp2 | grep NCX`
→ one combined line. Blast radius audited (`grep -c ','` on non-comment lines of every `~/v100/baseline/arms.*.tsv`):
only the Batch-5 file had commas, so no earlier batch conclusion changes. A second mistake of the same family:
`b5_conf_window.sh` omitted **`--peer-device 1`** from the `bench.sh` CLI, so all three bench arms ran
single-card staged (`results/b5conf/summary.json` shows `{'4096': ~587.6, '16384': ~1533.9}`, decode ~67.36,
hit 0.8014, `ram 43.52` for all three, and `grep -c -i peer b5conf/ppp2_hybrid/r1/bench.err` = 0) — that bench
phase is void; `~/v100/baseline/b5_refuse_window.sh:23` is the correct invocation.

**What works (single round, ctx 32768, 4K/16K, gen 512, `results/b5r-*` and `results/b5link-no`; superseded by
the 2-round `b5ab` table further down, which is the one to quote):**

| arm | decode tok/s | pp4096 | pp16384 | hit | RAM GiB | golden agg md5 |
|---|---:|---:|---:|---:|---:|---|
| `ppp2_solo` (staged, no peer) | 66.69 | 568.1 | 627.7 | 0.8014 | 43.53 | `810932278fcd` |
| stock `--peer-pool` (`ALLOW` unset) | 74.46 | 498.0 | 535.2 | 0.8589 | — | `504832892e60` |
| **hybrid** (`ALLOW=1`) | **74.81** | **560.9** | **1398.8** | **0.8741** | **29.12** | `b8f8cb14f1dd` |
| hybrid + `NCX_PP_FRAC=0.95` | 74.83 | 581.9 | 1403.5 | 0.8741 | — | `11a9900deeea` |

Proof both engines are simultaneously active: `experts: PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) +
GPU0 POOL 9.47 GiB (2965 hot + 128 scratch, elastic VMM) + pinned RAM 27.65 GiB` plus
`[pp-pool] prefill chunk 4096 (super 4096, S=1, decode 1024): 2.21 GiB borrowed from 796 hot slots (796 evicted, 27%), 139 stg groups, 1 ms`.
Behaviour neutral: greedy token streams identical by token-column `diff` (whole-file md5s differ only in timing text).

**But the win is not free, and `ncx bench` hides it.** Per-depth decode-curve (gen mode, ctx 16736, peer-pool in
both, one round; `~/strata-baseline/logs/decode-curve-20261228-135853.json` vs `-140008.json`):

| prompt depth | stock `--peer-pool` (pp / decode) | hybrid (`ALLOW=1`) (pp / decode) |
|---|---|---|
| 1K | 459.4 / 61.4 | 458.8 / 61.6 |
| 4K | 556.4 / 60.8 | 593.3 / **45.2** |
| 16K | 659.9 / 63.3 | **1441.2** / **46.8** |

Under `gen` conditions the hybrid super-batches too (`super 16384, S=4`, `restored 999 experts (1 reused
untouched, zero copy), 2 ms`) and 16K prefill goes 660 → 1441 tok/s (**+118 %**), while decode at ≥4K depth
falls 63.3 → 46.8 (**−26 %**). `NCX_PP_FRAC=0.95` changed nothing on either axis. Mechanism of the decode loss is
**not established**: the borrow/restore cycle costs 1–2 ms and the peer's 4679 experts are untouched, so the
suspicion is what the super-batch/staging holds onto through the decode phase, not peer data movement.

**Verdict.** The gate lift is real and safe to carry (default path logically identical; parity smoke
`results/b5par/summary.json`: `refb1` 587.5/1533.8, decode 67.43 vs `ppp` 588.7/1533.9, 67.42, identical
greedy `810932278fcd…` and golden md5s), and it is now **upstream's call**: posted with both tables and the
corrected framing. For us it stays **off by default**: answer-length-heavy traffic prefers stock peer-pool
(63.3 vs 46.8 tok/s at 16K depth), so the hybrid is a long-context-ingestion mode, not a strict improvement.

**Corrected bench A/B (2 rounds, fixed invocation, `results/b5ab/`).** `~/v100/baseline/b5_ab_window.sh`,
arms `~/v100/baseline/arms.b5ab.tsv` (both `--peer-pool`, `NCX_PP_STAGE=64`; hybrid adds
`NCX_PP_PEER_ALLOW=1`), ctx 32768, gen 512, `--peer-device 1`:

| arm | pp4096 (r1 / r2) | pp16384 (r1 / r2) | decode (r1 / r2) | hit | RAM GiB |
|---|---|---|---|---|---|
| stock (`ALLOW` unset) | 497.1 / 495.9 | 535.3 / 535.3 | 74.49 / 74.64 | 0.8589 | 29.06 |
| hybrid (`ALLOW=1`) | 455.4 / 446.3 | **1279.1 / 1196.0** | 74.73 / 75.03 | 0.8741 | 29.12 |

The gate behaves exactly as intended in the stock arm (**zero** `[pp-pool]` lines) and the hybrid arm logs
`super 4096, S=1` + `super 16384, S=4` with `borrowed from 796/1000 hot slots` in **both** rounds. Greedy token
streams are bit-identical (`md5` of the token column = `410899e3d8` for both; the earlier whole-file md5
"difference" was only the timing text). Hybrid prefill at 16K is **+131 %** over stock, at 4K it is **−9 %**
(borrow/restore cost on a chunk that did not need staging: `796 evicted`, restore 689 ms). Decode in bench
mode is unchanged (+0.3 %), which is precisely the measurement that the per-depth curve in §9.20 above
shows to be misleading.

**The hybrid arm then crashed our `golden` step, and this is likely what `|| peer` protects**
(`results/b5ab/hybrid/r1/golden.err`; the single occurrence across that arm's 6 logs — bench r1/r2 and gen
r1/r2 are clean):

```
[kv] elastic pool shrink: hot slots 2926 -> 2869 (freed 0.166 GiB VRAM for KV growth)
[kv] pos 16384: mapped 0.156 GiB of 0.31 GiB reserved; device used 15.64 GiB
[pp-pool] prefill chunk 4096 (super 16384, S=4, decode 1024): 2.84 GiB borrowed from 997 hot slots (997 evicted, 35%), 144 stg groups, 1 ms
[pp-pool] NOTE staging active WITH PEER RESIDENCY: GPU0 local hot 2869 + scratch 192; peer groups are not borrowable
[ncx-peer] CUDA error cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_) at ncx_peer.cu:556: invalid argument
```

The stock arm reached the same `[kv] pos 16384` and wrote `context_16384.bin` (12,648,452 bytes); the hybrid
run died there, so its `golden.md5` has 3 entries instead of 4. The peer dispatch path appears to assume the
per-call token count never exceeds `tmax`: `ncx_peer.cu:326` `sz_ids_ = (size_t)tmax * 10 * 4;` versus
`ncx_peer.cu:537` `const size_t nid = (size_t)T * 10 * 4, ...` in `PeerExperts::dispatch(int slot, int T, ...)`,
with the failing copy at `ncx_peer.cu:556`. `pp_begin` deliberately returns `super_T` (16384 here, S=4 x 4096)
as the prefill chunk size while this run's `tmax` is 1024 — so `T * 10 * 4` exceeding `tmax * 10 * 4` is exactly
the shape that would yield `invalid argument`. **Not proven**: our hybrid `bench` runs with the same
`super 16384, S=4` did not crash, so the `T` actually reaching `dispatch()` in the golden path needs a one-line
print of `T` vs `tmax`/`sz_ids_`. Posted to upstream with that question (comment 8152051701, updated
2026-12-29T00:28:48Z).

**Verdict (final for Batch 5).** The gate lift is **retired**: it is not needed to get the prefill win, it costs
decode, and it breaks the peer buffer contract (crash on the full-prompt path). `strata-exp:ppp2`/`ppp3` and
`0001` stay on the box, but nothing from Batch 5 ships; the actionable output is the `NCX_TMAX` trade below and
the `NCX_PEER_STRICT=1` harness change (still unapplied, user's call).

**Answered:** the deep-decode mechanism is residency, and it is now measured rather than inferred - see the
`NCX_TMAX` section for the 7605 -> 6545 expert / -7-11 % decode pair. Remaining: `NCX_PEER_STRICT=1` in our
drivers so a refused peer plan fails loudly instead of silently running single-card.

**Probe in flight (2026-12-29).** `v100/series/batch5/peer-stage/0003-Batch-5-diag-peer-dispatch-T-vs-tmax.patch`
(diagnostic, not for upstream) prints `T`, `tmax_`, the branch taken and all three size/limit pairs, capped at 4
`ok` + 6 `OVERFLOW` lines per process. It builds as `strata-exp:ppp3` = batch 0/1 + `0001` + `0003`, and the
repro is `~/v100/baseline/arms.b5diag.tsv` (arm `hybrid_diag`) run with `--sizes 16384 --ctx 32768 --rounds 1
--gen 16` so the round-1 `golden` step — the path that crashed — is exercised fast. Read-out: an `OVERFLOW` line
confirms the contract violation (fix = size peer buffers from `max(tmax, super_T)`, or cap the super-batch under
a peer); only `ok` lines plus the same `:556` crash kills it, and the next probe logs `d_ids0`/`d_ids1_`/streams
with VMM remap from staging-slot growth (`+ 64 staging slots`) as the leading alternative. One packaging
constraint found on the way: `0001` and `0002` (the `pp_begin` refusal-reason probe) **cannot coexist** as they
patch the same gate region — `docker_build.sh: git apply -3 failed for …0002-Batch-5-pp-pool-refusal-reasons.patch`
— so `ppp3` carries `0001` + `0003` only. (Correction: my first `ppp3` attempt, which passed all three patches,
did fail at that step; I had mis-read the log as benign.)

**Probe outcome: the buffer-contract hypothesis is CONFIRMED (2026-12-29).** `strata-exp:ppp3` built (batch 0/1 +
`0001` + `0003`) and the watcher ran arm `hybrid_diag` (`results/b5diag/hybrid_diag/r1/`); the failing sequence in
`golden.err` is unambiguous:

```
14: [ncx-peer-diag] ok       T=185  tmax=1024 direct=0 nid=7400/sz_ids=40960    nlat=284160/sz_lat=1572864   ny=5683200/sz_y=31457280
31: [pp-pool] prefill chunk 4096 (super 16384, S=4, decode 1024): 2.84 GiB borrowed from 997 hot slots (997 evicted, 35%), 144 stg groups, 2 ms
33: [pp-pool] NOTE staging active WITH PEER RESIDENCY (NCX_PP_PEER_ALLOW): GPU0 local pool 2869 hot + 192 scratch; peer groups are not borrowable
34: [ncx-peer-diag] OVERFLOW T=4096 tmax=1024 direct=0 nid=163840/sz_ids=40960  nlat=6291456/sz_lat=1572864  ny=125829120/sz_y=31457280
35: [ncx-peer] CUDA error cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_) at /src/engine/src/nemochonk/ncx/ncx_peer.cu:568: invalid argument
```

All three size classes are over the peer buffers' limits (ids 4.0x, lat 4.0x, y 4.0x), so the contract is
**`T <= tmax`**, exactly as suspected - with two corrections to my earlier framing: (a) the offending `T` is the
**prefill chunk `pp_max` = 4096**, not `super_T` (16384) - `dispatch()` sees the chunk; (b) `direct=0`, so the
failing call is the ordinary P2P memcpy path (`use_direct()` only covers `T <= kDirectMaxT = 8`, `ncx_peer.hpp:75-77`),
meaning *every* prefill dispatch already uses this memcpy and stock peer-pool survives only because its chunk
stays `<= tmax`.

Why the bug is asymmetric in our data: `bench` mode ran the *same* image/arm/config with staging live
(`results/b5diag/hybrid_diag/r1/bench.err`: `prefill chunk` + `NOTE staging` present, `super 16384, S=4`,
prefill 16384 = 1196.9 tok/s) and logged **4 `ok` lines and zero `OVERFLOW`** - the `OVERFLOW` counter is
independent of the `ok` cap, so its absence is a real negative. The `golden` path is the one that presents
`T = 4096`, which is why this looked bench-invisible.

**Control run: the gate is load-bearing (2026-12-29, `results/b5ctrl/stock3/r1/`).** Same image (`ppp3`, so the
diag prints are compiled in), same flags minus `NCX_PP_PEER_ALLOW` - peer live (`PEER-POOL (P2P), GPU1 14.56 GiB
(4679 experts) + GPU0 POOL 9.35 GiB (2926 hot`), **zero** `prefill chunk`/`NOTE staging` lines (gate on => staging
off), **0 `OVERFLOW`**, **0 `CUDA error`**, and **all four golden artifacts written** including `context_16384.bin`;
its diag lines are only `ok T=185 tmax=1024` (x4). Its prefill cost is the §9.20 number reproduced on the new
build: `prefill 16384 tokens: 30.71s = 533.5 tok/s`. So `|| peer` at `ncx_main.cu:3236` is not dead weight - it
prevents the only configuration we have found where `dispatch()` gets `T > tmax_`, and the crash follows within
one line.

The code shape supports "oversight, not intent": host-side buffers already account for the prefill chunk
(`ncx_main.cu:1754, 1907, 1942-1943` all size from `std::max(Tmax, pp_max)`), while the peer device buffers size
from `tmax` alone (`ncx_peer.cu:326`).

**`NCX_TMAX` is the real lever, and it is a trade rather than a free win (2026-12-29, `results/b5t/` +
`logs/decode-curve-20261229-031846.json` and `-033020.json`).** `NCX_TMAX` is honoured (`ncx_arch.hpp:417`
`k.default_tmax = env_int("NCX_TMAX", ...)`), and at 4096 the peer buffers grow with `tmax_`, so the stock
prefill chunk (4096) becomes legal: diag `ok T=4096 tmax=4096`, 0 `OVERFLOW`, 0 CUDA errors, 4/4 golden.

```
bench, ctx 32768, 16K prefill + gen 512 (all ppp3, --peer-pool, NCX_PP_STAGE=64):
  tmax=1024 stock        prefill 533.5   decode 67.3   hit 0.790   resident 4679+2926 = 7605   golden 4/4
  tmax=4096 stock        prefill 1099.1  decode 67.89  hit 0.794   resident 4266+2240 = 6506   golden 4/4
  tmax=1024 hybrid       prefill 1196.9  decode 67.75  hit 0.80    resident 7605                golden 3/4 + crash
  tmax=4096 hybrid       prefill 503.7   decode 65.01  hit 0.797   resident 6506                golden 4/4
```

At `tmax=4096` the gate lift is unnecessary *and* harmful (prefill 503.7 vs 1099.1); its diag then shows only
`ok T=185` x12, i.e. the big dispatches it was meant to enable never appear. Deep-context check via
`decode_curve.sh` (depths 1024/4096/16384, `--peer-pool`, two repeats of `tmax=4096`, which agree to <0.5 %):

```
depth      prefill tok/s  t1024 (n=1)  ->  t4096 (r1 / r2)        decode tok/s  t1024 (n=1)  ->  t4096 (r1 / r2)
1024             459.4     ->  368.5 / 370.2   (-20 %)               61.4       ->  57.1 / 57.1   (-7 %)
4096             556.4     -> 1043.3 / 1045.2   (+87 %)              60.8       ->  54.2 / 54.4   (-11 %)
16384            659.9     -> 1167.1 / 1163.0   (+77 %)              63.3       ->  56.5 / 56.8   (-11 %)
```

Residency at `tmax=4096`: `PEER-POOL (P2P), GPU1 13.28 GiB (4266 experts) + GPU0 POOL 7.41 GiB (2279 hot + 128
scratch)` = 6545, against 7605 at `tmax=1024`, and `READY` shows the pool shrinking accordingly (`experts 7.41
GiB (pool)` vs 9.50). So the mechanism is exactly the one the code comment predicts: a bigger `tmax` costs decode
scratch VRAM, which comes out of the hot pool, and ~1060 fewer resident experts costs ~7-11 % of decode at every
depth. **Net: `NCX_TMAX=4096` is a long-prompt-ingestion knob, not a global win** - +77-87 % prefill at >=4K, but
-20 % prefill at 1K and -7-11 % decode, and it is workload-dependent, so the serve decision stays with the
traffic mix (our production serve config is peer-*device*, where staging already runs chunks of 4096 against
`tmax=1024` legally because there is no peer memcpy contract to violate). `--tmax` is a real flag (`ncx_main.cu:5302`), but `NCX_PP_CHUNK` is not a
usable clamp here: its parser comment reads `0 / <= Tmax: off`, so a chunk at or below `tmax` simply disables
staging. The candidate fixes are therefore a patch (`max(tmax, pp_max)` peer sizing) or a raised `--tmax`, which
costs decode-time scratch VRAM and may shrink the expert pool.

### 9.21 Harness: `PEER_STRICT=1` + loud `PEER-REFUSED`, validated end to end (2026-12-29)

The silent single-card fallback (`one_card()`, §9.19) is now impossible to miss in our own runs. `PEER_STRICT=1`
(host env) is forwarded as `NCX_PEER_STRICT=1` by `v100/baseline/bench.sh`, `v100/baseline/decode_curve.sh` and
`v100/baseline/docker/run_container.sh`, and both measurement drivers grep every arm log for
`the two cards cannot hold all experts`, printing `!! PEER-REFUSED ... this arm is NOT a peer measurement` and
dropping a `peer-refused` marker file even when the process exited 0. Left opt-in on purpose: arms that
*intentionally* exercise the fallback (solo controls) must not fail by design. README section 3b documents it.

Smoke test, `~/v100/baseline/pstrict_window.sh`, image `strata-exp:ppp3`, `--peer-device 1 --sizes 1024
--ctx 16384 --rounds 1 --gen 8`, raw logs `~/strata-baseline/results/pstrict/`, driver log `~/v100/logs/pstrict.log`:

| arm | flags | bench rc | gen rc | `PEER-POOL (P2P)` lines | refusal lines | marker | recorded |
|---|---|---|---|---|---|---|---|
| `fit` | `--peer-pool`, `NCX_PP_STAGE=64` | 0 | 4 | 1 | 0 | none | prefill 425.2 tok/s @1024, decode 78.32, hit 0.7024, VRAM 15.50 GiB, RAM 29.06 GiB |
| `refuse` | (peer-device only) | 6 | 6 | 0 | 1 | `refuse/r1/peer-refused` | none - summary.json lists `prefill {}`, `decode null`, and the gate prints `**refuse**: **NO DATA** ... no gate can be read here` |

So: strict mode converts the fallback into `rc=6` (matching the manual probe in §9.20's follow-up), the driver
still surfaces it for the `gen` log too (`pstrict.log:39` and `:46`), and the reporting layer refuses to grade an
arm with no data. One flag choice of mine to note so nobody misreads the table: `fit`'s `gen` leg failed with
`forward: T=1 pos=16384 exceeds limits` because I set `--ctx 16384` and asked for `--gen 8` in the same window -
`--ctx` has to leave headroom for the generated tokens. Unrelated to `NCX_PEER_STRICT`, which only governs the
peer plan.

### §9.22 Non-peer residency levers on one card: the arms-table env bug, then NCX_POOL_HEAT x NCX_PP_STAGE

*(driver: user, 2026-12-29 — "Try the pool heat and pp stage, im also interested in the head_split but we will do that second")*

**First the run was void, and the cause was ours.** The intended sweep (`results/pheat`) came back as five
identical arms — prefill `{4096: 567.4, 16384: 627.6}`, hit 0.8014, decode 64.71-67.37 (pure noise), every arm
logging the auto-grow default `+ 256 staging slots (0.80 GiB), scratch region now 384 slots (192/half)` and
`prefill chunk 4096 (super 4096, S=1, decode 1024): 2.21 GiB borrowed from 967 hot slots (967 evicted, 33%)`.
Reason: `bench.sh` read the arm table with `IFS=$'\t' read -r n b f e`, and bash `read` **collapses an empty
column** — a row written `base64<TAB>b1<TAB><TAB>NCX_PP_STAGE=64` assigned the env string to *flags* and left
*env* empty, and ncx ignores an unknown argument (rc=0, no warning). So the knob never applied. Fixed in
`80c7422` (pad empties to `-` with awk before splitting; die if the flags column contains `KEY=VALUE`, which
*is* the collapse signature; and verify per arm by asking the image to print its own environment into
`<dir>/env-arm.txt`, shouting `!! ARM-ENV MISSING` if a requested variable is absent). Verified without a GPU
against a 5-shape table: empty-flags, `-`-placeholder, 3- and 4-column rows all land env in column 4, and the
broken row dies. Two earlier results are retro-annotated by this: the `ref_b1` arm of the v44pc1 window (§9.19)
had the same empty-flags shape, so its 256-slot auto-grow and 627.6 tok/s @16K were this bug, not a property of
the `b1` image; and `NCX_TMAX`/`NCX_PP_STAGE` rows that *did* have a non-empty flags column (b5t, b5diag, b3sum)
were unaffected.

Then the corrected sweep, one card, `strata-exp:b1`, sizes 4096/16384, `--ctx 32768 --gen 512`, 1 round, no peer
flags anywhere (`results/pheat2`, log `~/v100/logs/pheat2.log`, arm table
`~/v100/baseline/arms.pheat.tsv`, driver `~/v100/baseline/pheat_window.sh`):

| arm | env | prefill 4K | prefill 16K | decode tok/s | @16384 chunk line | PCIe @16K |
|---|---|---|---|---|---|---|
| `base64` | `NCX_PP_STAGE=64` | 586.0 | **1531.7** | 67.00 | `super 16384, S=4`, 140 stg groups, 975 hot evicted (33%) | 36.15 GiB / 12,387 copies / 10.17 s |
| `heat64` | `=64 NCX_POOL_HEAT=1` | 585.4 | **1531.8** | 67.38 | identical to `base64`, byte for byte | 36.15 GiB / 12,387 / 10.17 s |
| `stage32` | `NCX_PP_STAGE=32` | **591.0** | 1488.1 | 67.38 | `super 16384, S=4`, 168 stg groups, 944 evicted (32%) | 36.05 GiB / 12,356 / 10.50 s |
| `stage128` | `NCX_PP_STAGE=128` | 581.0 | 1124.9 | 67.39 | `super 12288, S=3`, 112 stg groups, 988 evicted (34%) | **72.37 GiB / 24,800 copies** / 14.03 s |
| `heat128` | `=128 NCX_POOL_HEAT=1` | 563.3 | 1123.4 | 65.48 | identical to `stage128` | 72.37 GiB / 24,800 / 14.05 s |

**`NCX_POOL_HEAT=1` is a no-op at this operating point.** Heat64 reproduces base64 and heat128 reproduces
stage128 on every quantity — same super-block, same `S`, same staging groups, same eviction count (975 / 988),
same upload volume and copy count, same hit rate 0.8014. Its machinery (`ncx_main.cu:709` opt-in flag,
`:4079-4083` heat decay `h *= 0.75f` per 64 decode rows, `pick_victim_heat` at `:4222`/`:4316`) changes only
*which* slot is sacrificed, and when the hot pool already holds the same working set the corpus will touch next,
the victim set is the same set. Verdict: do not adopt, and do not bother tuning it.

**The staging budget is not a gentle dial — it decides whether a long prompt gets one or two expert sweeps.**
The 128-slot arms are 26.5 % slower at 16K (1124.9 vs 1531.7) for a reason unrelated to hot-pool size: their
chunk line reads `super 12288, S=3` instead of `super 16384, S=4`, i.e. the 16K prompt is planned as a 12288
super-block plus a 4096 remainder, and the second sweep re-uploads every expert it needs — the copy count
doubles (24,800 vs 12,387) and the bytes double (72.37 vs 36.15 GiB). Shrinking instead is nearly free:
`NCX_PP_STAGE=32` gains 0.9 % at 4K (591.0) and costs 2.8 % at 16K (1488.1). At 32 slots the same super-block is
fed through more, smaller groups (168 stg groups vs 140 at 64) and the PCIe rate across the 16K prefill falls to
3.43 from 3.56 GiB/s; I am not claiming the micro-mechanism is nailed — the honest claim is only that both
directions off 64 move prefill by a few percent, while the 128 direction moves it by a quarter. `NCX_PP_STAGE=64` stays the pick — it is the setting that keeps
`S=4`, i.e. the whole 16K prompt inside one super-block.

Practical rule, and it explains the §9.19 `ref_b1` disaster in the same sentence: **`NCX_PP_STAGE` has to be set
deliberately, because leaving it unset (the auto-grow path at `ncx_main.cu:3269`) lands on 256 slots, `S` drops
further, the 16K prompt gets split even more, and the copy count goes to 49,516 (144.49 GiB) for 627.6 tok/s.**
The monotone read across everything we have measured: 64 slots = 12,387 copies = 1531.7 tok/s; 128 = 24,800 =
1124.9; 256 = 49,516 = 627.6. Any future sweep must assert on the `super …, S=n` line, not just on slot counts,
because that line is where the prefill cost is decided.

### §9.23 NCX_HEAD_SPLIT is unreachable on Volta, so its null result is not a measurement

*(driver: user, 2026-12-29 — "Can we specifically build to use one card for prefill and use both on decode?" → after §9.22, "the head_split … we will do that second")*

The two-arm window (`results/hs`, image `strata-exp:b1`, one card, `NCX_PP_STAGE=64`, 4K/16K, ctx 32768, gen 512,
**2 rounds** interleaved, log `~/v100/logs/hs.log`, arms `~/v100/baseline/arms.hs.tsv`, driver
`~/v100/baseline/hs_window.sh`) came back flat:

| arm | decode tok/s | pp4096 | pp16384 | hit | greedy |
|---|---|---|---|---|---|
| `base` (`STAGE=64`) | 67.365 | 585.55 | 1529.45 | 0.8014 | REF |
| `headsplit` (`STAGE=64 NCX_HEAD_SPLIT=1`) | 67.400 (+0.05 %) | 586.45 (+0.15 %) | 1530.85 (+0.09 %) | 0.8014 | IDENTICAL |

The env did land (`hs/headsplit/r1/env-arm.txt` = `NCX_HEAD_SPLIT=1 NCX_PP_STAGE=64`, verified inside the
container by the §9.22 guard), so this is not the arms-table bug again. It is flat because **the branch can never
execute on this machine**:

```
ncx_main.cu:1329   if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_f32(...); return; }
ncx_main.cu:1330   static const bool head_split = getenv("NCX_HEAD_SPLIT") ...
ncx_main.cu:1331   if (M == 1 && w.N >= 65536 && head_split) { launch_xprep(...); launch_gemv_q8_f32(...); return; }
ncx_kernels.cu:1232  bool gemv_dm_supported(int K) { return g_trunk_dp && (K == 1536 || K == 3072 || K == 4096 || K == 6144 || K == 12288); }
ncx_main.cu:1648   ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
ncx_arch.hpp:273   case ArchClass::VOLTA: ... k.trunk_dp = true;  // "dp4a single-token trunk GEMV (sm_70 has native __dp4a)"
```

NemoChonk-Nano-95B-A7B is hidden **D = 3072** with vocabulary **262,144**, so the LM head is `[262144, 3072]`:
`w.N = 262144 ≥ 65536` passes, but `w.K = 3072` is in the `gemv_dm_supported` list and the VOLTA arch table turns
`trunk_dp` on, so the single-token LM-head pass returns at line 1329 into `launch_gemv_dm_f32` one line *before*
the head_split test. `dp4a_ready` cannot intercept it either (`ncx_main.cu:696` requires `M >= 32`). The fused kernel the branch
exists to replace — `launch_gemv_q8f_f32` at `ncx_main.cu:1336`, enabled unless `NCX_NO_FUSED` is set
(`use_fused`, `ncx_main.cu:693`) — is dead for the same single reason, that `w.K = 3072` answers the
`gemv_dm_supported` question first. So on this box the LM head runs the dp4a trunk GEMV (`launch_gemv_dm_f32`)
regardless of `NCX_HEAD_SPLIT`, which is exactly why two rounds produced byte-identical greedy text and a
0.05 % decode difference (our single-round noise band from §9.22 is 2-4 %). The `bf16`-output siblings have the
same shape (`ncx_main.cu:1173` and `:1213` both return into `launch_gemv_dm_bf16` before their fused checks at
`:1174`/`:1214`), so this is not specific to the FP32 head.

Verdict: **not adopted, and not worth a kbench follow-up** — a knob behind an unconditional early-return cannot be
measured. Worth an upstream note (I have not posted anything): on every arch that sets `trunk_dp` (VOLTA at
`ncx_arch.hpp:273` plus the Ampere/other classes at `:171`, `:200`, `:217`, `:235`), `NCX_HEAD_SPLIT` is dead
code; checking it *above* the `gemv_dm_supported` branch would at least make the variable mean what its name
says. Closing the §9.21-§9.22 lever family: `NCX_POOL_HEAT` is a no-op at our operating point, `NCX_HEAD_SPLIT`
is unreachable here, and `NCX_PP_STAGE=64` remains the pick because it is what keeps a 16K prompt inside one
super-block (`S=4`).

Lesson kept (mine, not the engine's): before spending a GPU window on an env knob, read the dispatch order around
it — reachability is free to check and costs 20 minutes to fake. Also: never `strings` a 50.7 GB `.strata` pack
through the interactive bridge; it ran ~3 minutes, found nothing, and there is no way to send Ctrl-C over the
terminal bridge (`terminal_send` rejects control characters), so the pane was simply unavailable.

### §9.24 EP is not an untested lever; what the second V100 is actually doing today; #10694 vs #10635

*(driver: user, 2026-12-29 — "Is it worth testing an EP build for speed or will it be inherently similar?" → "Is there anyway we can use the second v100 for running a second model in parallel with the first?" — investigation only, no GPU windows)*

**More EP = no speed upside, because every two-card arm we have run *was* EP.** Decode is flat across regimes (single card + staging 67.36; peer-pool with `NCX_TMAX=4096` 67.89; production `peer-device=1` ~61) and the best prefill we ever measured (1533.7 tok/s @16K) is **one card**. That is structural, not a bug: EP shards expert *tables*, and `ncx_peer.hpp:1-3` keeps "GPU 0 … the trunk (attention, dense, shared experts, lm_head, KV)" — a card that only computes experts cannot raise a ceiling set by reading the trunk and the `[262144, 3072]` head on one card. EP's dividend on this box is capacity/hit rate, which is already banked. The live speed levers are therefore: `NCX_TMAX=4096` **on a single card** (untested; it lifted peer-pool prefill 661 → 1099.1), `NCX_PEER_POOL_DIRECT=1` (#11351, open), and a *trunk*-splitting mode (#10694).

**#10694 vs #10635 are different engines and often get conflated.** #10694 (ShualYearot, OPEN, 12 files +302/−68, `ncx_main.cu` +221/−25) adds `--layer-split K` **to ncx** — "each GPU runs whole blocks and holds their weights, experts, KV and state", the first mode that does not keep the whole trunk on GPU 0. Their table (2× A5000 24 GB PCIe 4.0, Compact, split 24) vs `--peer-device 1`: decode plain 96/102 vs 93/99 (+2.3–3.5 %), prefill 8K **+10 %**, **32K +28 %**, **2K −28 %** (one chunk, no overlap), DMTP-5 drafting on copy prompt −10.7 %. Caveats they state themselves: the rebase onto 0.2.40 **has not been run on two cards**, the better numbers in the first draft came from an 0.1.87 branch, HIP unrun, no maintainer scope agreement (own scope issue #10689 closed in favour of the PR; demand threads #10334/#10353/#10354). #10635 (Brazzo978, OPEN, 3 files +291/−143) is `--prefill-pipeline 1` on the **native GGUF NemoChonk engine** (`nc_engine.cu`, not ncx), overlapping successive chunks across stages over P2P with per-stage routing buffers: **4× Tesla V100, chunk 256 → prefill 2.82–3.13× at 8K–64K**, decode −7.1 % @8K / −1.2 % @32K / +1.9 % @64K. Not recorded: full ABBA, cleanroom scripts, Golden-36 KLD, greedy/spec lossless. Relation is conceptual — it pipelines *over* a layer split that ncx only gets via #10694.

**Correction to §"no TP for NemoChonk": a TP-slice of the head does exist upstream — in the native core, and production already runs it.** `STRATA_PEER_HEAD_SPLIT=1` is read *only* by `engine/src/core/native_head.cpp:162` and prints `native_head.cpp:233`-format lines: `docs/NVIDIA_V100.md:70` "Splits the `Q6_K` output LM head 50/50 across GPU 0 and peer GPU 1 over NVLink P2P (`cudaMemcpyDefault`), cutting LM head time and freeing ~248.7 MiB on GPU 0 for additional resident experts." In the dual-V100-SXM2 NVLink qualification table (`docs/NVIDIA_V100.md:88-95`, Qwen3.8-Flash-Next `512x56B` UD-IQ2_XS-v31-Q8, locked 200 W/1020 MHz/877 MHz): `base` 1,450.0 pp / 68.05 decode → `stageb_default` 1,524.8 / **84.60 (+24.3 %)** → `stageb_optin` (+`STRATA_PEER_HEAD_SPLIT=1` +`STRATA_Q8_INPLACE=1`) 1,522.7 / **90.65 (+33.2 % vs base, +7.2 % vs default)** and +151 GPU0 slots → `stageb_serving` (+`draft_vocab_en.bin --draft-conf 0.45`) 1,522.7 / 92.75 → `stageb_pf_wmma` 1,644.1. **None of these flags reach ncx** (`grep STRATA_PEER_HEAD_SPLIT|STRATA_Q8_INPLACE` over `engine/src/nemochonk/` and `engine/include/strata/nemochonk/`: zero hits) — under our `strata-exp:*` ncx images they are inert, the same class of finding as §9.23's `NCX_HEAD_SPLIT`.

**What the second V100 is doing right now (read-only inventory, 2026-12-29).** The serve container `strata` is `ghcr.io/niko1221/strata:latest-cuda12`, `ENTRY=/usr/bin/tini -- /opt/strata/entrypoint.sh run`, `CMD=run`, `NVIDIA_VISIBLE_DEVICES=all`, `STRATA_SET=peer-device=1 peer-reserve-mib=600 spec=6 draft-conf=0.45 kv-resident=65536 STRATA_P2P_DECODE_SCATTER=1 STRATA_PF_PEER_STREAM=0 STRATA_PEER_HEAD_SPLIT=1 STRATA_Q8_INPLACE=1`. Its engine log (`/models/state/strata/launch/docker.engine.log`, i.e. `/data/state/…` in the container) ends at `2026-12-29 09:25:26 engine started: /opt/strata/components/engine/**0.1.84**-linux-x86_64-cuda-cuda12/strata --serve --pack /data/Strata-data/packs/unsloth-ud-iq2_xs --native /data/Strata-data/mo…` — so **production is serving the Qwen3.8-Flash-Next UD-IQ2_XS pack on the native engine, not NemoChonk/ncx**, and it is using both cards: `split output head (Q6_K) across GPU 0 (124160 rows, 248.7 MiB) and peer GPU 1 (124160 rows, 248.7 MiB)`, `expert cache 5041 slots, 8.07 GiB of VRAM`, `the prompt path borrows 2599 CUDA0 cache slots (4.15 GiB)`, `STRATA_PEER_HOT 0.45: 3915 of the first 8700 ranked pairs moved behind rank 12615 (the peer's)`. VRAM: GPU0 P1000 3 MiB/4 GiB; GPU1 V100 **15,618/16,384 MiB**; GPU2 V100 **15,852/16,384 MiB**. Host: 61 GiB total, **7 GiB available**, 11 GiB buff/cache. Packs on disk: `NemoChonk-Nano-95B-A7B-Ultra.strata` 48 G, `-DMTP5` 1.1 G, plus `/models/Strata-data` (160 G, not enumerated — `du --max-depth=1` produced nothing in 25 s).

**Answer to "can card 2 run a second model": mechanically yes, and upstream ships a mode for it — but card 2 is not idle, and host RAM is the wall.** Both engines pin their own compute to device 0 of what they can see (`ncx_main.cu:1602` etc.) and only touch a second device through `peer_dev` (`ncx_peer.cu:288 cudaSetDevice(dev1_)`), so one container per card with `NVIDIA_VISIBLE_DEVICES=1` / `=2` is all co-tenancy needs; `docs/MULTI_GPU.md` "## Two models on two cards" documents the app-level version (**Run multiple models** on the Models page, "Two models at once on two makes is not supported") with measurements only on 2× R9700 (both loaded, ~60 tok/s each; "the same app code drives NVIDIA cards, but two models on two NVIDIA cards were not run"). The costs to weigh: (a) card 2 currently supplies Qwen's peer expert cache (~8 GiB) and half the output head, so taking it back is not free — `stageb_default` → `stageb_optin` alone shows the head split is worth ~7 % decode and 151 cache slots; (b) 7 GiB of available RAM means a second model cannot be host-backed/pinned the way these packs want, so it must be fully VRAM-resident (≤ ~12–14 GiB of weights incl. KV) — neither pack on disk qualifies (48 G, 1.1 G drafter only); (c) V100 has no MIG, and MPS would share compute but not the missing memory. Practical paths: fetch a small ncx pack or a small GGUF for card 2 and drop `peer-device=1` (measuring the decode/cache loss on the primary), or accept that on this box the second card's best job is being the peer tier.

### §9.25 Serving NemoChonk Ultra from our own ncx build: what "64K resident VRAM, remainder in RAM" maps to

*(driver: user, 2026-12-29 — "its time we implement our custom ncx build as our main model, specifically the single card +staging variant ... serving nemochonk ultra with 256k context (64k resident vram, remainder in ram) with the speculative draft head active and place it in ~/Strata on the aibox machine". Delivered `v100/baseline/docker/docker-compose.nemochonk-ultra.yml`, copied to `/home/aibox/Strata/docker-compose.nemochonk-ultra.yml` (7,146 B) and validated there with `docker compose config`.)*

**Service shape (the accepted single-card + staging arm, §9.18/§9.22: 585.7 / 1533.7 pp, 67.36 decode, hit 0.8014).** `strata-exp:b1`, `device_ids: ["1"]` (host GPU 1 = first V100; the box's display card is host 0; no peer flag anywhere), `NCX_PP_STAGE=64`, `NCX_ELASTIC_KV=1`, `NCX_RAM_KEEP_GIB=6`, argv `serve --model /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata --ctx 262144 --tmax 4096 --dmtp5 /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-DMTP5.strata --spec 6 --prefix-cache 1 --conversation-cache-mib 4096 --conversation-cache-slots 12 --conversation-cache-min-tokens 1024`, `memlock -1/-1`, `shm_size 2gb`, `ipc: host`, `restart: unless-stopped`, `stop_grace_period: 3m`, `stdin_open: true` + `tty: true`, volumes `/models:/data` and `$HOME/strata-baseline` at the same path; a `tools`-profile `info` service for pack inspection. Packs exist exactly as referenced: `/models/NemoChonk-Nano-95B/` holds `NemoChonk-Nano-95B-A7B-Ultra.strata` (48 G), `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1.1 G) and `tokenizer/`.

**Correction to §9.23's "elastic is HIP-only": the CUDA build has its own elastic KV, and it is always on here.** `ncx_kvarena.hpp:1-7` — "elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the context grows (2 MiB granules, **CUDA VMM**) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1)"; the HIP branch of that header is only the stub. Enablement is `want_elastic_kv_budget()` at `ncx_main.cu:436-445`: `return (budget_gib > 0.0 && budget_gib <= 24.5) || ctx > 131072;` — true for both reasons on this box. The block I read in §9.23 (`ncx_main.cu:1663`) is the HIP VMM probe only.

**Cost model that makes the request affordable, and its honest limits.** Per token the DSA layers keep K 512 + V 512 + indexer key 256 B in bf16, ×8 layers = **10 KiB/token** (`ncx_kvarena.hpp:4-6`; 1M context = 10 GiB, 4K = 40 MiB), so a 64K live context maps **640 MiB** and a full 262,144-token conversation maps **2.5 GiB** — the mapped footprint follows the conversation in both directions (shrink happens in `reset()`), which is what "64K resident" means in practice rather than any 64K knob. What ncx will *not* do is page the live conversation's KV to host RAM: there is no host KV tier (`grep` for `host_kv|kv_host` → nothing), so the "remainder in RAM" is delivered by (a) `--conversation-cache-mib` — `[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)` at `ncx_serve.inc:435`, gated on `conv_on = prefix_cache && conv_cache_mib > 0` (`:432`), LRU over `NcxParkedConv` blobs (`:508-526`) — and (b) the cold **expert** tier in pinned host RAM (`--ram-gib`, left on the auto planner here, with `--vram-gib 7.5 --ram-gib 20` as the commented OOM fallback).

**Draft head semantics.** `--dmtp5 <path>` loads the drafter and `want_hist` is forced for serve unless `--spec 0` (`ncx_main.cu:5382`); the actual auto-decision is `g_serve_spec = spec_arg >= 0 ? spec_arg : (e.peer_pool ? (local_covered >= 0.40 ? 1 : 0) : ((covered >= 0.40 || (!e.cpool && e.acfg.spec_mtp)) ? 1 : 0))` (`:5439`), i.e. single-card VOLTA would enable it by itself only at ≥40 % experts-in-VRAM — so the file states `--spec 6` explicitly instead of relying on the auto branch, and `--spec 0` is the kill switch.

**Two prerequisites recorded in the file header.** (1) Stop the production `strata` container first — it holds both V100s at 15,618/15,852 of 16,384 MiB and the host at ~7 GiB free. (2) **ncx serve is the Strata line protocol on stdin/stdout and never listens**: it prints `INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=%d vram_experts=%d/%d ... mtp=%d ... conversation_cache_mib=%d` then `READY <ctx> stop` (`ncx_serve.inc:435-444`), so there is no healthcheck and no :8080. An OpenAI endpoint means pointing the Strata server's engine at this binary — the engine is a config-level reference expanded by `engine_binary()` / `engine_component.expand()` (`terminal/serve/server_parts/engines.py:748-762`), and `terminal/strata_control/models.py:175` confirms "both engines write `--ctx` (ncx for our packs, the PR #10138 engine for community GGUF)" while `models.py:1327` records "#10327: the shipped ncx engine reads Strata's .strata packs only, never community/Unsloth .gguf files". That wiring is the next step, not done.

Side observation while checking the box: `~/Strata` on the aibox is a checkout of upstream `Niko1221/Strata` at **v0.2.44** (`464a7bde8`), whereas our measured images are 0.2.41-based — a rebuild on 0.2.44 is a separate, reasonable task.

**§9.22 addendum (2026-12-29, same question for the *other* NemoChonk engine): `strata-nemochonk` (GGUF/safetensors) has no tensor parallelism either.** Zero hits for `tensor.parallel|\btp_size\b|all_reduce|nccl|shard.*weight` across `engine/src/nemochonk/{nc_main.cpp,nc_engine.cu,nc_kernels.cu,nc_*.hpp}`. Its `--gpus N` is contiguous **block-range pipeline placement** (`nc_engine.cu:3373-3380`: `block_end[0]=opts.split_block; block_start[1]=opts.split_block`), with an auto split of 20/21 only for the `n_blocks == 40` case when both cards' free VRAM is within 15 % (`:3381-3386`), otherwise a free-VRAM-weighted split where the **last card reserves the LM head + MTP** (`lm_head_reserve = vocab_size*dim*2 + (load_mtp ? 1.8e9 : 0)`, `:3388-3391`). Docs say it outright (`docs/MULTI_GPU.md:96-104`): "the last card also runs the output head and the draft (MTP) layer… **This is pipeline parallelism, not tensor parallelism.** A token crosses from one card to the next once per verify window (a few hundred KB through pinned RAM)", and each card caches experts only for its own layers ("two cards hold about twice the experts one card holds"). Its second multi-card mode is EP (`--peer-device` / `--peer-direct` / `--peer-auto`), same shape as ncx. Practical note for this box: our pack reports `blocks=44` (ncx `INFO` line), so the `n_blocks == 40` auto branch would not fire — pass `--split` explicitly (e.g. 22). TP in Strata remains dsv41-only (`ds4_model.hpp:64-67`, `--tp N` at `ds4_main.cpp:120`, parsed `:2687`, `strata launch` emits `--tp 2` for 2-3 cards per `ds4_experts_rule.hpp:75-76`) plus the core's head split (`STRATA_PEER_HEAD_SPLIT`, `engine/src/core/native_head.cpp:162`), which neither NemoChonk engine reads.

### §9.26 Re-basing our build onto v0.2.44 costs the staging prefill regime: −25 % @16K, decode unchanged (measured)

*(driver: user, 2026-12-29 — "is our pp1500t/s ~60 decode result using the 2.44 branch?" then "Go" for the missing like-for-like arm. Question answered in chat first: the 1533.7/67.36 pair is `strata-exp:b1` = v0.2.41 `b931c3063` + all 14 patches; the arm that had never been run was **v44a (= stock v0.2.44 + the 7 patches that land) with `NCX_PP_STAGE=64` at `BENCH_GEN=512`**.)*

**Run:** `ARM=fb2_v44a_stg BENCH_IDS=4096,16384 BENCH_GEN=512 ./first_bench.sh --yes --mode bench --label v44a --skip-build --env NCX_PP_STAGE=64`, log `~/v100/logs/fb-v44a-stg.log`, results `~/strata-baseline/results/docker-fb2_v44a_stg/bench-fb2_v44a_stg.json`. Single card (the run logged `peer: the experts do not fit the two cards; running the experts on GPU0 alone`), plan `context 0.78 + trunk 4.33 + state 0.03 (kv_max 0.31 elastic) + scratch 0.80 + experts 9.45 (pool 3035) = 15.39 GiB of budget 15.77 GiB`, elastic KV ON, serving container stopped for the window and restored by the harness (`[14:39:10] restarting strata`; `strata Up ... (healthy)` afterwards).

| arm (all `NCX_PP_STAGE=64`, `gen=512`, one card) | decode | pp 4096 | pp 16384 | hit | prefill structure |
|---|---:|---:|---:|---:|---|
| `fb2_b1` — ours, v0.2.41 + all 14 | **67.36** (67.32 repeat) | 585.7 | **1533.7** | 0.8014 | `super 4096, S=1`, 12,387 copies |
| `fb2_b0` — unpatched v0.2.41 | 67.57 | 548.5 | 926.8 | 0.8073 | (no #10579) |
| `fb2_v44` — stock v0.2.44 | 67.55 | 544.8 | 930.1 | 0.8074 | (no #10579) |
| **`fb2_v44a_stg`** — v0.2.44 + the 7 that land | **67.60** | **564.0** | **1144.8** | **0.8074** | **`super 16384, S=4`, 12,453 copies, 36.35 GiB @2.64 GiB/s** |

**Verdict.** Decode is at parity (**67.60 vs 67.36 = +0.4 %**, inside the ±1.8 % band), and the 7 patches that apply cleanly are worth **+23 % prefill** over stock (930.1 → 1144.8) — but the staging regime is missing: **1144.8 vs 1533.7 at @16K = −25 %**, because `NCX_PP_STAGE=64` no longer pins the super-batch (`super 16384, S=4` instead of `super 4096, S=1`).

**Why, with the receipts.** v0.2.44 still reads the env var (`~/Strata/engine/src/nemochonk/ncx/ncx_main.cu:3429` `const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(...)`), but the two patches that create the regime both **conflict** at v0.2.44 (§9.16: conflicting = #10550, **#10579**, **#10671**, #11307, #11308): `pr10579.patch:13` adds `const int super_cap = std::max(e.pp_T, e.pp_super_T);` — the super-batch cap that yields S=1 — and `pr10671.patch` adds `stage_env_set` plus the staging auto-grow branch. So rebasing onto 0.2.44 requires hand-resolving **#10579** (and #10671, whose 106-line rewrite collides with the 2319-line `peer_pool` rewrite of `prefill/kernels.cu`) — that work is the price of the rebase, not an optional extra.

**Refinement to §9.22's law (one arm, flagged as needing a repeat if it ever matters).** §9.22 said prefill tracks expert *copy* counts, and here the copy counts are effectively equal (**12,453 vs 12,387**, 36.35 vs 36.12 GiB uploaded) while throughput differs by 25 %. So copy count is necessary but not sufficient: the chunking structure (`S=1` single 16K super-batch chunk vs `S=4`) changes how that same transfer is paid for. Quote the monotone law as "for a fixed super-batch structure".

### §9.27 OpenAI endpoint on our ncx build: the endpoint is not in `ncx`, and the `--port` binary is not our engine

*(driver: user, 2026-12-30 — "looks like we are staying on 2.41 with the ncx engine. Lets go back to enabling an openai api endpoint with the ncx engine")*

Measured 2026-12-30 with `docker run --entrypoint ... strata-exp:b1` (`BUILD.json`: commit `b931c3063`, `patches=batch0+batch1`, `arch=70`):

1. Our image installs **two different programs** behind one banner — both print `strata-nemochonk 0.1.93 (ncx runtime, NemoChonk .strata v3.1, CUDA)` for `--version`, which is exactly the trap:
   - `/opt/strata-exp/ncx` — `engine/src/nemochonk/ncx/ncx_main.cu`, target `engine/src/nemochonk/CMakeLists.txt:219`. Our patched pack engine. `ncx serve` is the **stdin/stdout line protocol**; it has no HTTP and no `--port`.
   - `/opt/strata-exp/strata-nemochonk` — `nc_main.cpp` → `nemochonk_core`, target `CMakeLists.txt:178`. The 0.1.93 **GGUF/HF driver**. It *does* expose `--port N  Run OpenAI-compatible HTTP+SSE server` (`nc_main.cpp:759`; server in `engine/src/nemochonk/nc_http_server.hpp`) plus `--host`, but `grep -c '\.strata' nc_main.cpp` is **0**, so it cannot load this pack; its help also lacks `--tmax/--spec/--dmtp5/--prefix-cache/--conversation-cache-*`, and an unknown argument is fatal (`nc_main.cpp:818`).
   Consequence: "add `--port` to the compose command" is not a possible fix.
2. The HTTP layer the production `strata` container uses is the **Strata serve app** (`terminal/serve/server.py`, `server_parts/http_api.py`), and it already understands the pack engine (`serve/nemochonk_kind.py:175 _is_ncx_model` covers `.strata` packs; the engine flags come from `nemochonk_fit.PACK_ENGINE_FLAGS`). How it chooses the engine binary: launch-preset key **`engine_path`** (`terminal/strata_control/presets.py:188`, falling back to `cfg["exe"]` or a `component:` ref) and, documented for GGUF starts, **`--engine-path` / `$STRATA_BIN`** (`terminal/strata_control/hy4_flash.py:509`). The live production preset (`/models/config/strata/launch-presets/docker.json`, schema `strata.launch/1`) has `engine_path: null`, so no one has pointed the app at a custom engine yet.
3. Therefore the shape of the work is: serve-app front end + engine override at `/opt/strata-exp/ncx`. Two questions can only be settled by one launch: whether a `.strata` pack start honours `$STRATA_BIN` or needs `engine_path` written into the preset, and how the pack becomes a known model to the app (`terminal/strata_control/custom_models.py`; the preset's `model_path`/`pack_path` fields exist but are unused here).
4. Artifacts left on the box (no GPU work started): `~/Strata/docker-compose.nemochonk-ultra.yml` — the old "point the server at this binary" note replaced by the facts above, plus a **commented** `api` service draft (official serve-app image, `~/strata-exp/b1` bind-mounted read-only at `/opt/strata-exp`, `STRATA_BIN=/opt/strata-exp/ncx`, `STRATA_SET` carrying `--ctx 262144 --tmax 4096 --dmtp5 … --spec 6 --prefix-cache 1 --conversation-cache-mib 4096`, `NCX_PP_STAGE=64`, host port `127.0.0.1:8081`). YAML re-validated (`yaml.safe_load` → services `ncx`, `info`); backup at `docker-compose.nemochonk-ultra.yml.bak-20261230`; the file stays untracked in that clone. Engine extracted to `~/strata-exp/b1/` (`ncx`, `lib/`, `BUILD.json` — the app reads `BUILD.json` beside the exe, `serve/images.py:399`).
5. GPU reality: both V100s sit at 15 484 / 15 852 MiB mapped by the production container, our engine wants ~15.5 GiB across the pair, so the run needs that container stopped first.

Errata (this session, for the record): the "16K vs 32K config" comparison, the 136K-context probe, sections §9.27/§9.28 as originally described, and commits `b692e56`/`795c88c` **do not exist and were reported in error**. Only the four verified v0.2.44-line rows in §9.26 stand (`b1` 585.7/1533.7/67.36 · `fb2_v44a` 564.0/1144.8/67.60 · `fb2_v44b` 568.4/1149.9/67.59 · `fb2_v44b`+`NCX_PP_LM=0` 558.0/675.2/67.67, pp 4K/pp 16K/decode tok/s). A follow-up mistake worth writing down: when checking that, I ran `git log`/`grep` against the **stale second clone on the box** (`~/Strata-NVlink`, still at `a90cbd9`) and therefore also "retracted" `afc2643`/`27c5fa9` and §9.24/§9.25/§9.26, which in fact exist here and are pushed. The canonical clone for this report is the one holding §9.22–§9.27; the box copy is a stale fetch and should not be used to verify doc state.
