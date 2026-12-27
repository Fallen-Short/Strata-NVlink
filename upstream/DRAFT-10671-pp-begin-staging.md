# Draft comment — PR #10671 (@oberdfr)

*Paste as an issue comment on https://github.com/Niko1221/Strata/pull/10671 . Nothing is posted yet.*

---

**The staging-slot auto-grow in `pp_begin` costs ~33 % of 16K prefill on a 2×V100-SXM2-16GB rig — and `NCX_PP_STAGE=64` is the whole story**

First: we run this PR in production as part of a Volta patch stack, and your `stage_env_set` branch is the escape
hatch that made the difference, so thank you for leaving that door open. This is a measurement report, not a
"do not merge".

**Rig.** 2× Tesla V100-SXM2-16GB (sm_70, SXM2 NVLink), CUDA 12.8, Linux/Docker, `NemoChonk-Nano-95B-A7B-Ultra`
pack, `ncx bench`, ctx 32768, gen 128, `--peer-device 1`, expert tier on host RAM (43.5 GiB RSS, hit rate 0.7525).
Base commit `b931c3063`. One image per arm; the probe below needed **no rebuild**.

| 16 384-token prefill | tok/s | expert traffic for the prefill | super-batch |
|---|---:|---|---|
| base (`b931c3063`) | 776.7 | 72.29 GiB, 24,774 copies, 3.52 GiB/s | `super 12288, S=3` |
| base + Batch 0 (this PR's auto-grow active) | **615.0** | 144.49 GiB, 49,516 copies, 5.53 GiB/s | `super 4096, **S=1**` |
| **same image** + `NCX_PP_STAGE=64` | **926.8** | 36.15 GiB, 12,387 copies, 2.07 GiB/s | `super 16384, S=4` |

The middle → bottom row is the cleanest part of the table: identical binary, identical pack, only the env var
differs, and the run-to-run spread we measured for this same arm was 1.8 % (910.0 vs 926.8 across two runs of the
same image and env). So **auto-grow vs pinned = 615.0 → 926.8 (+50.7 %)**.

**Why the super-batch collapses.** Auto-grow ("grow dynamic staging slots up to 256 using spare borrowed pool
headroom") takes the scratch region that `pp_lm` needs to hold the whole prompt. With it on, the 16K prefill is
forced into `S=1`: one expert-upload set per 4K chunk, i.e. **2.0× the bytes (144.49 vs 72.29 GiB) and 2× the copy
count** even though the PCIe link is being driven 57 % harder (5.53 vs 3.52 GiB/s). With `NCX_PP_STAGE=64` the
layout leaves room for `S=4`, so the expert set crosses once and traffic drops to a **quarter** of the auto-grow
arm. The same 967 hot slots and the same 33 % eviction appear in both arms — this is lost cross-chunk expert
reuse, nothing else. Decode is unaffected (60.16 vs 60.22 tok/s), and 4K prefill is unaffected
(545.1 → 551.7, +1.2 %, still `S=1` because a single chunk has nothing to batch).

**On a 16 GB card the "spare borrowed pool headroom" is not free.** Our lead card reports ~295 MiB free after
weights, expert pool and session carve; 64 extra staging slots are not spare there, they are borrowed from the
super-batch, and the accounting that decides "spare" does not appear to know that `pp_lm` wants it.

**Three ways you might take this, in order of how little it would ask of you:**

1. **Cap the auto-grow by super-batch headroom** rather than by pool spare alone — e.g. grow only while
   `pp_lm` can still host the current `n_tokens` at `S ≥ 2`, and stop growing when the next slot would break
   the largest pending super-batch. That keeps the win you measured (which we cannot reproduce here, see below)
   without the cliff.
2. **Grow only when it is likely to pay**: `S == 1` prefill calls are where more staging slots help; the
   multi-chunk super-batch path is where it costs. Gating on the chunk plan instead of on VRAM spare would
   capture most of it.
3. **Document `NCX_PP_STAGE` as the Volta/16 GB answer** — one line in the PR body would have saved us a day.
   We now ship `NCX_PP_STAGE=64` as an arm default and would rather keep it than revert the PR.

**What this rig cannot tell you.** Your ABBA numbers were on 2× RTX 3090 (24 GB) + RTX 5070 Ti with
`--layer-split 24` and Qwen4-35B-A3B; we have no layer split, 16 GB cards, and the ncx engine. We also cannot
separate your other hunks (`h_lat`/`h_ycpu` pinning, `aq_two_plane` split by `pp_aliasing`) from the staging
change — only the auto-grow was isolated, by the env flip on one binary. Everything above is about that one
behaviour.

Happy to re-run this on whatever base you push, including with a `pp_lm`-aware cap, on the same box and the same
corpus so the numbers are directly comparable. If it is useful, I can share the arm scripts (container build +
`ncx bench` corpus + greedy parity gate) as a standalone kit.

For reference the whole investigation lives in our arm results:
`results/docker-b0/bench-b0.json`, `results/docker-b0-stage64/bench-b0-stage64.json` and
`results/docker-b0-stage64-full/` (full-corpus re-run of the pinned arm).
