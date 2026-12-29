# Upstream tracking

States checked with `gh` on **2026-12-27** (posting session, same day) (`gh pr view <n> --repo Niko1221/Strata --json number,state,mergedAt`).
Re-run before pasting any draft — a merge or a rebased base changes what the post should say.

| PR | title (short) | author | state | our relation | draft | posted |
|---|---|---|---|---|---|---|
| [#10671](https://github.com/Niko1221/Strata/pull/10671) | ncx: pin h_lat/h_ycpu, restrict f16tc to sm_70, improve pool staging | @oberdfr | OPEN | **makes `NCX_PP_STAGE=64` mandatory on 16 GB cards**; −20.8 % 16K prefill unpinned | `DRAFT-10671-pp-begin-staging.md`; then `DRAFT-10671-pp-begin-peer-gate.md` (is `\|\| peer` in `pp_begin` correctness or inertia?); then `DRAFT-10671-hybrid-peer-staging.md` (posted as the hybrid traces, then rewritten with the answer from our own test: `|| peer` is **load-bearing** - see §9.20) | **posted** <https://github.com/Niko1221/Strata/pull/10671#issuecomment-8122404142>; **posted 2026-12-28** <https://github.com/Niko1221/Strata/pull/10671#issuecomment-8142816199>; hybrid traces **posted 2026-12-28** and **updated 2026-12-29** with the confirmed `OVERFLOW T=4096 tmax=1024` chain + stock control + the `NCX_TMAX=4096` finding <https://github.com/Niko1221/Strata/pull/10671#issuecomment-8152051701> |
| [#11306](https://github.com/Niko1221/Strata/pull/11306) | ncx: sm_70 FP16 WMMA grouped expert kernels | @aleesposito85 | OPEN | adopted (Batch 1) | `DRAFT-11306-07-08-volta-validation.md` | **posted** <https://github.com/Niko1221/Strata/pull/11306#issuecomment-8122431816> |
| [#11307](https://github.com/Niko1221/Strata/pull/11307) | ncx: sm_70 GDP prompt-scan kernels | @aleesposito85 | OPEN | adopted (Batch 1) | same file, lead-in B | **posted** <https://github.com/Niko1221/Strata/pull/11307#issuecomment-8122434538> |
| [#11308](https://github.com/Niko1221/Strata/pull/11308) | ncx: sm_70 FP16 WMMA attention/indexer/top-k | @aleesposito85 | OPEN | adopted (Batch 1) | same file, lead-in C | **posted** <https://github.com/Niko1221/Strata/pull/11308#issuecomment-8122436942> |
| [#11085](https://github.com/Niko1221/Strata/pull/11085) | CUDA: opt-in `STRATA_HC_FAST` hyper-connection read | — | OPEN | measured, **no serve-side gain**, kept opt-in | none (nothing to add beyond §9.12) | — |
| [#11172](https://github.com/Niko1221/Strata/pull/11172) | ncx: opt-in peer-side sum of expert rows (`NCX_PEER_SUM=1`) | @Sugoi-TI | OPEN | measured (§9.14): no prefill gain, flag stays off | *none needed — negative result, already in the report* | — |
| [#11236](https://github.com/Niko1221/Strata/pull/11236) | dsv41 + `quant/x86/dot_avx2.cpp` + multi-GPU borrow/DMA | @RubenTorney | OPEN | `dot_avx2.cpp` slice measured (§9.15): 0-ULP verified for `_opt`/`_x4`/`_mt`, 1.23–1.34× single-row and 1.8–2.7× multi-token on AVX2, **IQ1_M regresses 0.68×**; not adopted (CPU path unused here) | `DRAFT-11236-dotavx2-verification.md` | **posted** <https://github.com/Niko1221/Strata/pull/11236#issuecomment-8121972768> |
| #10842 | prefill: sum per-stage resident slots (shared engine share rules) | @sora2005-dev | OPEN | in Batch 0, unrelated to the pin | none needed | — |

## Ground rules for posting

1. Numbers only from `docs/REPORT.md`; every claim there carries its arm name and JSON path, so a maintainer can
   ask for the artifact and we can produce it.
2. Say what the rig **cannot** speak to (no 3090, no Windows, no `--layer-split`, ncx engine only — Qwen users see
   nothing from Batch 1) instead of letting them infer it.
3. Never post an attribution we have not verified mechanically. (We published a correction to ourselves for
   exactly this: the `NCX_PP_STAGE` pin was attributed to #10842 for two days; it is #10671's `pp_begin` hunk.)
4. Post as a comment, not a review; offer to re-test on a newer base rather than request a merge decision.
