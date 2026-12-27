# Credits and provenance

**Everything that computes in this repository is other people's work.** Strata-NVlink adds measurement, patch
glue and scripts; it contains no inference engine, no kernels and no model of its own.

## Upstream

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — *"Big AI models on any consumer hardware: one-click
  install for Windows / Linux / Mac. Strata inference engine supports all Intel, AMD, Nvidia and Apple hardware."*
  Copyright **Niko1221 and the Strata contributors**, MIT License (`LICENSE`), third-party notices in `notices/`.
- This repo is **not a fork of the engine's source tree in the build sense** — it is a pinned external kit:
  upstream commit **`b931c30634583e5db46bb8ef95433b13d588c249`** (v0.2.41) plus public pull requests applied on top,
  kept outside the engine tree. Nothing here is affiliated with or endorsed by the upstream project.

## The 14 pull requests this kit is built from

Every gain quoted in `README.md` / `docs/REPORT.md` belongs to the person named here, on their hardware and their
model; our contribution is re-measuring them on 2× V100-SXM2-16GB and reporting where they do and do not hold.

| PR | author | state | adopted here |
|---|---|---|---|
| [#10547](https://github.com/Niko1221/Strata/pull/10547) | `@ibbobud` | closed | Batch 0 (Pascal DP4A X8 trunk prefill) |
| [#10550](https://github.com/Niko1221/Strata/pull/10550) | `@ibbobud` | open | Batch 0 (Pascal `trunk_dp` / `expert_i8=2` defaults) |
| [#10671](https://github.com/Niko1221/Strata/pull/10671) | `@oberdfr` | open | Batch 0 — also **the PR whose staging auto-grow forces our `NCX_PP_STAGE=64` pin** (`upstream/DRAFT-10671-pp-begin-staging.md`) |
| [#10779](https://github.com/Niko1221/Strata/pull/10779) | `@Alon-W` | open | Batch 0 (GDN 0-ULP streaming q4 loads) |
| [#10840](https://github.com/Niko1221/Strata/pull/10840) | `@yarik1390` | open | Batch 0 (Blackwell grouped-kernel GPU probe) |
| [#10842](https://github.com/Niko1221/Strata/pull/10842) | `@sora2005-dev` | open | Batch 0 (per-stage resident-slot sum for default CPU prefill share) |
| [#10969](https://github.com/Niko1221/Strata/pull/10969) | `@wronglebowsk` | open | Batch 0 (fused Q/K prep → sm_75 GDN tensor-core scan) |
| [#11085](https://github.com/Niko1221/Strata/pull/11085) | `@router0mail` | open | Batch 2 (`STRATA_HC_FAST`) — bit-exact parity confirmed, **no served-side gain on our config** (§9.12) |
| [#11172](https://github.com/Niko1221/Strata/pull/11172) | `@Sugoi-TI` | open | Batch 3 — **not tested yet** |
| [#11187](https://github.com/Niko1221/Strata/pull/11187) | `@Burntgogi` | closed | Batch 0 (`ev_promo` wait before non-decode pool steps) |
| [#11246](https://github.com/Niko1221/Strata/pull/11246) | `@jmbeier-git` | open | Batch 0 (Q4_K/Q5_K gate-up + Q4_K down on fused prompt kernels) |
| [#11306](https://github.com/Niko1221/Strata/pull/11306) | `@aleesposito85` | open | **Batch 1** — sm_70 FP16 WMMA grouped expert kernels |
| [#11307](https://github.com/Niko1221/Strata/pull/11307) | `@aleesposito85` | open | **Batch 1** — sm_70 GDP prompt-scan kernels |
| [#11308](https://github.com/Niko1221/Strata/pull/11308) | `@aleesposito85` | open | **Batch 1** — sm_70 FP16 WMMA attention / indexer / top-k |

Batch 1 alone is `+7.7 %` prefill at 4K and `+96.2 %` at 16K on our box, and `@aleesposito85`'s PR body explicitly
says the Golden-36 KLD check "was not run" — our greedy-parity result fills that gap and is written up in
`upstream/DRAFT-11306-07-08-volta-validation.md` for them to use or ignore as they see fit.

## Models and drafter artifacts we benchmark

Distributed by upstream under their own licenses (texts in `notices/`); we only run them.

- **DFlash 2 drafter code** — `tjm8874` (MIT) — `notices/DFLASH2-TJM8874-MIT.txt`
- **Inkling-2-Mini-DFlash2 drafter weights** — Apache 2.0 — `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`
- **Qwen4-35B-A3B tokenizer / chat-protocol reference files** — Apache 2.0 — `notices/QWEN4-35B-A3B-APACHE-2.0.txt`
- **NemoChonk-Nano-95B-A7B-Ultra** — third-party pack, used at the pinned pack commit recorded in
  `v100/baseline/docker/docker_run.sh` / the compose file (`pack_commit 367d1774…`); consult its own model card
  for author and license before redistributing anything derived from it.

## Our own bits

The bench/build/parity harness, the arm bookkeeping, the `git am` series, and both the good and the wrong
conclusions in `docs/REPORT.md` are ours, and every claim carries the arm name and JSON path that produced it —
including the published correction where we attributed the `NCX_PP_STAGE` pin to #10842 for two days when it is
#10671's `pp_begin` hunk.

## If you use this kit

- Credit upstream Strata and the PR author(s) whose behaviour you are benefiting from — the tables above tell you
  exactly who did what.
- Re-measure on your own hardware before quoting our numbers; the two most surprising results here (the 21 %
  staging penalty and the +96 % at 16K vs +7.7 % at 4K) are both rig-specific in magnitude.
- `LICENSE` and `notices/` are copied from upstream so modified engine sources stay in compliance.
