# Strata-NVlink

> **Fork / companion kit of [`Niko1221/Strata`](https://github.com/Niko1221/Strata)** — "Big AI models on any
> consumer hardware". Copyright **Niko1221 and the Strata contributors**, MIT-licensed (`LICENSE`, third-party
> items in `notices/`). This repo contains **no engine, kernels or model of its own**: it is upstream Strata
> pinned at [`b931c3063`](https://github.com/Niko1221/Strata/tree/b931c30634583e5db46bb8ef95433b13d588c249)
> (v0.2.41), **14 public upstream pull requests** applied on top (every diff is its author's work —
> [`CREDITS.md`](CREDITS.md) names all 14), and our own bench/build/parity scripts plus notes. Every throughput
> number below is upstream contributors' work, re-measured on our hardware. Not affiliated with or endorsed by
> the upstream project.

Everything measured and built to run [`Niko1221/Strata`](https://github.com/Niko1221/Strata) well on a
**2× Tesla V100-SXM2-16GB (sm_70, SXM2 NVLink)** rig: which upstream PRs matter, the patch kit that applies them,
the container/benchmark harness that measures them, and the numbers that decide whether a batch is worth adopting.

Status: **Batch 0 + Batch 1 adopted for eval work; Batch 2 closed (no serve win); Batch 3 closed — `#11172`
measured with no gain, flag stays off — and four parked** — `#10548` needs serve-path code that post-dates
`BASE`, `#10635` needs a 4-card P2P layer split, `#11316` is the layer-split session path we do not run,
`#10694` conflicts upstream (triage with evidence: `docs/REPORT.md` §9.13; the measurement: §9.14).
Working model today is Qwen3.8-Flash-Next (UD-IQ2_XS); Batch 0/1 numbers below are on the NemoChonk `Ultra` pack,
which is the target model for the next phase — see `docs/CHECKPOINT-BATCH01.md` for the parked arm and its exact
reproduction.

## Headline numbers (2× V100-SXM2-16GB, NemoChonk-Nano-95B-A7B-Ultra, ctx 32768, gen 128)

| | `base` | Batch 0 + pin | Batch 0+1 + pin | vs base |
|---|---:|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 551.7 | **587.1** | +7.7 % |
| prefill 16384 tok/s | 776.7 | 926.8 | **1523.9** | **+96.2 %** |
| decode tok/s | 59.09 | 60.22 | 60.19 | +1.9 % |

plus two findings that matter more than the averages:

- **`NCX_PP_STAGE=64` is mandatory with Batch 0.** Without the pin, PR **#10671**'s staging-slot auto-grow collapses
  the 16K super-batch from `S=4` to `S=1` and costs **−20.8 %** on prompts over 4096 tokens (615.0 vs 926.8).
  With it, the same patch set is **+19.3 %**. One `--env`, no rebuild. (`docs/REPORT.md` §9.3–§9.5; the draft to
  post upstream is `upstream/DRAFT-10671-pp-begin-staging.md`.)
- Batch 1's gain is **compute, not the link**: expert traffic is byte-identical (36.15 GiB / 12,387 copies), only
  wall time halves (17.15 s → 10.22 s). So long-document ingestion gets ~2× and conversation latency is unchanged.
  Greedy parity vs Batch 0 is **bit-identical** (`quality_gate.sh`, md5 `f3fd7874c1d239839198ae9e3d1867be`).

Noise floor measured here: ±1.8 % on the 16K number, ±0.2 % on 4K, ±0.1 % on decode. Nothing under ~2 % on the
long-prompt number is a result.

## Tested releases (upstream ships 2–3 releases a day)

**Every number above describes upstream `v0.2.41` (`b931c3063`) — that single commit is [`BASE`](BASE).** Later
releases have been run through the apply step of our drift ladder, not built:

| upstream | our patch series (14 commits, one per PR) | built / parity / bench? |
|---|---|---|
| `v0.2.41` = `BASE` | **applies 14/14** | **yes — this is where the numbers come from** |
| `v0.2.42`, `v0.2.43`, `v0.2.44` (latest), `origin/main` tip | **applies 5/14; #11187 rejected** at `ncx_main.cu:4007` | no — never built or measured on those bases |

So the honest summary is: *ten of our eleven Batch 0 PRs still land on today's release, one needs re-exporting, and
nothing newer than v0.2.41 has ever been measured here.* Full table, per-release commits, and what would change if
you did re-prove them: [`TESTED-RELEASES.md`](TESTED-RELEASES.md).

## Layout

| path | contents |
| --- | --- |
| `docs/REPORT.md` | the full working report: auditable PR filter, overlap analysis, difficulty batches, harness design, and every arm measured (§1–§9.12) |
| `docs/CHECKPOINT-BATCH01.md` | the parked Batch 0/1 arm: numbers, parity gate, one-page reproduction |
| `v100/` | the patch kit — `files/` (14 modified files), `patches/pr<N>.patch`, `batch0_cumulative.patch`, `install.sh`, `MANIFEST.md` |
| `v100/series/` | the same content as **14 `git am`-able commits, one per PR** (`0001..0011` Batch 0, `0012..0014` Batch 1) + `batch3/peersum/` (one PR on top of `b1`) + `PROVENANCE.md` (sha256s, the four hand-merge decisions, upstream merge status) + `apply_series.sh` + `DRIFT-LOG.md` |
| `v100/baseline/` | container build/run (`docker/`, `docker_build.sh --extra-patch` for one-off PRs), benchmark arms (`first_bench.sh`, `bench.sh`, `arms.b3sum.tsv`, `decode_curve.sh`, `crossover_sweep.sh`), correctness gate (`quality_gate.sh`, and `greedy_divergence.py` for the deliberately-not-bit-identical flags), serve-side A/B (`hc_serve_ab.sh`, `probe_boot.sh`), and `docker_ab_run.sh` (stops the serving container, pins the sm_70 cards, always restarts it) |
| `upstream/` | item 3: draft posts and the upstream-tracking status table |
| [`BASE`](BASE) | the one upstream commit every number in this repo was measured against — machine-readable, one line |
| [`TESTED-RELEASES.md`](TESTED-RELEASES.md) | which upstream releases our stack actually lands on, and which have never been built |
| `v100/check_base.sh` | "can a newer upstream commit host our patch stack?" — the drift ladder, cheapest step first |
| [`CREDITS.md`](CREDITS.md) | who actually wrote the code behind every number here — all 14 PR authors, per PR |

## Reproduce

On the box (assumes Docker, CUDA 12.8, the Strata model packs under `/models`):

```bash
~/v100/baseline/docker/docker_build.sh --label b1 --patches all   # ~6 min, 41 build steps on 36 cores
~/v100/baseline/docker/run_container.sh --mode serve --label b1
BENCH_IDS=4096,16384 ARM=b1-stage64 ~/v100/baseline/first_bench.sh --yes --label b1 --patches all \
    --skip-build --env NCX_PP_STAGE=64
~/v100/baseline/quality_gate.sh --a strata-exp:b0 --b strata-exp:b1 --ctx 17000   # parity gate, must say IDENTICAL
```

From a clean Strata checkout instead of the images:

```bash
cd Strata-NVlink/v100/series && ./apply_series.sh --branch my-arm   # git am, refuses a dirty/wrong-base checkout
```

Read `v100/baseline/README.md` before running anything — it explains the arm/label/`ARM` naming trap
(`bench` writes to `results/docker-$ARM`, not `results/docker-$LABEL`) and the corpus/parity design.

## Ground rules learned the hard way (all in `docs/REPORT.md`)

0. **Credit the PR author and quote their hardware.** Every win here is somebody else's patch on their own box;
   our job was to check whether it holds on Volta, and the honest answer is sometimes no (§9.12).
1. **Attribute a regression to a hunk, not to a batch.** We published a correction after blaming #10842 for what
   turned out to be #10671's `pp_begin` hunk — `grep -l "NCX_PP_STAGE" v100/patches/*.patch` is a 2-second check.
2. **A patch that adds build flags is a different patch.** `--skip-build` on an un-flagged rebuild silently reverts
   the experiment; `build_core.sh` records labels so a stale binary cannot masquerade as an arm.
3. **Greedy token parity before any speed claim.** `nc_unit_test` without GPU flags is not a correctness signal.
4. **GPU index ≠ the GPU you want** on a mixed box: pin with `NVIDIA_VISIBLE_DEVICES=<V100 UUIDs>`, and a 4 GiB
   card cannot host the session carve (4,203 `ptxas info` lines vs 0 was a log artifact, not a result).
5. **Repeated-control A/B is the only honest serve harness**: per-request decode swings 64–113 tok/s in one arm
   from draft-acceptance noise, so anything under ±2 % on served throughput is unreadable (§9.12).

## How we track upstream (upstream moves daily; our patches do not survive for free)

A GitHub fork is the wrong shape for this problem: our value is a **patch stack that has to be re-proved on each
base**, not a branch of the engine. So the pin is data, not git topology — [`BASE`](BASE) holds the sha, everything
derives from it:

```
main                     ← our kit (scripts, docs, patches). Independent history, never rebased.
v100/series/              ← the canonical patch stack, as `git am` commits, cut against BASE
```

When upstream moves you do **not** update anything. You re-apply and re-prove on the new base, and `BASE` moves
only if the proof passes:

```bash
cd v100 && ./check_base.sh --ref origin/main      # step 1 runs here, in seconds, no GPU, no images
```

| step | cost | catches | who runs it |
|---|---|---|---|
| 1 `apply` (`git am` into a throwaway worktree) | seconds, no GPU | **context drift** — a hunk no longer lands; fails fast, never half-applies | `check_base.sh` |
| 2 `unit` (`nc_unit_test` for sm_70) | ~5 min, GPU box | numeric regressions upstream shipped | printed for the box (`--units` where `nvcc`+`cmake` exist) |
| 3 build (`docker_build.sh --label chk-<shad> --ref <sha> --patches all --smoke`) | ~6 min | toolchain / API drift | printed for the box |
| 4 **parity** (`quality_gate.sh` vs the accepted image) | ~5 min | **semantic drift that compiles — the only dangerous kind** | printed for the box |
| 5 bench (`first_bench.sh`, `NCX_PP_STAGE=64`) | ~8 min | perf regressions, ±1.8 % resolution | printed for the box |

Rules that make this survivable:

1. **Never let step 1 substitute for step 4.** A series that still applies on a new base is the exact shape of a
   silent behaviour change; parity is mandatory before `BASE` moves.
2. **Track the 6 PRs we depend on with `gh`, not with fetches** — `upstream/STATUS.md` has the loop. When one
   merges, its patch **leaves** `series/` and the series is re-exported; a stale patch that "still applies" is how
   you ship a double-applied change.
3. `apply_series.sh` refuses a dirty checkout or a base mismatch, and `PROVENANCE.md` records sha256 + upstream
   state, so "which patches does this binary contain?" is always answerable.
4. `git remote add upstream` is set (`Niko1221/Strata`) for provenance and diffs. We deliberately **do not** fetch
   upstream into this repo's object store by default — it is 447 MB of engine history we only need on the box.
5. Log every rehearsal in [`v100/series/DRIFT-LOG.md`](v100/series/DRIFT-LOG.md). As of 2026-12-27 the upstream tip
   (`464a7bde8`, 138 commits past our pin) already **rejects** our Batch 0 commit at
   `ncx_arch.hpp:380` / `ncx_main.cu:223` / `ncx_serve.inc:777` — expected, not alarming, but it is why Batch 0
   should be re-exported per-PR so a failure names the PR instead of the batch.

If a fork is wanted on GitHub, the useful shape is: `main` = kit (default branch, honest), plus a pushed
`patch-stack-<shad>` branch opened as a **draft PR upstream**, which turns "did today's release break our stack?"
into a conflict GitHub reports for us. Until that exists, `check_base.sh --ref origin/main` is the same signal
run locally.

## Repo vs live copies

This repo is the shareable source of truth. The working kit is `v100/` on the workstation and
`~/v100` on the box; sync with `rsync -a --exclude logs --exclude results v100/ box:~/v100/` and keep the box's
`~/strata-baseline/results/` as the only place measurements live.
