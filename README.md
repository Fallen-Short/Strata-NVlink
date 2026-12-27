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

Status: **Batch 0 + Batch 1 adopted for eval work; Batch 2 closed (no serve win); Batch 3 not attempted.**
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

## Layout

| path | contents |
| --- | --- |
| `docs/REPORT.md` | the full working report: auditable PR filter, overlap analysis, difficulty batches, harness design, and every arm measured (§1–§9.12) |
| `docs/CHECKPOINT-BATCH01.md` | the parked Batch 0/1 arm: numbers, parity gate, one-page reproduction |
| `v100/` | the patch kit — `files/` (14 modified files), `patches/pr<N>.patch`, `batch0_cumulative.patch`, `install.sh`, `MANIFEST.md` |
| `v100/series/` | the same content as `git am`-able commits + `PROVENANCE.md` (sha256s, upstream merge status, re-check commands) + `apply_series.sh` |
| `v100/baseline/` | container build/run (`docker/`), benchmark arms (`first_bench.sh`, `bench.sh`, `decode_curve.sh`, `crossover_sweep.sh`), correctness gate (`quality_gate.sh`), serve-side A/B (`hc_serve_ab.sh`, `probe_boot.sh`) |
| `upstream/` | item 3: draft posts and the upstream-tracking status table |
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

## Repo vs live copies

This repo is the shareable source of truth. The working kit is `v100/` on the workstation and
`~/v100` on the box; sync with `rsync -a --exclude logs --exclude results v100/ box:~/v100/` and keep the box's
`~/strata-baseline/results/` as the only place measurements live.
