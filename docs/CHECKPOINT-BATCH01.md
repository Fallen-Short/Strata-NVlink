# Checkpoint: Batch 0 + Batch 1 on the V100 box — accepted, then parked (eval-only)

Saved 2026-12-27 UTC. **Nothing in production was changed.** The live chat container (`strata`,
`/home/aibox/strata/docker-compose.strata-v100-dflash2.yml`, restart `unless-stopped`) still runs the shipped
engine `/opt/strata/components/engine/0.1.84-linux-x86_64-cuda-cuda12/strata` serving
`/data/Strata-data/packs/unsloth-ud-iq2_xs` (Qwen3.8-Flash-Next, dflash2 drafting, `--max-context 262144`,
`--peer-device 1 --peer-reserve-mib 600`). This file exists so the accepted NemoChonk config can be picked up
again if later batches don't pay off.

## Why parked

1. **Not bakeable into the live engine.** `grep -a -c` on the shipped 0.1.84 binary: `NCX_PP_STAGE: 0`,
   `STRATA_HC_FAST: 0` (vs `STRATA_SM70_PERF: 1`). The accepted env pin does not exist there.
2. **Different engine and different model.** The accepted arms are `/opt/strata-exp/ncx` (the NemoChonk engine) on
   the `NemoChonk-Nano-95B-A7B-Ultra` pack; production is the generic `strata` engine on Qwen3.8. Batch 0 does
   touch the generic path (`engine/src/prefill`, `engine/src/program`, `engine/include/strata` in
   `v100/batch0_cumulative.patch`), but **that has never been measured on Qwen**.
3. Plan is to move to NemoChonk later; until then the Qwen chat stays on stock.

## What was accepted, with numbers (report §9.5 / §9.6 / §9.7)

Arm `docker-b1-stage64` = Batch 0 + Batch 1 with `NCX_PP_STAGE=64`. Ultra pack, ctx 32768, gen 128:

| | `docker-base` | b0 + env | **b1 + env** | vs base |
|---|---:|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 551.7 | **587.1** | +7.7 % |
| prefill 16384 tok/s | 776.7 | 926.8 | **1523.9** | **+96.2 %** |
| decode tok/s | 59.09 | 60.22 | 60.19 | +1.9 % |
| expert hit / decode bytes / VRAM / RAM | 0.7525 / 9.557 / 15.52 / 43.52 | identical | 0.7531 / 9.470 / 15.53 / 43.53 | — |

Mechanism: identical PCIe volume (36.15 GiB, 12,387 expert copies) with 17.15 s → 10.22 s, so the gain is Volta
tensor-core compute, not the link. Batch 1 is a **prefill** patch set; decode is expert-fetch/KV bound.

Quality gate (`baseline/quality_gate.sh --a docker-b0 --b docker-b1`, ctx 20480, 4 prompts × 96 greedy tokens,
both including the `context_16384` `S=4` super-batch path): `non-finite lines: a=0 b=0`,
`md5 token stream: a=f3fd7874c1d239839198ae9e3d1867be b=f3fd7874c1d239839198ae9e3d1867be`,
**VERDICT: IDENTICAL greedy token streams**. Same logs gave the serve-side number
`prefill_prompt()` on a real 16K prompt: 17.191 s (b0) → 10.283 s (b1) = **1.67×**; short prompts moved <0.5 %;
decode at 16K 40.3 vs 40.4 tok/s.

Batch 0's own story (§9.3/§9.4): without the pin, Batch 0 loses **21 %** on prompts >4096 tokens;
`NCX_PP_STAGE=64` (capping #10671's auto-grown staging slots) turns that into **+19.3 %**. The pin is not
optional.

## Reproduction recipe (box: ssh alias `aibox`, user `aibox`, kit `~/v100`, artifacts `~/strata-baseline`)

Source pin: `Niko1221/Strata` @ `b931c30634583e5db46bb8ef95433b13d588c249` (v0.2.41), CUDA 12 only — CUDA 13
dropped Volta, so a CUDA 13 build has no code for the card.

```
# image (Batch 0 + Batch 1), ~17 h ago build; log ~/strata-baseline/logs/docker-b1.log
~/v100/baseline/docker/docker_build.sh --label b1 --patches all      # -> strata-exp:b1 and strata-exp:b1-b931c3063
#   batch0 = ~/v100/batch0_cumulative.patch (14 files, +179/-58, 39713 B)
#   batch1 = ~/v100/patches/pr11306.patch (15860 B) pr11307.patch (11184 B) pr11308.patch (23814 B)

# serve it (NemoChonk, the accepted config)
NCX_PP_STAGE=64 ~/v100/baseline/run_container.sh --mode serve --label b1 \
    --pack /data/Strata-data/packs/<Ultra pack> ...        # see run_container.sh --help; /models -> /data

# re-measure the accepted numbers (stops strata for ~2.5 min per arm)
NCX_PP_STAGE=64 BENCH_IDS=4096,16384 ARM=b1-stage64 ~/v100/baseline/first_bench.sh --yes --label b1 \
    --patches all --skip-build --env NCX_PP_STAGE=64
# re-run the parity gate (stops strata)
~/v100/baseline/quality_gate.sh --a strata-exp:b0 --b strata-exp:b1 --ctx 20480 --max-prompts 4 --gen 96
```

Artifacts already on the box (verified present 2026-12-27):
images `strata-exp:b1` / `:b1-b931c3063` = 4673089456d1, `strata-exp:b0` / `:b0-b931c3063` = 8636d3a86dd4,
`strata-exp:base` = 739ea53d447e, builder `strata-exp-builder:cu128` = 66f503516ee6.
`strata-exp:b1` `/opt/strata-exp/BUILD.json` =
`ref=b931c3063… commit=b931c3063… patches=batch0+batch1 arch=70 built_by=strata-exp docker build`;
installed binaries `ncx`, `strata-nemochonk`, `nc_unit_test`, `lib/`.
Results: `~/strata-baseline/results/docker-{base,b0,b0-stage64,b0-stage64-full,b1-stage64}`.

## Local artifacts (this repo)

| path | what |
|---|---|
| `v100/batch0_cumulative.patch` | Batch 0 combined against `b931c3063` (byte-identical to what the box has) |
| `v100/patches/pr11306.patch`, `pr11307.patch`, `pr11308.patch` | Batch 1 (byte-identical sizes to the box) |
| `v100/patches/pr11085.patch` | Batch 2 / HC fast path (the one that showed nothing in serve, report §9.12) |
| `v100/files/` | the 14 Batch-0 files at repo-relative paths |
| `v100/checkpoints/batch0-worktree-b931c3063.patch` | export of the *applied* state of `../v100_worktree` (14 files, +179/−58) — verified identical to `batch0_cumulative.patch`, so the worktree holds nothing that is not already in the patch |
| `v100/install.sh` | copies `files/` into a checkout, refuses on HEAD mismatch |

`../v100_worktree` is a detached-HEAD worktree at `b931c3063` with Batch 0 staged (`git diff --cached` = the patch
above). Safe to drop with `git worktree remove ../v100_worktree` — everything is re-creatable from
`v100/batch0_cumulative.patch` + `v100/patches/`.

## Trap list — read before reviving anything on this box

- **GPU index trap.** Cards are `0: Quadro P1000 4 GiB, 1/2: Tesla V100-SXM2-16GB`. Our builds bind GPU index 0 =
  the P1000 and die with `strata generate: session state allocation failed`
  (`STRATA_TRACE=1` → `3717 MiB free after the CUDA context and the weight arena`,
  `the session carve is 1368.9 MiB`; the failing call is `cudaMalloc(session_bytes(...))` at
  `engine/src/program/generate.cpp:9799`). `CUDA_VISIBLE_DEVICES` (even by UUID, even with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`) does **not** move our builds; `NVIDIA_VISIBLE_DEVICES=<V100 UUIDs>` does.
  `baseline/hc_serve_ab.sh` / `probe_boot.sh` select cards by `nvidia-smi --query-gpu=uuid,name,memory.total`
  (>=12 GiB).
- The live chat container runs with `--shm-size 2g` (docker default is 64 MiB); mirror it.
- `--peer-pool --peer-staged` refuses to start on 2×16 GB (report §9.2).
- Serve-side A/B on this box resolves ±1–2 % at best: per-request decode swings 64–113 tok/s inside one arm
  (draft acceptance), and a repeated control arm differed from its first run by 1.2 % (report §9.12). Bench
  noise floor from the bench harness: 1.8 % on the 16K prefill number, 0.1–0.2 % on 4K/decode (§9.5).
- Bench/gate path rules: `--model`/`--pack` must be the **container** path (`/data/...`); `--ctx` must be ≥ the
  longest corpus prompt (`prefill_super: ... exceeds max_ctx`); `nc_unit_test` without GPU flags is not a
  correctness signal; `ncx bench` size list is `--ids`.
- Chat stop windows must be explicit; `hc_serve_ab.sh` / `quality_gate.sh` restore `strata` on any exit via
  `trap cleanup EXIT INT TERM` and wait for `docker inspect` health.

## Revival trigger

When NemoChonk replaces Qwen as the served model, the config to adopt is
`strata-exp:b1` + `NCX_PP_STAGE=64` + `--peer-device 1`, gated by `quality_gate.sh` against the previous image,
and the two things to re-check first are (a) whether `#10671`'s staging auto-grow was fixed upstream (then the pin
may be unnecessary) and (b) whether the pack/ctx you intend to serve is within the 2×16 GB tier limits
(`--peer-staged` refuses here; long-context decode sits at ~40 tok/s and is KV/attention-bound, §9.8/§9.9).
