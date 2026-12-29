# Mistral 5 NemoChonk Nano 95B — V100 baseline

A reproducible **baseline** for this rig, to measure Batch 0 / Batch 1 (`../SM70_V100_NVLINK_OPEN_PRS.md` §7)
against. One commit, one build recipe, one prompt corpus, one arm table. The only thing that changes between
arms is the binary (or a flag).

## What is being baselined

| | |
| --- | --- |
| Model | Mistral 5 NemoChonk **Nano-95B-A7B** (95.2B total / 6.7B active), `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| Runtime | **`ncx`** — `engine/src/nemochonk/ncx/ncx_main.cu`, loads Strata `.strata` v3.1 packs. This is what all three sm_70 kernel PRs (#11306/#11307/#11308) touch. |
| Alternative | Unsloth `UD-Q4_K_XL` GGUF (49.72 GiB) / `Q4_K_M` (55.00 GiB) runs on the `strata-nemochonk` target — the GGUF MXFP4 TC path is #10847 (`STRATA_NC_FP16_TC=1`), not #11306. `build.sh` builds both binaries. |
| Commit | `b931c3063` (v0.2.41) unless `--ref` says otherwise |
| Rig | 2× Tesla V100-SXM2-**16GB** (host GPUs `1,2`, **NVLink NV6** between them) — `nvidia-smi -L` shows a **third GPU**, a Quadro P1000 (`GPU0`, sm_61, 4 GB), which must stay out of every device list — x86 host (how to reach it is kept out of this repo deliberately), **CUDA 12.8/12.9 only** — CUDA 13 has no `sm_70` |
| Build arch | `-DCMAKE_CUDA_ARCHITECTURES=70` (baseline), plus a `70;75;80;86;89;90;120a` multi-arch build as a separate label |
| GPU ids | your compose reserves host devices `1,2` and the container sees them as `0,1` → inside the container `--peer-device 1`. On the bare host, pass whatever `nvidia-smi -L` prints. |

The arch table in main already has a Volta row, so this model **does** run on `sm_70` before any PR
(`engine/src/nemochonk/ncx/ncx_arch.hpp:269-281`): `grouped_f16=true`, `trunk_dp=true`, `expert_i8=2`,
`w1_rows_per_warp=2`, `w2_passes=2`, `default_tmax=1024`, `spec_mtp=true`, `spec_gate=0.0`, `dcut=0.35`,
`cpu_on_pool_frac=0.40`, `cpu_off_pool_frac=0.35`, `measured=true`. Its stated provenance:

> `Tesla V100-SXM2 16 GB (sm_70): FP16 TC trunk (S8_K + S4_K/S3_K) & grouped experts, trunk_dp, Fast Partial-MTP, borrowed PP 4096`
> and the comment above it: `Tesla V100-PCIE-32GB (pool 13761 slots, 99.3% hit, W2P=2, FP16 TC trunk + grouped dp4a PP) PP4096 813.3 / dec 82.25 tok/s`

Use those as sanity brackets for your first baseline run. They were measured on **one** V100-PCIE-32GB with a
13,761-slot expert pool; your rig pools **2× 16 GB = 32 GB** over NVLink through the peer-expert path, so the
total expert residency budget is the same and 813 tok/s prefill @ 4096 / 82 tok/s decode is the right bracket
(plus NVLink peer-traffic cost, so a few % off is normal). A 3-5× gap means the tiers are mis-planned — check
`expert_hit_rate` in the bench JSON first, and that no sm_61 card was ever in the device list.

## Layout

```
v100/baseline/
  build.sh          # one labeled build: --ref <commit> --patches none|batch0|batch1 --arch 70|all
  make_prompts.py   # tokenises the fixed corpus with the pack's own Tekken v15 tokenizer -> prompts.json
  bench.sh          # arm matrix: ncx bench / kbench / gen / golden, N interleaved rounds
  summary.py        # merges results/<label>/*/r*/ into a table with % deltas + parity verdicts
  arms.example.tsv  # the arm table format
  docker/           # the `strata-exp` image: Dockerfile, entrypoint.sh, docker_build.sh,
                    # docker-compose.strata-exp.yml, run_container.sh (one-command bootstrap)
  corpus/           # prompts.json (created by make_prompts.py)
```

Results live in `~/strata-baseline/results/<label>/<arm>/rN/` and the binaries in `~/strata-baseline/bin/<label>/`.

### Storage layout on the V100 box

The NVMe is for model weights only; everything the harness writes stays on the SSD in your home directory:

| what | host path | container path |
| --- | --- | --- |
| packs / GGUF / tokenizer folders | `/models/…` (NVMe) | `/data/…` |
| image build trees, prompt corpus, logs, results | `~/strata-baseline/…` (SSD) | `~/strata-baseline/…` (same path, mounted 1:1) |
| the Strata checkout + worktrees | `~/Strata` (SSD) | — |

`/models` is the only thing written to the NVMe, and only by you (downloading a model). Change either side
with `--models-host <dir>` / `--root <dir>` (or the `MODELS_HOST` / `STRATA_BASELINE_ROOT` environment
variables); everything derived (`$ROOT/corpus`, `$ROOT/results`, `$ROOT/logs`, `$ROOT/worktrees`) follows
`$ROOT`.

### Where things run, and the GPU contention rule

The build and every measurement run on the V100 box, and that same box serves this coding agent's own
model on `:8080`. The two V100s are therefore usually holding the agent, and **Mistral 5 Nano cannot run at
the same time**. Stop the agent's model server (or measure when the agent is idle) before any `serve` /
`http` / `bench` / `golden` run. `run_container.sh` reads GPU memory at preflight, names the processes
holding it, and refuses `serve|http|bench` until you pass `--allow-busy`; `keepalive` loads nothing, so it
is always safe.

Connection details (host, user, credentials) are never written into this repo — they live in the
conversation, not in the files.

## 1. Build the baseline

```sh
cd ~/strata-baseline              # or anywhere; scripts are path-independent
~/strata/v100/baseline/build.sh --label base --ref b931c3063 --patches none
~/strata/v100/baseline/build.sh --label b0    --ref b931c3063 --patches batch0
```

`build.sh` refuses a CUDA 13 toolkit (Volta), records `nvcc`/driver/commit/patch state/spill counts and each
binary's sha256 into `bin/<label>/build.json`, and builds `ncx`, `strata-nemochonk`, `nc_unit_test`. It does
**not** touch your running checkout's working tree (it works in a separate git worktree).

Expected Batch 1 effect on this baseline, per the PR authors' own per-kernel timings for one 4,096-token call:
grouped MXFP4 experts `63.7 → 25.1 ms`, GDP prompt scan `28–31 → 8.96 ms`, DSA attention `48.7 → 17.8 ms`.
`ncx kbench` is the tool that reproduces that class of number on your box.

## 1c. Get the model pack (one command)

`ncx` loads `.strata` v3.1 packs only, so the model artifact is `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`
(revision `d3b310494081437ae27c6617e733d733ce43a098`), not a GGUF - the GGUF trees are the separate `strata-nemochonk`
runtime. This rig runs the **Ultra** build (47.22 GiB file, 42.21 GiB of routed experts): the expert tier is larger
than the 32 GB the two cards pool, so the remainder sits in host RAM by `nemochonk_fit.py`'s tiering - which is the
configuration being measured here.

```sh
~/v100/baseline/fetch_model.sh            # Ultra + DMTP5 + tokenizer/ -> /models/NemoChonk-Nano-95B (NVMe)
```

It is resumable (`curl -C -`, or `hf download` when present) and verifies each file's size **and** sha256 against the
pins in `terminal/strata_control/nemochonk_family.py`, so a truncated download cannot quietly become a benchmark.
`--build Compact` (35.53 GiB) is there for smoke tests. `mkdir`/`chown` of `/models/NemoChonk-Nano-95B` needs sudo
once; the container sees this directory as `/data`.

## 2. Build the corpus once

```sh
python3 ~/strata/v100/baseline/make_prompts.py \
        --pack /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata \
        --out ~/strata-baseline/corpus/prompts.json
```

Four fixed prompts, no randomness, all through the model's own chat template (`[INST]..[/INST]`, Tekken v15,
262,144 ids): a retrieval probe, a code probe, a prose probe and a long context prompt (default 16,384 tokens,
`--long 65536` for the 64K arm). On the Nano tokenizer the three short probes render to 185 / 139 / 118 tokens —
the sizes are targets, the actual token counts land in `corpus/prompts.meta.json`, and every arm reuses the same
`prompts.json`, which is the only thing that makes two arms comparable. The 3 short prompts are the decode
samples; the long one is the prefill sample — same shape as the repo's own dual-V100 protocol
(`docs/NVIDIA_V100.md`, "Controlled dual V100-SXM2 (NVLink) qualification").

The corpus builder runs on the **host** and imports the model's own tokenizer code from a Strata checkout
(`terminal/tools/` plus `terminal/strata_control/`), so the box needs a checkout or the docker build's worktree
(`STRATA_SRC=~/strata-baseline/worktrees/docker-<label>`; `run_container.sh` sets it automatically) and the
third-party `regex` module (`sudo apt-get install -y python3-regex`). Missing either looks like "cannot find
nemochonk_tokenizer.py" / `ModuleNotFoundError: strata_control`, which is a setup gap, not a broken build.

## 3. Run the arms

```sh
# quick: baseline vs a patched binary, 2 rounds
NCX=~/strata-baseline/bin/base/ncx NCX_B=~/strata-baseline/bin/b0/ncx \
  ~/strata/v100/baseline/bench.sh --label cmp1 --pack /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata

# or drive it from an arm table
~/strata/v100/baseline/bench.sh --label cmp1 --pack ... --arms arms.tsv
```

The arm table is `name<TAB>binary-or-tag<TAB>extra flags<TAB>extra env`. Both column 3 and column 4 may be
empty, and writing `-` for "none" is also accepted — but be aware of what it used to do: bash's `read` collapses
an empty column, so a row like `base64<TAB>b1<TAB><TAB>NCX_PP_STAGE=64` used to land `NCX_PP_STAGE=64` in the
*flags* column, where `ncx` ignores it as an unknown argument (rc=0, no warning) and the arm silently measures
the default config. `bench.sh` now pads empty columns before splitting, refuses any row whose flags column
contains `KEY=VALUE`, and verifies the result per arm by asking the image itself to print its environment into
`<results>/<arm>/r<N>/env-arm.txt`; a variable that did not land prints `!! ARM-ENV MISSING`. Trust that line,
not the arm table you wrote — an env variable that never reached the process is otherwise indistinguishable from
a knob that does nothing.

Each arm records `nvidia-smi` clocks/power before and after, so a run where a card downclocked is visible
rather than silently averaged in. The published dual-V100 qualification locked clocks
(`200 W / 1020 MHz SM / 877 MHz HBM2`, ECC off, zero throttle events); the command is in `bench.sh --clocks`
output — run it yourself as root, it is not run automatically.

### 3b. Peer splits: the silent single-card fallback, and `PEER_STRICT=1`

If a peer split is requested (`--peer-device`) but the plan cannot hold all experts, the engine prints
`[ncx] peer: peer plan: the two cards cannot hold all experts (experts 42.21 GiB, room 9.38 GiB on GPU0 + 14.56 GiB on GPU1)`
and then **resets the peer and re-plans on one card** (`one_card()`, `engine/src/nemochonk/ncx/ncx_peer_engine.inc:13-31`)
- a run that exits 0 and looks like a two-card measurement. Two Batch 5 arms were mis-labelled this way before we
noticed. With `NCX_PEER_STRICT=1` the same situation is a hard failure (`ncx` exits **6**, measured 2026-12-29 on
`strata-exp:ppp3`: `--peer-pool` => rc 0 with `PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) + GPU0 9.47 GiB
(2965 hot`; `--peer-device` alone => rc **6** immediately after that line).

The drivers therefore honour **`PEER_STRICT=1`** (host env, forwarded as `NCX_PEER_STRICT=1` by `bench.sh`,
`decode_curve.sh` and `docker/run_container.sh`), and `bench.sh`/`decode_curve.sh` also grep every arm's log for
the refusal line and print `!! PEER-REFUSED` plus a `peer-refused` marker file even when the exit code was 0.
Keep `PEER_STRICT` unset for arms that *intentionally* exercise the fallback (e.g. a solo control) - otherwise
they will fail by design.

## 4. Read the summary

`bench.sh` runs `summary.py` at the end. It prints, per arm:

- prefill tok/s at each size, decode tok/s, expert hit rate, VRAM/RAM used, max_ctx (from the bench JSON:
  `prefill_tok_s`, `decode_tok_s`, `expert_hit_rate`, `vram_used_gib`, `ram_used_gib`, `max_ctx`, `tmax`);
- `%` vs the first arm in the table;
- **greedy parity**: 32-token greedy continuations of every prompt (`ncx gen`) byte-compared against the
  first arm — this is the gate for the bit-exact PRs (#11306/#11307 claim bit-identical; #11308's `NCX_MQA_V70`
  claims it too, and #11246/#10779 are the risky ones);
- **golden parity**: `ncx golden` artifacts are stored per arm and md5-compared (the method the arch-table
  comments call "golden md5"). A md5 mismatch is reported, not auto-failed — read the greedy verdict with it.

## 4b. The `strata-exp` image (no CUDA toolchain needed on the box)

**One command**, from nothing but a stock Ubuntu V100 box:

```sh
# from the Orin: ship the harness (this also carries the 13 .patch files)
rsync -av ~/strata/v100 <user>@<v100-box>:~/v100
ssh <user>@<v100-box>
~/v100/baseline/docker/run_container.sh --preflight-only       # check the host, load nothing
~/v100/baseline/docker/run_container.sh                        # build strata-exp:base + keepalive container
~/v100/baseline/docker/run_container.sh --label b0 --patches batch0 --name strata-exp-b0
~/v100/baseline/docker/run_container.sh --mode serve --pack /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata
```

The last one loads the model, so the agent's own server on `:8080` has to be stopped first (see "Where
things run" above).

It checks the host (docker + buildx, driver ≥ 570.26, an `sm_70` card, the nvidia container runtime —
and prints the exact `nvidia-container-toolkit` install block if it is missing), verifies a GPU is visible
inside a CUDA 12.8 container, pulls both base images, clones Strata if `~/Strata` does not exist, builds
`strata-exp:<label>`, starts `strata-exp` (keepalive / serve / http / bench), then verifies
`ncx --version` and runs one `kbench` call. Options: `--pack` (its `tokenizer/` folder is used to build the
prompt corpus), `--models-host`, `--mode keepalive|serve|http|bench`, `--ctx`, `--peer-device`, `--port`,
`--env K=V`, `--volume`, `--skip-build`, `--skip-pull`, `--arch`. See §4c for what the box itself needs.

Same build as `build.sh` (its own git worktree at a pinned commit, `NEMOCHONK_PTXAS_VERBOSE=ON`), but it
does not need CUDA on the host — only a working docker + driver. Build args `ARCH`, `REF`, `PATCHES`,
`COMMIT` land in `/opt/strata-exp/BUILD.json`, which is the arm label that goes into the results table.

`docker/` builds one image named **`strata-exp`**, tagged `strata-exp:<label>` **and** `strata-exp:<label>-<commit9>`,
so a baseline image and a patched image are distinguishable with `docker images strata-exp`.

```sh
~/strata/v100/baseline/docker/docker_build.sh --label base --patches none --smoke
~/strata/v100/baseline/docker/docker_build.sh --label b0   --patches batch0
```

How it works:

- `docker_build.sh` pins the source in `$ROOT/worktrees/docker-<label>` (same commit + patch rules as
  `build.sh`), stages **only `engine/`** into `$ROOT/docker-ctx/<label>` (~100 MB; the standalone
  NemoChonk project reads `engine/CMakeLists.txt` for the version, nothing outside `engine/`), then runs
  `docker buildx build` with two named BuildKit contexts: `--build-context src=<staged>` and
  `--build-context v100=<v100 dir>` (the Dockerfile copies `entrypoint.sh` out of the second one, so nothing
  has to live inside the Strata repo).
- Builder `nvidia/cuda:12.8.1-devel-ubuntu22.04`, runtime `nvidia/cuda:12.8.1-runtime-ubuntu22.04`
  (both tags checked against the registry). Override with `--base-image` / `--runtime-image`; **stay on
  12.x** — CUDA 13 has no `sm_70`. `-DNEMOCHONK_PTXAS_VERBOSE=ON`, and the whole build log is kept at
  `$ROOT/logs/docker-<label>.log` for the spill-line diff between labels.
- Image contents: `/opt/strata-exp/{ncx,strata-nemochonk,nc_unit_test,BUILD.json}` (`BUILD.json` records
  ref/commit/patches/arch). Entrypoint dispatches: any known `ncx` command or `--flag` is exec'd verbatim;
  with no arguments it builds a `serve` command line from `PACK`, `CTX`, `TMAX`, `KV`, `PEER_DEVICE`,
  `PEER_AUTO`, `VRAM_GIB`, `VRAM_GIB1`, `RAM_GIB`, `CPU_EXPERTS`, `PREFIX_CACHE`, `VISION(_MODE)`, `DMTP5`,
  `EXTRA_ARGS`. `ENGINE=strata-nemochonk` switches binaries (`GPUS`, `MTP_DIR`, `MTP_DEPTH`, `PORT`).
  `ncx` has **no HTTP server** — it speaks the Strata serve line protocol on stdin/stdout.
- `docker-compose.strata-exp.yml` keeps your host layout (host devices `1,2` → container `0,1`, `/models` →
  `/data`, `memlock` unlimited, `shm 2g`, `ipc: host`) with `LABEL=` picking the image tag:
  `PACK=/data/... docker compose -f docker-compose.strata-exp.yml --profile bench run --rm exp-bench`,
  also `--profile golden`, `--profile shell`, and a `strata-exp` default serve service.
- Drive the harness against images instead of host binaries:
  ```sh
  ~/strata/v100/baseline/bench.sh --label cmp-docker --pack /data/packs/Nano-95B.strata \
      --docker strata-exp: --arms <file with tags in the binary column>
  ```
  Each arm then runs `docker run --rm <DOCKER_EXTRA> strata-exp:<tag> ...`, arm env becomes `-e`, and
  `DOCKER_EXTRA` defaults to `-v /models:/data -v $ROOT:$ROOT --ulimit memlock=-1:-1 --shm-size=2g --gpus all`
  (the second mount is what lets `--out` paths under `$ROOT` land on the host for `summary.py`).
- Cross-building from this Orin needs `--platform linux/amd64` and is several times slower under emulation;
  on the V100 box omit it. To debug a rebuilt binary without a new image: `STRATA_EXP_HOME=<dir>` is honored
  by the entrypoint, so `-v ./scratch:<same path>` + `-e STRATA_EXP_HOME=...` runs a mounted build.

## 4c. Host requirements for the image path (OS-version independent)

Everything CUDA lives inside the image (`nvidia/cuda:12.8.1-runtime` + our binaries), so the host distro and
whether it has a CUDA toolkit installed are irrelevant. What the host must provide:

- Docker with BuildKit ≥ 20.10 (named `--build-context`); `docker buildx` built in on any modern docker.
- **NVIDIA driver ≥ 570.26** on Linux (CUDA 12.8 floor). Note the horizon: **`580.*` is the last Linux driver
  branch supporting Volta (GVxxx)** — NVIDIA keeps kernel support for it through the product's support
  lifetime (Quadro/RTX-Enterprise 580: full support + critical security through Oct 2028). A V100 rig
  therefore wants to stay on the 580 branch and must not be carried onto a newer branch by a distro upgrade.
- `nvidia-container-toolkit` for `--gpus` / the `device_ids` reservation in the compose files.
  On a short-lived interim Ubuntu release the repo entry for that codename can be missing; install the
  package from the matching LTS codename feed (or the static `.deb`s from NVIDIA) — the runtime hook, not the
  distro, is what matters.
- The `apt-get install` lines in the Dockerfile (builder: `cmake ninja-build python3`; runtime:
  `libgomp1 libnuma1 curl procps iproute2`) resolve against the **image's** Ubuntu 22.04 repos, so a newer or
  interim host release cannot break the build.

Preflight on the box (nothing here is specific to Ubuntu 26.10):

```sh
docker --version && docker buildx version
nvidia-smi --query-gpu=driver_version,compute_cap,name --format=csv,noheader   # 570.26+ and 7.0 expected
docker info 2>/dev/null | grep -i -A2 runtimes                                   # nvidia present
# the real test - GPU visible inside a CUDA 12.8 container, and NVLink between the two cards:
docker run --rm --gpus all nvidia/cuda:12.8.1-runtime-ubuntu22.04 nvidia-smi -L
docker run --rm --gpus all nvidia/cuda:12.8.1-runtime-ubuntu22.04 nvidia-smi topo -m
```

If those pass, `docker_build.sh` and the compose services run unchanged, and the no-build path (the published
`ghcr.io/niko1221/strata:latest-cuda12` image) works for the same reason.

## 5. Gates for accepting a batch on top of this baseline

1. `nc_unit_test` passes on the build (run by `build.sh --test`).
2. Greedy ids byte-identical to `base` for every arm whose PRs claim bit-exactness.
3. `kbench` shows the kernel class the PR targets got faster (not just the end-to-end number).
4. Decode within ±5 % unless the arm's PR claims a decode win (#10779/#11187/#10671 territory).
5. `ptxas` spill lines in the build log not worse than `base` (`build.sh` stores the count).

## Known non-baselines (don't compare against these)

- The `docs/NVIDIA_V100.md` dual-V100 arm table (`base` 1,450 pp / 68.05 decode … `stageb_optin` 1,522.7 /
  90.65) is **Qwen3.8-Flash-Next** `UD-IQ2_XS-v31-Q8` on the core engine with `--draft dflash2` — different
  model, different runtime, so it is context only.
- Your `docker-compose.strata-v100*.yml` services run the published image
  `ghcr.io/niko1221/strata:latest-cuda12` (0.2.34), which predates `b931c3063` and contains none of these PRs.
