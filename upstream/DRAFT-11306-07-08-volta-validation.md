# Draft comments — PRs #11306 / #11307 / #11308 (@aleesposito85)

*One shared evidence block, three lead-ins. **Posted 2026-12-27** as comments: #11306
<https://github.com/Niko1221/Strata/pull/11306#issuecomment-8122431816>, #11307
<https://github.com/Niko1221/Strata/pull/11307#issuecomment-8122434538>, #11308
<https://github.com/Niko1221/Strata/pull/11308#issuecomment-8122436942>. Each comment is its lead-in + the shared
block, so no two are identical. Two fixes before posting: the per-kernel test names are now attributed to the PR
that actually carries them (exp_test = #11306, gdp_test = #11307, mqa/idx/topk = #11308, whose body says its own
kernels are NOT bit-identical), and the build-duration claim cites 36 cores as §9.3/§9.8 measured it.*

---

## Lead-in A — #11306 (grouped expert kernels)

> Integration check from a second Volta box, and an end-to-end parity result to go with your kernel-level ones:
> on 2× V100-SXM2-**16GB** running the full ncx engine with the expert tier, all three of your sm_70 PRs land
> **+7.7 % prefill at 4K and +96.2 % at 16K** with **bit-identical greedy output** versus the same build without
> them. The engine-level numbers, the `[pp-pool]` traces and the parity gate are below.

## Lead-in B — #11307 (GDP prompt-scan)

> Same result as #11306, posted separately because these three land as a set: on 2× V100-SXM2-16GB with the real
> engine and expert tier, the trio gives **+7.7 % / +96.2 % prefill (4K / 16K)** and decode is flat — and greedy
> continuations are byte-identical to the build without them, which is the end-to-end half of the "bit-exact"
> claim your PR body could not cover.

## Lead-in C — #11308 (attention / indexer / top-k)

> Confirming your per-kernel numbers end-to-end, from 2× V100-SXM2-16GB: the full sm_70 trio gives
> **+96.2 % prefill at 16 384 tokens** on this rig, with decode unchanged and greedy output byte-identical to
> the unpatched arm. Your PR notes Golden-36 KLD as "not run"; the parity evidence below is the closest
> end-to-end substitute we can offer.

---

## Shared block (identical in all three)

**Rig.** 2× Tesla V100-SXM2-16GB (sm_70, SXM2 NVLink), CUDA 12.8, Linux + Docker, base `b931c3063`,
`NemoChonk-Nano-95B-A7B-Ultra` pack, `ncx bench`, ctx 32768, gen 128, `--peer-device 1`, expert tier in host RAM
(43.5 GiB RSS, hit rate 0.7525). Build is sm_70-only (`arch=70`): 41 build steps, ~6 min on 36 cores.

**Throughput.** `b0` = the same base with a non-Volta patch layer only; `b1` = that layer plus your three PRs;
both with `NCX_PP_STAGE=64` (see the caveat at the end — it is not one of your patches).

| | base | b0 (no Volta kernels) | **b1 (with #11306 #11307 #11308)** | vs base |
|---|---:|---:|---:|---:|
| prefill 4096 tok/s | 545.1 | 551.7 | **587.1** | **+7.7 %** |
| prefill 16384 tok/s | 776.7 | 926.8 | **1523.9** | **+96.2 %** |
| decode tok/s | 59.09 | 60.22 | 60.19 | flat |
| expert hit rate | 0.7525 | 0.7525 | 0.7531 | — |
| decode bytes fetched | 9.557 GiB | 9.557 GiB | 9.470 GiB | −0.9 % |
| VRAM / RAM | 15.52 / 43.52 | 15.52 / 43.52 | 15.53 / 43.53 | — |

Noise floor on this rig, so the deltas can be read: 1.8 % on the 16K number, 0.2 % on 4K, 0.1 % on decode.

**The gain is compute, exactly as you designed it.** Same pack, same prompt, same expert set:

```
b0 + pin   16K: PCIe 36.15 GiB, 12387 expert copies, 17.15s = 2.11 GiB/s  ->  926.8 tok/s
b1 + pin   16K: PCIe 36.15 GiB, 12387 expert copies, 10.22s = 3.54 GiB/s  -> 1523.9 tok/s
b0 + pin    4K: PCIe 35.53 GiB, 12188 expert copies,  7.00s = 5.07 GiB/s  ->  551.7 tok/s
b1 + pin    4K: PCIe 35.53 GiB, 12188 expert copies,  6.56s = 5.42 GiB/s  ->  587.1 tok/s
```

Transfer volume and copy count are **identical**; only the wall time moves. So the tensor-core path is what
changed, not the memory behaviour — which also explains why decode stays flat (decode is bound by expert fetches
from host RAM, which your patches do not touch). On our box the practical reading is: long-document ingestion and
RAG-style prompts roughly double, conversation latency is unchanged.

**Parity, end to end.** `quality_gate.sh` runs `ncx gen` (greedy, `temperature=0`, no sampling, no seed) over a
fixed 4-prompt corpus — retrieval, code, prose, and a **16 384-token context prompt** — and byte-compares the
token-ID streams of the two images:

```
md5 token stream: a=f3fd7874c1d239839198ae9e3d1867be  b=f3fd7874c1d239839198ae9e3d1867be
VERDICT: IDENTICAL greedy token streams
```

That is b0-without-your-kernels vs b1-with-them, so the kernels changed speed and nothing else, and it includes
the `S=4` super-batch path (whole 16K prompt in one batch), which is where I would have expected a
non-deterministic reduction or a tile-edge handling difference to show up. Your per-kernel evidence across the three
PR bodies (`tests/exp_test`: 0 differing pairs in #11306; `tests/gdp_test`: bit-exact with the same FP64-reference
error in #11307; `mqa_test` error against FP64 equal to the original's 1.67e-3, `idx_test` relative difference 1e-7,
`topk_test` identical output in #11308) is the kernel-level half; this is the engine-level half, and it holds even
for the #11308 kernels, which your PR correctly labels *not* bit-identical to the old ones.

**What this box cannot check.** sm_70-only build, so no multi-arch/sm_75 regression signal; no Windows; no
layer-split; and the model is a 95B-A7B MoE with a host-RAM expert tier, so decode-side conclusions do not
transfer to dense models. Also worth flagging for anyone copying our numbers: `NCX_PP_STAGE=64` is required, but
that pin belongs to #10671's staging auto-grow, not to your patches — on 16 GB cards the 16K prefill is 20 %
*worse* than base without it (we reported that on #10671).

Happy to re-run against a rebased branch, or with a different pack/ctx (we can do 65K), if that helps the merge
decision.
