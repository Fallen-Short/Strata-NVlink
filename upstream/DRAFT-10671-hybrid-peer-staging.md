# Draft: PR #10671 — follow-up: `|| peer` in `pp_begin` was the only blocker; here are hybrid traces

Target: https://github.com/Niko1221/Strata/pull/10671 (OPEN, @oberdfr). Follow-up to
`#issuecomment-8122404142` (staging cliff / `NCX_PP_STAGE=64`) and my earlier
`#issuecomment-8142816199` (question about the `peer` term in the gate).

Rules honored: measured numbers only; regime + harness named on every number; the two-card
claim includes the residency split and hit rate; **one correction of my own earlier claim is
included** (NVLink vs PCIe — see §4).

Status: **not posted** — awaiting owner approval. Patch to attach:
`v100/series/batch5/peer-stage/0001-Batch-5-ncx_pp-allow-staged-prefill-under-peer-pool.patch`.

---

Follow-up to my question on the `peer` term in `pp_begin`'s gate — we drove the combination
through and it works, so here are the numbers rather than a PR you didn't ask for.

**Two corrections to my earlier comment first:** (a) this rig does have **NVLink**
(`nvidia-smi nvlink -s`: 6 links × 25.781 GB/s per V100-SXM2; `nvidia-smi topo -p2p r|w` →
GPU1/GPU2 `OK`), and (b) the `≈5.4–5.65 GiB/s` figure I quoted was **host→GPU H2D** from
`[pp-pool] PCIe during the prefill`, not GPU↔GPU P2P. Sorry for the bad attribution.

## 1. The gate was the whole story

I built your `pp_begin` gate with `|| peer` replaced by an opt-in flag:

```diff
-    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
+    const bool pp_peer_allow = std::getenv("NCX_PP_PEER_ALLOW") != nullptr;
+    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || (peer && !pp_peer_allow) || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
```

(plus one `[pp-pool] NOTE staging active WITH PEER RESIDENCY …` line, so a trace can't be
misread as a peer-less run; unset env ⇒ behaviour identical to yours).

**It works on the first try.** Nothing downstream rejects it — I also instrumented the two
later `return tmax` paths you have at the borrow-budget and contiguity checks, and every call
satisfied them (`grep -c REFUSED` = 0 in all arms). So the `|| peer` term was not enforcing a
downstream invariant; it was just a combination nobody had driven through.

## 2. Measured (2 × Tesla V100-SXM2-16GB; the rig also carries a Quadro P1000, which is
excluded from every device list; NVLink 6 links × 25.781 GB/s and `nvidia-smi topo -p2p r|w` →
GPU1/GPU2 `OK` between the V100s; `ncx` only, no 3090/Windows data;
`strata-nemochonk 0.1.93` = tag `v0.2.41` @ `b931c3063`, Batch 0/1
with 14 local patches on top (`#9916 #10842 #10779 #10969 #11246 #11187 #10547 #10840 #10550 #10579 #10671` plus our Volta kernels `#11306 #11307 #11308`, per `v100/series/batch0-batch1/`),
`ncx bench --model <pack> --ctx 32768 [--peer-pool] --prompts <corpus> --ids 4096,16384 --gen 512`)

| arm | decode tok/s | pp4096 | pp16384 | expert hit | pinned RAM |
|---|---:|---:|---:|---:|---:|
| staged, **no** peer (today's production shape) | 66.7 | 568.1 | 627.7 | 0.8014 | 43.53 GiB |
| peer-pool, gate as upstream (stock) | 74.5 | 498.0 | 535.2 | 0.8589 | — |
| **peer-pool + staging (`NCX_PP_PEER_ALLOW=1`)** | **74.8** | **560.9** | **1398.8** | **0.8741** | 29.12 GiB |
| same + `NCX_PP_FRAC=0.95` | 74.8 | 581.9 | 1403.5 | 0.8741 | 29.12 GiB |

vs the stock peer-pool arm: **+12.6 % pp4096, +161 % pp16384, decode +0.5 % (noise), hit rate
up**, pinned host tier down 43.5 → 29.1 GiB. That is the combination our users want: today we
must choose staged-prefill *or* two-card decode, and the trade is 2.6× either way.

Trace proving staging ran with the peer live (GPU1 residency intact):
```
[ncx] experts: PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) + GPU0 POOL 9.47 GiB (2965 hot + 128 scratch, elastic VMM) + pinned RAM 27.65 GiB
[pp-pool] prefill chunk 4096 (super 4096, S=1, decode 1024): 2.21 GiB borrowed from 796 hot slots (796 evicted, 27%), 139 stg groups, 1 ms
[pp-pool] NOTE staging active WITH PEER RESIDENCY: GPU0 local hot 2965 + scratch 192; peer groups are not borrowable
```

## 3. Why we think it is safe (from your code, not from our run)

- peer-owned groups are erased from the pool's local order (`ncx_main.cu:2571`) and skipped in
  expert dispatch (`:4066`), so the slots `pp_begin` borrows — and `pp_end` returns — are
  always GPU0-local;
- `pp_end` (`:3440–3501`) restores exactly what was evicted via `pp_restore_job`, and our
  traces show full restores (`restored 967 experts … zero copy`);
- the borrow-budget check at `:3270` (`row_need + extra > frac * hot_span`) is evaluated on
  `hot_span`, which is the **local** pool — i.e. it already accounts for the peer shrinking the
  pool from ~8192 to 2965 slots. In our runs it never triggered; with `NCX_PP_FRAC=0.95` the
  budget is tighter and still passes, and prefill gets slightly better.

## 4. Caveats we still hold ourselves

- **1 round**, ctx 32768, one pack (`NemoChonk-Nano-95B-A7B-Ultra`), one corpus. A 2-round
  repeat + depth sweep is queued (not running yet); I'll edit this comment with the repeats rather than let a
  single number stand.
- **`S=1`**: under peer-pool we get staging but **no super-batch** (`super 4096, S=1`), so the
  1398.8 figure is staging-only. If super-batching under a peer is separately intended to be
  off, that's a further gate I haven't touched.
- **Deep-context decode unverified.** Our `ncx gen` line at 16K depth reads
  `decode 32 tok 1.154s (27.7 tok/s)`, and bench's pos-185 figure says nothing about decode at
  depth — the peer-pool decode win in our data is specifically at 16K depth (43.2 → 62.5 tok/s
  on `decode_curve`), so that axis is still open.
- **Numerics**: greedy token streams (32 decode tokens × 4 prompts) are identical across solo /
  hybrid / hybrid+frac on our corpus, but the golden activation dumps are not byte-identical
  across placement modes (aggregates `810932278fcd` solo / `b8f8cb14f1dd` hybrid /
  `11a9900deeea` hybrid+frac / `504832892e60` stock peer) — which experts are local changes the
  GEMM grouping. Flagging, not arguing.

## 5. The question

Would you take this, and in what shape? Options as we see them:
1. the opt-in env above (smallest, default-off, zero behaviour change unless asked);
2. the same but auto-enabled when `peer_pool && !peer_share_decode` — no new knob, but a
   behaviour change for existing peer users;
3. nothing, and you tell us which invariant `|| peer` protects that we've not seen, so we can
   carry it upstream-clean as a documented local patch.

If (1) or (2), happy to open a fresh PR against `dev` with the two hunks, the NOTE line, and
this trace block attached. Our measurement scripts are reproducible from the numbers quoted.

---

## Posted update (2026-12-29) — the answer, appended to the live comment

Live: https://github.com/Niko1221/Strata/pull/10671#issuecomment-8152051701 (updated 2026-12-29T03:28:45Z).
Outcome: the gate lift is retired on our side; `NCX_TMAX=4096` is the config lever (docs/REPORT.md §9.20).



---

**Update (2026-12-29): we answered our own question — the gate is load-bearing, and we found the invariant it protects.**

We instrumented `PeerExperts::dispatch()` to log `T`, `tmax_`, the branch taken and all three size/limit pairs (capped prints, no behaviour change), then ran the lifted-gate config and a stock control on the **same** image and flags (2x V100-SXM2, peer hops over NVLink `NV6` = 6 links x 25.781 GB/s; the ~5.4 GiB/s figures in the `[pp-pool] PCIe` lines are host->device H2D, a different link).

**Lifted gate (staging live under peer residency) — the failing sequence, verbatim:**

```
[pp-pool] prefill chunk 4096 (super 16384, S=4, decode 1024): 2.84 GiB borrowed from 997 hot slots (997 evicted, 35%), 144 stg groups, 2 ms
[pp-pool] + 64 staging slots (0.20 GiB), scratch region now 192 slots (96/half)
[pp-pool] NOTE staging active WITH PEER RESIDENCY: GPU0 local pool 2869 hot + 192 scratch; peer groups are not borrowable
[ncx-peer-diag] OVERFLOW T=4096 tmax=1024 direct=0 nid=163840/sz_ids=40960 nlat=6291456/sz_lat=1572864 ny=125829120/sz_y=31457280
[ncx-peer] CUDA error cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_): invalid argument
```

All three size classes are exactly 4.0x over (`ids` vs `tmax*10*4`, `lat` vs `tmax*TOPK*4`, `y` vs `tmax*TOPK*K*4`), and `direct=0`, so this is the ordinary P2P memcpy path (`use_direct()` only covers `T <= kDirectMaxT = 8`). **The offending `T` is the prefill chunk `pp_max` (4096), not `super_T`** — `dispatch()` sees the chunk.

**Stock control** (same image/flags minus the lift): peer live (`PEER-POOL (P2P), GPU1 14.56 GiB (4679 experts) + GPU0 POOL 9.35 GiB (2926 hot`), zero staging lines, **0 `OVERFLOW`**, **0 `CUDA error`**, all four golden artifacts written, diag only `ok T=185 tmax=1024`. prefill 16384 = 533.5 tok/s. So `|| peer` in `pp_begin` is not dead weight: on this box it is the only thing that keeps `dispatch()` from seeing `T > tmax_`, and when staging is allowed the overflow print and the fatal memcpy are adjacent lines.

**One path asymmetry worth flagging, because it makes the bug easy to miss:** the same image/arm/config runs `ncx bench` cleanly with staging live (`super 16384, S=4`, 1196.9 tok/s) and logs **zero** `OVERFLOW` — and that is a real negative, since the OVERFLOW counter is independent of the ok-print cap. The path that presents `T = 4096` is the full-prompt path (our golden-artifact dump), not `bench`.

**Code shape suggests oversight rather than intent:** the host-side buffers already account for the prefill chunk — `ncx_main.cu:1754, 1907, 1942-1943` all size from `std::max(Tmax, pp_max)` — while the peer device buffers size from `tmax_` alone (`ncx_peer.cu:326`), and `min_bytes_for(tmax)` is described as the decode contract. Nothing sizes it for a prefill chunk.

**What actually fixed the combination on our box was a config knob, not a patch:** `NCX_TMAX=4096` (honoured at `ncx_arch.hpp:417`) makes `T == tmax`, and the peer buffers grow with it. Stock, gate untouched, zero patch:

```
prefill 16384: 533.5 -> 1099.1 tok/s    decode 512: 67.3 -> 67.89    hit 0.794    0 OVERFLOW    diag ok T=4096 tmax=4096
cost: residency 7605 -> 6506 experts (GPU1 13.28 GiB / 4266 experts + GPU0 7.30 GiB / 2240 hot + 128 scratch), because the larger decode scratch comes out of the pool
```

With `NCX_TMAX=4096` set, lifting the gate is both unnecessary and worse (prefill 503.7, decode 65.01 tok/s), so **we are keeping the lift behind an env and off** — the staged-prefill win we were after is already reachable on stock through `tmax`.

**Two small asks, independent of whether the combination is ever supported:**
1. If it is meant to work someday, sizing the peer staging buffers from `max(tmax_, pp_max)` looks like the minimal change, and the prefill-chunk dispatch path is the thing to cover with a test (a full-prompt 16K prefill under peer-pool is what exposed it for us).
2. When a peer split is configured but the plan cannot hold all experts, the fallback to a single card is **silent** unless `NCX_PEER_STRICT=1`. Several of our own arms that we labelled "peer" were quietly single-card runs, which mis-attributed a whole afternoon of numbers. A one-line warning (or a `[ncx] PEER-REFUSED` marker) at the fallback would save the next person that; we are adding `NCX_PEER_STRICT=1` to our harness regardless.

Still running: the deep-decode curve at `NCX_TMAX=4096` — the lost ~1100 resident experts are exactly what protects decode at 16K depth, so we want to know whether the prefill win gives that back (recorded stock curve at 1024/4096/16384 depth: 61.4 / 60.8 / 63.3 tok/s). Will post whichever way it lands.
