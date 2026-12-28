# Draft: question on the `peer` term in `pp_begin`'s early return (PR #10671)

Posted: 2026-12-28 <https://github.com/Niko1221/Strata/pull/10671#issuecomment-8142816199>
Target: https://github.com/Niko1221/Strata/pull/10671 (comment, per STATUS.md ground rule 4)

---

Question about the `peer` term in `pp_begin`'s early return — on our pin it reads
(`engine/src/nemochonk/ncx/ncx_main.cu:3236`, at `b931c3063` plus this PR's staging hunks):

```cpp
if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
```

We run **2×V100-SXM2-16GB (sm_70, no NVLink — P2P over PCIe) + NemoChonk-Nano-95B-A7B-Ultra**, `ncx` engine only.
Reading the surrounding code, the peer-owned set looks already excluded from anything staging could touch:

- `ncx_main.cu:2571` — `if (peer) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return peer_own1[(size_t)g] != 0; }), order.end());`
- `ncx_main.cu:4066` — `if (peer && peer_own1[(size_t)(base_g + e)]) continue;`
- `pp_begin` borrows *local* hot-slot VRAM only ("borrow the row scratch + layer-major super-batch buffers + static
  ExpDesc staging plan from the coldest hot expert slots"), and `pp_end` gives it back, zero-copying untouched lent
  slots (`:3440–3501`); the contract comment at `:567` says the first decode step or `pp_end` puts the evicted
  experts back into the very same slots.

So the slots staging would evict are already peer-disjoint. **Is `|| peer` a correctness requirement, or a
combination that was never exercised?**

Why we ask, with numbers — same rig, same pack, same build, only the placement mode differs:

| mode | prefill 16384 | decode @ 16K depth | expert residency |
| --- | --- | --- | --- |
| staged single card (`NCX_PP_STAGE=64`) | **1523.9 tok/s** (926.8 without staging) | 43.2 tok/s | 2923 hot slots + 128 scratch (9.50 GiB, GPU0 only) |
| `--peer-pool` | 661 tok/s | **62.5 tok/s** | GPU1 14.56 GiB / 4679 experts + GPU0 9.47 GiB / 2964 hot + 128 scratch, pinned RAM 27.65 GiB |

Residency goes 2923 → 7643 experts of ~8192 and decode rises **+45 %** at 16K depth (and +51 % at 32K, where it
stops decaying with depth at all), while prefill **−58 %**. No `[pp-pool]` lines appear in `--peer-pool` mode at
all, which we assume is that clause. Greedy token streams are byte-identical between the two modes, so the whole
gap is placement, not numerics.

Today we therefore have to pick one shape per run: staged prefill on one card, or resident decode across two.
If the gate is inertial, the smallest experiment we can imagine is an opt-in at that one clause
(e.g. `|| (peer && !std::getenv("NCX_PP_PEER_ALLOW"))`). **We have built exactly that locally on our pin** and can
run a 3-arm × 4-depth sweep (A staged-single, B peer-pool, H both) and post the traces — `[pp-pool] super N, S=k`,
`+ N staging slots`, `restored … ms issue`, and the `[pp-pool] PCIe during the prefill:` rate, which is the line
that will show whether the restore and the peer traffic fight each other.

What our rig **cannot** speak to: no NVLink here (measured effective PCIe ≈ 5.4–5.65 GiB/s during prefill), so a
result obtained over PCIe P2P may under- or over-state what NVLink does; no 3090/4090, no Windows, no
`--layer-split`; `ncx` only — Qwen users see nothing from any of this. We are not asking for a merge decision,
only whether the combination is intended to stay off, and we are happy to re-test on a newer base.
