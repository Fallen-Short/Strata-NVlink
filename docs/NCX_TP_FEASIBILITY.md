# Can ncx get tensor parallelism? Feasibility study + implementation plan

> Provenance: commissioned 2026-12-29 by us, produced as a read-only plan (no repo edits) against
> `/home/localai/strata/Strata` @ b931c3063 (v0.2.41 tree). Baselines quoted as [M] are our own
> measurements on the 2x V100-SXM2-16GB box (see docs/REPORT.md §9.18, §9.22); [E] = study estimates.
> Headline: **full trunk TP is the wrong move here; a peer-split output head is the only scope with
> positive arithmetic, and Phase 0 below is a 1-hour, zero-code kill switch.**

# Tensor Parallelism for `ncx` — Feasibility Study & Implementation Plan

**Box**: 2× Tesla V100-SXM2-16GB (sm_70, NVLink, per docs/NVIDIA_V100.md:86 = NV6, locked 200 W / 1020 MHz SM / 877 MHz HBM2), P1000 display card (irrelevant: `ncx` hard-rejects >2 GPUs — ncx_main.cu:5299-5310; display cards are excluded by the role rules in docs/MULTI_GPU.md).
Repo: /home/localai/strata/Strata @ b931c3063 (main, v0.2.41 tree).

---

## 0. Verdict

**Full trunk tensor parallelism is not the right move on this box; output-head peer-split is.** The measurements already prove why: 2-card expert parallelism (`--peer-device 1`) left decode flat at 61–68 tok/s because, by design (ncx_peer.hpp:1-11), "GPU 0 … the trunk (attention, dense, shared experts, lm_head, KV)" stays on one card — adding idle GPU1 bandwidth did nothing since GPU1 never touches the critical path. The critical path is GPU0's serial per-token weight reads: trunk GEMVs + the 0.86 GiB int8 LM-head GEMV (262144×3072 S8_K ≈ 262144·3072·17/16 B; per-64-float scale model at ncx_main.cu:1408) — *estimated* at ~1.1–1.2 ms of the measured 14.85 ms/token (67.36 tok/s) for the head alone. Splitting the head along N is: (a) **bit-identical for every logit** (N-split changes no K-order, unlike K-split), (b) **entirely outside CUDA-graph capture** (logits are computed by `Engine::logits` at ncx_main.cu:5038-5042, *after* `forward()`, which only graph-captures `run_layer` runs at ncx_main.cu:4940-4965), (c) frees ~430 MiB on GPU0 into the expert hot pool, and (d) has in-repo precedent that upstream already accepted in the *core* engine: `STRATA_PEER_HEAD_SPLIT` (engine/src/core/native_head.cpp:162-233; docs/NVIDIA_V100.md:70). Trunk TP, by contrast, buys ~1.2–1.5 ms/token of halved GEMV reads but pays ~49 cross-device round-trips/token (0.5–1.4 ms of pure sync latency), forfeits every decode optimization gated on `!peer` (shortcut_overlap :4703, defer_pool :4704, L2 prefetch :4712, fused wide-step :4641) and segment graphs (:4942), and forces KV/state replication that collides with elastic-KV economics on 16 GB cards. Net realistic range: −10% to +5%. The one-hour kill-switch measurement is listed in §6.

---

## 1. Scope table

| # | Scope | Sliceable? | Sync/token | Bit-identical? | Decode ceiling (est) | Verdict |
|---|-------|-----------|------------|----------------|----------------------|---------|
| a | **Output-head TP** (split [262144,3072] along N=vocab) | Yes — GEMV grid already partitions rows: `grid((N+7)/8)` ncx_sm86_trunk.cuh:277; N-chunked head precedent exists in `qlin_f32` (NCH=32768 loop, ncx_main.cu:1255-1261) | 1 merge per token (µs; or 2 MiB NVLink logits copy ≈ 14 µs @ est. 150 GB/s/dir NV6) | **Yes, per-logit identical** (same kernel, same K order, same rows); only argmax/sampling merge moves | +3.9% direct (est: halve 1.15 ms head read) + ~1–2% from pool growth (~110–125 slots of ~3.5 MiB freed on GPU0; analogue: +151 slots, docs/NVIDIA_V100.md:93) | **Do it** |
| b1 | **Trunk TP: wo/w_out projections** (K-split) | Yes mathematically | **48 reductions/token** (one per mixer `wo`; `qlin_write`/`qlin` calls in `mixer_body` ncx_main.cu:4683-4694) + head | No (FP32 sum order) | −10%…+5% (sync tax vs ~1.5 ms saved on ~2.2–2.6 GiB est. trunk bytes; 49 round-trips × 8–20 µs est. = 0.4–1.0 ms on the critical path, and it breaks graphs/overlaps) | **Skip** |
| b2 | **Trunk TP: QKV / w_gdp_in projections** (N-split) | Yes (rows independent) — but pointless alone: `wo` consumes the full activation, so the reduction of b1 still happens every layer | same as b1 | same as b1 | ≤ b1 | Skip (subsumed) |
| b3 | **Dense FFN** (`d_w1`/`d_w2`, Layer struct ncx_main.cu:329) | w1 N-split sliceable; w2 K-split needs sum; dense FFN exists on non-MoE blocks only (`ffn==1`) | part of b1's bill | No | small (few dense layers) | Skip |
| b4 | **GDP recurrence** (gated-delta-product: conv1d → `nc_gdp_recurrence` / WY prefill, ncx_main.cu:4527-4534) | **No — sequential in tokens.** The recurrence state `g.ssm` updates per token; the T≤8 decode path is one fused launch (`nc_gdp_t1_fused` :4511-4519, `launch_gdp_fused` :4470-4480). Only *head*-parallelism (GDP_HEADS=24, ncx_main.cu:209) is possible, which reduces to scope (c) | — | — | — | Not sliceable as TP |
| c | **Attention-head TP** (16 DSA heads × 256, ncx_main.cu:213; 24 GDP heads) | KV/state split cleanly per head (Dsa.kc/vc/ikc; Gdp.ssm), **but**: `wo` still needs a K-split sum (→ b1 bill), and the **DSA indexer needs the full score vector**: top-k over all positions from `d_idx_q`/`d_idx_w` (run_dsa ncx_main.cu:4554-4575) produces `d_idx_topk` [T,2048] consumed by `nc_mqa_attention`/`launch_mqa_prefill_whole_row` (:4586-4596) for *all* heads → indexer must **replicate on both cards or broadcast 8 KiB/token/layer** (T×2048×4 B; fine over NVLink, but GPU1 then re-reads `d_normed` + idx weights). Extra KV replication or NVLink-gather penalty (see §3) | = b1 + broadcast | head-half attention outputs are row-independent, but sum order at `wo` changes | ≤ b1 | Skip |
| d | **Routed experts** | **Keep EP.** Current EP combines on GPU0 in original k-order → bit-identical by construction (ncx_peer.hpp:7-9), overlaps the mixer via pre-mixer residual reads, and is already graph-friendly via the pinned-mailbox direct mode (ncx_peer.hpp:88-95, ncx_peer.cu:376-402). Expert TP would split w1 [4096,768]/w2 [768,4096] (ncx_pack.hpp:Expert) along IDIM and require **28 layers × top-10 = 280 partial-latent [768] reductions per token on the critical path** | massive | No | negative | **Stay EP** |

**Structural blocker for b/c on this box**: GPU1 has no local KV. DSA decode gathers DSA_TOPK=2048 KV rows/token/layer; with 8 DSA layers ≈ 10 KiB/token resident (ncx_kvarena.hpp:1-7; confirmed by our measured 10 KiB/token). GPU1 head-half TP would gather half of that over NVLink at ~150 GB/s (est.) vs ~800 GB/s (est.) HBM — long-context decode gets *worse*, or you replicate KV at 2× VRAM, which fights elastic-KV's "trade tail hot pool slots for long-ctx KV" policy (ncx_main.cu:465, plan :1398-1450, want_elastic_kv_budget :436-445) on 16 GB cards.

---

## 2. Per-scope change lists (with file:line)

### 2a. Head TP (recommended scope) — "NCX_TP_HEAD / --tp-head"

New knob home: `ArchConfig` struct, ncx_arch.hpp:59-117 (fields like `trunk_dp`, `dm_global`); VOLTA entry ncx_arch.hpp:270-283; env override via `arch_apply_env` like `NCX_OVERLAP_GRAPH` (ncx_main.cu:1659). Flag parse near `--peer-device` at ncx_main.cu:5288-5295 (only legal with `peer_dev >= 0`; keep `>2 GPUs` rejection :5299-5310 untouched).

1. **Loader / placement** — `lm_head = up_q("output.weight", VOCAB, H)` (ncx_main.cu:1755): load rows [0, V/2) on dev0 as today; allocate on dev1 (set dev pattern per ncx_peer.cu:288, 295 — `cudaSetDevice(dev1)` blocks) rows [V/2, V) plus scale array; `QLin` gains `row_off`/`d_peer` fields (struct at ncx_main.cu:285-297). Memory planner `Plan()` (ncx_main.cu:1401-1450): subtract the moved 428 MiB from dev0 trunk bytes → flows into expert `nslots` automatically (budget arithmetic at :1444+; pool slot sizing ~3.5 MiB/slot for this pack — est.). Peer VRAM budget: `peer_free_bytes()` (ncx_peer.cu:404) is already reported after `PeerExperts::init`; head-half allocation must be ordered after `peer->init` and *before* the pageable-overflow sizing (ncx_main.cu:2900-2935 uses `peer->shard_bytes(1)`).
2. **Kernel launch site** — single choke point `qlin_f32` (ncx_main.cu:1253). Volta decode path: `if (M <= 8 && ncx::gemv_dm_supported(w.K)) { launch_gemv_dm_f32(...); return; }` at :1329 (K=3072 is supported when trunk_dp: ncx_kernels.cu:1232 — **this line is why the existing `NCX_HEAD_SPLIT` test at :1330-1331 is dead code on Volta; confirm as a standalone cleanup PR**). Insert before :1329: when `tp_head && w.N == VOCAB`: launch `launch_gemv_dm_f32` on `st` with `w.N/2` rows and `y = d_logits` (rows 0..V/2); on the peer stream with peer pointers `q+rowoff, sc+rowoff, xh_peer, y=d_peer_logits` — the kernel grid already partitions by output rows (`dim3 grid((N+7)/8)` for k_gemv_q8dg_gen, ncx_sm86_trunk.cuh:277; `launch_dm` template dispatch :285-300), so **no kernel change needed** — pass a sub-range pointer + half N. `x` prep: `launch_xprep` (ncx_kernels.hpp:52; used :1331, :1340) produces the fwht/int8 planes on dev0; copy [K] planes (fwht path: xh K×fp32 ≈ 12 KiB) to dev1 via `cudaMemcpyPeerAsync` right after final-norm completes — pattern mirrors peer dispatch staging (ncx_peer.cu:318-330 enables `cudaDeviceEnablePeerAccess` both ways, so P2P copies are direct).
3. **Merge** — new tiny kernel: greedy path merges two `(max,idx)` pairs and must reproduce `nc_argmax_f32` tie-breaking (single-block at ncx_main.cu:760-761; multi-block precedent `argmax_rows` :1577 — model the merge on it; on sm_7x the core engine has `STRATA_ARGMAX_ROWS_SM70` precedent, docs/NVIDIA_V100.md:76). Sampling/quality path: serve loop reads full logit rows by `cudaMemcpy(row.data(), e.d_logits, VOCAB*4, …)` (ncx_main.cu:5867, 5877, 5930, 5956, 6012) — do `cudaMemcpyPeerAsync(d_logits + V/2, d_peer_logits, M*V/2*4)` first. Note: merging *log-probs* would need max/exp rescale; merging *logits* (this design) needs only a concat + max — simpler and exact.
4. **KV/state placement** — unchanged (all on GPU0; ncx_kvarena.hpp is device-0 VMM — untouched).
5. **CUDA-graph capture sites** — **none affected**: head is not in any captured region. Capture sites for reference: layer-run graphs ncx_main.cu:4940-4965 (gated `tier.full || direct_pin_ok`, `!peer || peer->use_direct(T)`); peer-card token graph ncx_peer.cu:376-402 (`begin_token`, mailbox `k_pm_recv`/`k_pm_store`); MTP draft graphs ncx_dmtp.inc:493-519 (`g_step0`/`g_reuse`, declared :1556); `NCX_OVERLAP_GRAPH` :1499/:1659; `shortcut_overlap` gate :4703.
6. **MTP/spec verify path** — verify runs a K+1-row trunk forward (ncx_spec2.inc:662-669: `e.forward(vt.data(), K+1); e.logits(0, K+1);` then `argmax_rows(K+1)` :682; `HIST_SLOTS=8`, `spec_max_t=8`, ArchConfig `mtp_max_depth=3`). With head-TP: peer GEMV with `M=K+1` (M≤8 already supported by launch_dm :286), then either peer-copy half logits (8×131072×4 B = 4 MiB / cycle ≈ 28 µs, est.) or distributed `argmax_rows(K+1)` + per-row merge kernel. The DMTP drafter itself (separate 1.1 GiB DMTP5 pack; `load_dmtp` :1569, graphs ncx_dmtp.inc:392-519) is a different trunk block — unaffected unless it reads the main head (it drafts from hidden/lookup, drafts then verified by the main logits).
7. **Pack/loader side** — **no re-layout needed**: `output.weight` is one Section-1 tensor (ncx_pack.hpp Tensor; `pack.ptr` :145-149); split is done at `cudaMemcpy` H2D time by byte offset (pattern: native_head.cpp:226-232 copies `raw` and `raw+bytes0` separately).

### 2b. Trunk TP (documented for completeness — do not build)

- Every `qlin`/`qlin_write` call site in `mixer_body`/`run_layer` (ncx_main.cu:4660-4694, 4695-4790) becomes a partial GEMV + cross-card sum; partial sums through host-mapped memory with flags — reference design: ds4 `ArGroup`/`allreduce()` (engine/src/dsv41/ds4_kernels.cuh:307-324; call sites ds4_model.cu:12196, 12332, 12366, 14677, 14821), flag-wait primitives `wait_flags`/`set_flag` (:303-305). dsv41 defaults `tp=2` (ds4_model.hpp:64-67), flag `--tp N` (ds4_main.cpp:120, :2687), `strata launch` writes `--tp 2` for 2–3 cards (docs comment ds4_experts_rule.hpp:75-76 "multi_tp").
- Reduction shape changes under spec: verify window T=K+1≤8 turns each [3072] sum into [T,3072]; window cost is already modeled piecewise (ncx_spec2.inc:223, 334) — the policy would need TP-included re-measurement.
- Graphs: every split layer violates the capture gate at :4942 unless built like peer direct mode (mailbox flags polled inside kernels, ncx_peer.cu:54/:357-358 `direct_ = !pool`) — i.e. device-side sync only, no host events. Multi-graph per-card capture + cross-card event ordering is a research-scale change here.
- Prefill: T=chunk (up to 1024/4096) partial GEMMs (FP16 cuBLAS trunk per VOLTA `grouped_f16` ncx_arch.hpp:272-274) + [T,3072] sums each layer — prefill is expert-copy-bound on this box (our measured 12,387→1531.7 vs 49,516→627.6 copies/tok/s), so trunk TP adds sync and changes nothing on prefill.
- Pack/loader: would need row-interleaved or dual-half placement of ~all trunk tensors (`up_q` :966-1075; planner bytes at :1403-1430) — the biggest pack-side lift.

### 2c. Attention-head TP (do not build)
Changes = 2b plus: `run_dsa` split (ncx_main.cu:4539-4597) by head range (`ATT_HEADS=16` → 8+8; `ATT_HD=256`), indexer replication or `d_idx_topk` broadcast (8 KiB/token/layer), per-card DSA KV arenas (elastic KV must double — breaks `want_elastic_kv_budget` tradeoff :436-445/:1440-1446), GDP by `GDP_HEADS=24` with split `g.ssm` state (:307). `run_gdp` fused single-launch kernels (nc_gdp_t1_fused :4511-4519) would need head-range variants — several kernel changes, not just launch changes.

---

## 3. Traffic / latency math (V100-16GB; **[M] = measured by us**, **[E] = estimated**)

Decode token budget **[M]**: 1/67.36 tok/s = 14.85 ms/token (staging config: NCX_PP_STAGE=64, --tmax 4096, expert cache auto, hit 0.8014).
Bandwidth [E]: V100 HBM2 effective read ≈ 800 GB/s (900 theoretical); NVLink NV6 ≈ 150 GB/s/direction effective; pinned PCIe miss traffic ≈ 13 GB/s class.

**Weight reads/token on the serial GPU0 path [E]:**
- LM head (S8_K, incl. scales ≈ 17/16 B/elt, per plan formula ncx_main.cu:1408): 262144×3072×17/16 = 891 MB ≈ **0.86 GiB → ~1.11 ms/token** (shared across up to M=8 verify rows).
- Trunk dense (all 48 blocks' w_in/wq/wo/wk/wv/idx/dense+shared FFN/router/down/up): pack is 48 GiB dominated by 28×512 routed slabs; trunk+emb estimated **~2.2–2.6 GiB → ~2.8–3.3 ms/token**. (Order-of-magnitude check: head + trunk + hot-expert VRAM reads + ~2/10 experts × ~3.5 MiB miss at PCIe ≈ total ≈ 11–12 ms < 14.85 ms — consistent [M].)
- Hot experts read from VRAM ≈ 8×3.5 MiB ≈ 28 MiB → 0.035 ms — negligible; **misses dominate**: 1.986 experts/token [M hit=0.8014] × 3.5 MiB / 13 GB/s [E] ≈ 0.53 ms/token. (This is why EP's added expert bandwidth [M: flat 61–68 tok/s] barely helps: misses overlap the mixer and the bottleneck is elsewhere.)

**Head TP:** GPU0 saves 0.43 GiB ≈ **0.55 ms/token → +3.9%** [E]; GPU1 does the other half concurrently, exposed cost = x-plane copy (fwht planes ≈ 12–24 KiB/token over NVLink ≈ 1 µs [E]) + merge kernel (~3–5 µs [E]) or half-logits copy 2 MiB/token ≈ 14 µs [E]. Second order: ~430 MiB freed on GPU0 ≈ **+110–125 hot slots** [E at 3.5 MiB/slot] → hit 0.8014 → ~0.81 [E] → miss traffic −0.1–0.25 ms → **another +0.7–1.7%**. Total decode ceiling **+4–6%**; docs/NVIDIA_V100.md:93 shows a combined arm (+151 slots) among +33% total, isolating head-split to ~+7% for that engine [M-but-bundled — do not copy the number, the arm stacks 3 changes].
Prefill: head GEMV amortized over the T-chunk → prefill gain ~0 [E]; our [M] prefill is expert-copy-bound (12,387 copies = 1531.7 tok/s @16K).

**Trunk TP:** saves 1.1–1.3 GiB read ≈ **1.4–1.6 ms [E]**; costs 48 per-layer sums + 1 head ≈ **49 cross-device round-trips/token**; each = launch (3–5 µs [E]) + peer write + flag poll + consumer launch (5–15 µs [E] for host-mapped flag sync; peer-side kernel polling as in ncx_peer.cu:54 direct mode could hit ~3–8 µs) → **0.35–1.2 ms/token on the serial critical path [E]**. Data per reduction: 3072 fp32 = 12 KiB (negligible). Net ideal ≈ +0.2–0.8 ms, realistic ≤ 0 because you simultaneously lose: segment graphs (4942 gate needs the whole per-card graph re-engineered), `shortcut_overlap` (4703), `defer_pool` overlap (4704), `NCX_SH_EARLY`/`DOWN_PAR` streams (4698/4701), L2 prefetch `!peer` guard (4712), `use_wstep` fused wide-step (4641). Each of those was worth double-digit % in the arch-table comments (e.g. ncx_arch.hpp:274-278 V100 entries) [M-in-repo].
**Fits the 15 ms/token budget?** Yes in the arithmetic sense (sync ≈ 1 ms of 15), but only if all reductions run device-side (mailbox style); any host-visible sync per layer would blow it (a per-layer `cudaStreamSynchronize` ≈ 20–40 µs ×48 = 1–2 ms *plus* pipeline drain).

**Attention-head TP:** identical reduction bill to trunk TP + indexer broadcast; KV gather for GPU1's 8 heads is 512 B × 2048 × 8 heads/layer over NVLink [E] = 8 MiB/layer/token at 150 GB/s ≈ 56 µs × 8 DSA layers ≈ **0.45 ms/token added at 16K ctx**, growing with ctx — worse than the head-TP win. Kill.

**Experts-as-TP:** 280 × [768] fp32 = 3 KiB sums/token but 280 round-trips ≈ 1.4–5.6 ms [E] — strictly worse than today's zero-reduction k-order-preserving combine (ncx_peer.hpp:7-9).

---

## 4. Numerics / parity

Today EP claims bit-identical because "the primary combines in the original k order (so the result is bit-identical to one GPU)" (ncx_peer.hpp:7-9); golden checks per class are required (ncx_arch.hpp:9-11).

- **Head TP along N changes nothing about any logit's computation**: each output row is produced by the identical kernel with the identical K loop; values in `d_logits[0:V/2]` are bitwise what they are today. Parity exposure is limited to **tie-breaking** in argmax and non-finite handling when merging halves — must mirror `nc_argmax_f32` first-max semantics (ncx_main.cu:760-761). Greedy output: identical. Sampling/KLD: identical (same float bits after the peer-logits copy). Our kit needs **no gate change** — greedy_divergence.py should stay at 0-divergence; golden KLD gate trivially passes; tap dumps unchanged (taps capture block outputs, upstream of logits — ncx_main.cu:4968-4985 `--taps` path dumps `d_streams` + KV rows; unaffected).
- **Trunk TP along K changes summation order** (partial sums concatenated across cards), i.e. **not bit-identical** — same class of change the repo explicitly quarantines as opt-in: `STRATA_Q8_INPLACE` "Changes FP accumulation order (~1e-7 relative RMS)" and `STRATA_GDN_REC_WARP` "Changes the FP32 summation order, so the default stays the pipelined kernel" (docs/NVIDIA_V100.md:68, 77). Our kit would have to change: greedy divergence moves from "0 expected" to "bounded first-divergence with acceptance budget"; `quality_gate.py` KLD threshold becomes the primary gate with an explicit RMS-delta band (adopt the repo's ~1e-7 relative RMS figure as the tap-level gate [E]); tap dumps would need a "partials" mode to verify `W1x+W2x ≡ W(x)` at fp32 tolerance.
- Precedent that parity survives a split head: `STRATA_PEER_HEAD_SPLIT` passed needles in the qualification table (docs/NVIDIA_V100.md:93) [M-in-repo], though that arm bundled `STRATA_Q8_INPLACE`.

---

## 5. Effort & risk ranking (weeks = focused engineering; risk = regression to single-card path when TP is off)

| Rank | Scope | Weeks | Perf ceiling | Single-card regression risk |
|------|-------|-------|--------------|------------------------------|
| 1 | **Head TP** (peer split, greedy-identical) | 2–3 (loader split + peer buffers + merge + serve path + parity kit + docs) | +4–6% decode [E], +VRAM slots | **Low** — all new code guarded by `tp_head && peer`; logits are outside all graphs; `NCX_DBG_SKIP` and existing tests unaffected |
| 2 | Cleanup PR: fix/move the dead `NCX_HEAD_SPLIT` branch (ncx_main.cu:1330-1331, dead because :1329 returns first per ncx_kernels.cu:1232) | 0.5 | 0 | Trivial |
| 3 | Trunk TP (device-side sync) | 6–10 | −10%…+5% decode, ~0 prefill | High (graphs, overlaps, elastic KV, pool planner all touched) |
| 4 | Attention-head TP | 4–6 (on top of trunk TP plumbing) | ≤ trunk TP, worse at long ctx | High |
| — | Experts: stay EP (no work) | 0 | n/a | none |
| — | Alternative worth tracking: upstream **#10694 `--layer-split K`** (whole blocks per card, bit-identical, measured 2×A5000: decode +2.3–3.5%, pp8K +10%, pp32K +28%, pp2K −28%, DMTP-5 −10.7% [M-in-repo]) — orthogonal to TP, may be the better 2-card play on this box | — | — | Low |

### Minimal first prototype that proves/kills the idea (on our box)

**Phase 0 — 1 hour, zero code.** Use the existing debug hook `NCX_DBG_SKIP` (ncx_main.cu:5227 parse; `& 2` skips logits when n==1, :5039-5041; `& 4` skips GDP layers; `& 8` skips shared experts; `& 16` skips router/down/up). Arms via `/home/localai/strata/Strata-NVlink/v100/baseline/bench.sh` (arms TSV + per-arm env verification into env-arm.txt — no format change needed):
`base` (67.36 tok/s [M]), `nospec` (NCX_SPEC_MTP=0 [E arm to separate spec-window effects]), `nohead` (NCX_DBG_SKIP=2), `nogdp` (=4), `noshared` (=8).
- Δdecode(base→nohead) = true per-token head cost. **Kill rule: if Δ < 0.45 ms/token (~3%) → head TP ceiling too low and trunk TP is arithmetically dead (its sync tax ≥ its saving) → close the TP project.** If Δ ≥ 0.7 ms/token → build Phase 1.
- Also read the expert hit line: with `nohead` unchanged at 0.8014 [M] we confirm head cost is pure GEMV time, not pool contention.

**Phase 1 — Head-TP prototype (2–3 wks).** Flag `NCX_TP_HEAD=1` (opt-in; requires `--peer-device`), on top of our staging config (NCX_PP_STAGE=64, --tmax 4096, expert cache auto):
- Split `output.weight` at load (ncx_main.cu:1755 + peer alloc via ncx_peer.cu pattern), peer stream GEMV of rows [V/2, 262144) through unmodified `launch_gemv_dm_f32` sub-range, x-plane peer copy, merge kernel; serve-loop peer-logits copy for sampling arms.
- **Measure against baselines [M]:** decode ≥ 69.4 tok/s (+3%) on the 3 decode regimes (target band 67.36 → 69–71); expert-hit ≥ 0.8064 and GPU0 hot-slot count vs base arm (bench.sh slot column); prefill within ±2% of 585.7 @4096 / 1533.7 @16384 [M]; spec cycles (SPEC phases line, ncx_main.cu:5749) window cost Δ ≤ +0.2 ms; TTFT unchanged.
- **Parity:** greedy_divergence.py vs single-card base → expect **0 divergence**; quality_gate.py KLD ≈ 0; `--taps` A/B (both TP-off and TP-on, same prompts) → byte-identical for all block dumps.

If Phase 1 lands < +3%, stop: the remaining scopes have worse arithmetic (§3) and no graph-safe implementation path on this hardware.

---

## 6. Upstream receptivity

Landing path is **plausible only for head TP, implausible today for trunk TP**. Evidence: every prior ncx/NemoChonk TP attempt was closed unmerged — #9900 (Windows CUDA TP+EP), #9420 (STRATA_EP2), #7103 (SYCL 2×B70) — and its scoping issue #10878 is still open; the only live 2-card ncx work is #10694 `--layer-split K`, which maintainers tolerate *because* it is bit-identical k-order; docs/MULTI_GPU.md:96-104 states for the other engine "This is pipeline parallelism, not tensor parallelism", and nc_engine.cu:3373-3391 confirms `--gpus N` is block-range PP there. Meanwhile the *core* engine accepted an NVLink split output head as an opt-in switch (native_head.cpp:162-233; docs/NVIDIA_V100.md:70, qualification table :88-95 with a dual-V100 NV6 protocol) — so "split the head, keep everything else bit-exact" is precisely the change class this project merges.

What would strengthen an ncx PR:
1. Land it inside the existing **peer lane** (`--peer-device`/`ncx_peer.*`), opt-in, greedy **bit-identical** (argue per-logit identity, tie-break parity vs `nc_argmax_f32`), not a new `--tp` axis.
2. Reproduce the docs/NVIDIA_V100.md:86-95 **dual-V100 NV6 qualification table** format for NemoChonk Ultra on our box (interleaved rounds, 3 seeded prompts, needles, GPU0/1 slot counts — slots freed is our strongest independent metric).
3. Bundle the dead-code fix at ncx_main.cu:1330-1331 (or repurpose `NCX_HEAD_SPLIT` → peer-split semantics) so the PR *fixes* rather than forks the head-split seam.
4. Show the negative result for trunk TP with numbers (§3 math + `NCX_DBG_SKIP` attribution arms) — it converts "we want TP" (rejected 3×) into "we measured TP and this is the part that pays", matching the maintainers' measured-`ArchConfig` culture (ncx_arch.hpp:5-11: every table entry must say which card measured it).
5. Do not reopen #10878 with a trunk-TP patch; if anything, reference it from the head-split PR.

---

### Measured vs estimated — explicit
- **Measured (ours, quoted)**: 67.36 tok/s decode & 0.8014 hit single-card; 61–68 tok/s EP flat; prefill 585.7@4K / 1533.7@16K / 1124.9 / 627.6 and copy counts 12,387/24,800/49,516; 10 KiB/token elastic KV; 48 GiB pack; 262144×3072 head; 48 blocks; 512×top-10.
- **Measured (in-repo, cited)**: docs/NVIDIA_V100.md:88-95 table (dual-V100 NV6 core-engine arms, +151 slots), #10694 deltas, ncx_arch.hpp V100 entry numbers.
- **Estimated (this study)**: 0.86 GiB head bytes (S8_K 17/16 B/elt formula from ncx_main.cu:1408); ~2.2–2.6 GiB trunk; all ms/µs figures above; 800/150/13 GB/s bandwidths; slot size ~3.5 MiB; all % ceilings.
- **Verified code sites** (not re-derived, confirmed in-tree): ncx_main.cu:5299-5310 (≤2 GPU), :1329-1331 (dead head_split branch), :436-445 (elastic auto), :1401-1450 (plan), :1755 (head load), :4940-4965 (graphs), :5038-5042 (logits outside graphs), :5039-5041 (NCX_DBG_SKIP), ncx_sm86_trunk.cuh:277 (N-partitioned grid), ncx_peer.hpp:1-11/7-9, ncx_peer.cu:376-402 (mailbox graph), ncx_dmtp.inc:392-519, ncx_spec2.inc:653-693, ds4_model.hpp:64-67, ds4_kernels.cuh:307-324, native_head.cpp:162-233.