# Comment draft for #11236 — independent 0-ULP verification of the AVX2 dot kernels, plus an AVX2 timing table (and one regression)

Target: https://github.com/Niko1221/Strata/pull/11236 — post as a **comment**, not a review.
Status: **posted 2026-12-27** as a comment → <https://github.com/Niko1221/Strata/pull/11236#issuecomment-8121972768>.
The body below is what was sent (everything under the `---`).

---

We run Strata on 2×V100 16 GB (Linux, ncx engine, `NemoChonk-Nano-95B-A7B-Ultra.strata`), on a tree pinned to
`b931c3063` (v0.2.41) + our own patch series. `IQ2_XS × Q8_K` is exactly what our chat model is quantised in, and
those `kTable` rows are what the CPU expert pool resolves through
(`engine/include/strata/kernels/cpu/pool_quant.hpp:55` → `sq::checked_dot_kernel`), so we pulled just the
`engine/src/quant/x86/dot_avx2.cpp` hunks of your PR as a standalone patch (it applies cleanly at that base; the
dsv41 hunks are the only conflict — `engine/src/dsv41/ds4_model.cu`) and tested them. Two useful results, one caveat.

**1. Your "bit-identical (0-ULP)" claim holds, for all three new kernel families.** We could not find a test for
these kernels in the PR, so here are numbers. Method: build the *unpatched* `dot_avx2.cpp` and the patched one as
two binaries; in each, the oracle is the plain `avx2::dot_*_q8_K` in that same binary. Random blocks regenerated
every iteration (so nothing can be memoised), one pinned core, best-of-7.

```
shape              iterations              ulp_bad   nan_only
dot_*_opt          200k / type                  0          0
dot_*_x4_avx2      200k / type                  0          0
dot_*_mt_avx2      20k × (32 rows × 8 tok)      0          0   (5.12M compared cells)
```
`ulp_bad` = both results finite and unequal; `nan_only` = exactly one side non-finite. Those two counters are worth
separating, by the way — comparing with `==` alone makes `NaN` compare unequal, and random bytes put NaN/Inf in the
`d`/scale halves frequently enough that our first run reported 116351/200000 "mismatches" on `iq2_xs_opt` for a
kernel that is in fact exact. If you ever add the 0-ULP check to CI, `std::isfinite` on both sides first saves
someone the same debugging loop we just went through.

**2. AVX2 timings on an AVX2-only host** (Intel i9-7980XE @ 2.60 GHz, `core` pinned, ns/call; `x4`/`mt` are ns per
row; the win is the `opt new / plain new` pair measured inside one binary):

```
type      plain new   opt new  opt speedup  x4 speedup  mt speedup
iq2_xs        217.1     167.1        1.30x       1.19x       2.04x
iq2_xxs       278.7     226.8        1.23x       1.48x       2.66x
iq1_s         186.4     138.8        1.34x       1.31x       1.82x
iq1_m         203.8     300.4        0.68x       0.78x       1.43x
```

So a real win for IQ2_XS/IQ2_XXS/IQ1_S, and the multi-token shape is the best case (1.8–2.7×) — but **IQ1_M gets
slower on the two single-token shapes** (0.68× single row, 0.78× x4), while its `mt` shape still gains 1.43×. Since
`ENTRY_OPT(IQ1_M, Q8_K, iq1_m_q8_K)` binds `dot_iq1_m_q8_K_opt` into `kTable` unconditionally — and that is the entry
`checked_dot_kernel` resolves for a single-row dot — a CPU-experts deployment running IQ1_M experts would regress. A
guard on that one entry (keep `ENTRY(...)` for IQ1_M single-row, take `_mt_avx2`) would make the upgrade strictly
non-negative on this CPU. Happy to be wrong about it — it may well be AVX-512-specific tuning that
just does not pay off on a Skylake-X-class AVX2 core; we have no AVX-512 machine to check that.

One doc nit that cost us a wrong first result: `dot_X_mt_avx2(n, w, row_bytes, acts[], nt, out[], r0, r1, scale)`
fills `out[t][i] = dot(row r0+i, act t) * scale`, i.e. `nt × (r1-r0)` floats, over the whole row range — the
signature alone reads like one float per token. We passed one float per token and asked for 64 rows, so the kernel
read past a 4-row fixture and wrote past every output slot; that is why our first two runs of this column looked
both bit-wrong and 4–7× slower per row. A one-line contract comment above each `_mt_avx2` would stop the next
integrator from doing the same.

**What we cannot speak to:** no sm_80/89/90 card here, so nothing in the PTX MMA/WMMA prefill work is exercised;
no dsv41 model family, so the 9 dsv41 files are untested (and they conflict at our base); the multi-GPU
borrow/DMA changes were not exercised either. Also worth flagging that our absolute ns numbers carry a warning:
comparing `plain` across the two binaries drifted 1.34× for `iq2_xxs` even though the control kernel is
byte-identical code — pure layout/I-cache effect at ~200 ns/call on this box. The within-binary ratios above are
the trustworthy ones.

We are not asking for a merge decision. Our own adoption is blocked by config, not by your patch: our accepted
regime keeps experts GPU-resident, so the CPU dot path we measured is never executed, which means the only thing
this gives us today is confidence in the bit-identity of the new kernels. The harness is MIT and small if it is
useful to you: `v100/baseline/dot_avx2_ab.{cpp,sh}` + `v100/patches/pr11236-dotavx2-only.patch` at
https://github.com/Fallen-Short/Strata-NVlink (`cd <box> && v100/baseline/dot_avx2_ab.sh`, no GPU needed). We can re-run the whole
thing against `v0.2.44` — say the word if that is worth having on the PR.
