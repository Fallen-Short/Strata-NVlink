// dot_avx2_ab.cpp - measure + bit-check the AVX2 dot kernels that PR #11236 adds to engine/src/quant/x86/dot_avx2.cpp.
//
// Why this exists: #11236 optimises IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/MXFP4 x Q8_K dots (they stop being plain
// `ENTRY(...)` rows in the DotKernel table and become `_opt` / `_x4_avx2` / `_mt_avx2` entries), and IQ2_XS is
// exactly what our Qwen3.8-Flash-Next chat model is quantised in. The PR ships no test for the new kernels and
// only claims "bit-identical (0-ULP)". Those kernels are reached from the engine through the CPU expert-pool
// path (`engine/include/strata/kernels/cpu/pool_quant.hpp:55` -> `sq::checked_dot_kernel`), so this is a CPU-side
// expert-eval question, not a GPU one - which also means it can be measured without touching the V100s or the
// serving container.
//
// Built twice, against the library without the slice and with it, then run interleaved by dot_avx2_ab.sh
// (same protocol as engine/tests/clean_p2/run_dot_bench.sh: fixed core, one thread, best-of-K).
//
// Block layouts / strides come from PR #11236's own comments in dot_avx2.cpp:
//   IQ1_S x Q8_K 50 B   IQ1_M x Q8_K 56 B   IQ2_XXS x Q8_K 66 B   IQ2_XS x Q8_K 74 B   MXFP4 x Q8_0 17 B
// Activation blocks: Q8_K = 292 B, Q8_0 = 34 B; 256 elements per block (QK_K).
//
// Random bytes are legal enough to exercise every decode branch and are fed identically to both sides, so the
// mismatch counter is a real 0-ULP check on random input (not an exhaustive proof); timing uses the same rows.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#define STRATA_RESTRICT __restrict
#else
#define STRATA_RESTRICT __restrict__
#endif

namespace strata::quant::avx2 {
typedef void (*Fn1)(int, float* STRATA_RESTRICT, const void* STRATA_RESTRICT, const void* STRATA_RESTRICT);
typedef void (*Fn4)(int, float*, const void* STRATA_RESTRICT, size_t, const void* STRATA_RESTRICT);
typedef void (*FnMt)(int, const void*, size_t, const void* const*, int, float* const*, int, int, float);

// In `plain-only` mode (-DDOTAB_PLAIN_ONLY, used for the control build of the unpatched tree) the new symbols
// do not exist, so only the plain kernels are declared and timed. The point of the control build is to show
// the patch left the plain kernels' codegen alone; the real comparison (plain vs _opt) happens inside the
// patched binary, where both kernels live in the same translation unit.
#ifndef DOTAB_PLAIN_ONLY
#define DECL(N)                                                        \
    void dot_##N(int, float* STRATA_RESTRICT, const void* STRATA_RESTRICT, const void* STRATA_RESTRICT); \
    void dot_##N##_opt(int, float* STRATA_RESTRICT, const void* STRATA_RESTRICT, const void* STRATA_RESTRICT); \
    void dot_##N##_x4_avx2(int, float*, const void* STRATA_RESTRICT, size_t, const void* STRATA_RESTRICT); \
    void dot_##N##_mt_avx2(int, const void*, size_t, const void* const*, int, float* const*, int, int, float);
#else
#define DECL(N)                                                        \
    void dot_##N(int, float* STRATA_RESTRICT, const void* STRATA_RESTRICT, const void* STRATA_RESTRICT);
#endif
DECL(iq2_xs_q8_K)
DECL(iq2_xxs_q8_K)
DECL(iq1_s_q8_K)
DECL(iq1_m_q8_K)
}  // namespace strata::quant::avx2

using namespace strata::quant::avx2;

struct Type {
    const char* name;
    size_t wb;     // weight block bytes
    size_t ab;     // activation block bytes
    Fn1 plain;
#ifndef DOTAB_PLAIN_ONLY
    Fn1 opt;
    Fn4 x4;
    FnMt mt;
#endif
};

static const Type kTypes[] = {
#ifdef DOTAB_PLAIN_ONLY
    {"iq2_xs", 74, 292, dot_iq2_xs_q8_K},
    {"iq2_xxs", 66, 292, dot_iq2_xxs_q8_K},
    {"iq1_s", 50, 292, dot_iq1_s_q8_K},
    {"iq1_m", 56, 292, dot_iq1_m_q8_K},
#else
    {"iq2_xs", 74, 292, dot_iq2_xs_q8_K, dot_iq2_xs_q8_K_opt, dot_iq2_xs_q8_K_x4_avx2, dot_iq2_xs_q8_K_mt_avx2},
    {"iq2_xxs", 66, 292, dot_iq2_xxs_q8_K, dot_iq2_xxs_q8_K_opt, dot_iq2_xxs_q8_K_x4_avx2, dot_iq2_xxs_q8_K_mt_avx2},
    {"iq1_s", 50, 292, dot_iq1_s_q8_K, dot_iq1_s_q8_K_opt, dot_iq1_s_q8_K_x4_avx2, dot_iq1_s_q8_K_mt_avx2},
    {"iq1_m", 56, 292, dot_iq1_m_q8_K, dot_iq1_m_q8_K_opt, dot_iq1_m_q8_K_x4_avx2, dot_iq1_m_q8_K_mt_avx2},
#endif
};

static const int MT_ROWS = 32;   // rows covered by one dot_*_mt_avx2 call (r0..r1); the kernel tiles them 128 at a time

struct Rows {
    int nb;
    size_t row_bytes;          // one weight row = nb blocks
    std::vector<uint8_t> w;    // MT_ROWS weight rows (mt reads all of them: r0..r1)
    std::vector<uint8_t> a;    // nt activation rows
    int nt;
    Rows(int nb_, int nt_, size_t wb, size_t ab, uint64_t seed) : nb(nb_), nt(nt_) {
        row_bytes = (size_t)nb * wb;
        std::mt19937_64 rng(seed);
        w.assign((size_t)MT_ROWS * row_bytes, 0);
        a.assign((size_t)nt * nb * ab, 0);
        for (auto& c : w) c = (uint8_t)(rng() >> 17);
        for (auto& c : a) c = (uint8_t)(rng() >> 17);
    }
    const uint8_t* act(int t) const { return a.data() + (size_t)t * nb * 292; }
    const uint8_t* row(int r) const { return w.data() + (size_t)r * row_bytes; }
};

// A NaN from a garbage scale half is not a disagreement: `s1 == s2` is false for NaN, so plain random bytes
// make a correct kernel look wrong. Count three things instead: mismatches where both sides are finite (a real
// 0-ULP break), cases where exactly one side is NaN/Inf (a real behavioural break), and both-NaN (expected).
static int classify(float a, float b) {
    const bool na = !std::isfinite(a), nb = !std::isfinite(b);
    if (na && nb) return 0;
    if (na != nb) return 1;
    if (a == b && std::signbit(a) == std::signbit(b)) return 0;
    return 2;
}
static double best_ns(int reps, int iters, const std::function<void()>& f) {
    double best = 1e300;
    // one-thread, fixed-core timing lives in the .sh (taskset); here just best-of-K
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) f();
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / (double)iters;
        if (ns < best) best = ns;
    }
    return best;
}

int main(int argc, char** argv) {
    const int nb = argc > 1 ? atoi(argv[1]) : 8;
    const int nt = argc > 2 ? atoi(argv[2]) : 8;
#ifndef DOTAB_PLAIN_ONLY
    const long check_rows = argc > 3 ? atol(argv[3]) : 200000;
#endif
    const int reps = argc > 4 ? atoi(argv[4]) : 7;
    const int iters = argc > 5 ? atoi(argv[5]) : 2000;

    for (const Type& t : kTypes) {
        Rows r(nb, nt, t.wb, t.ab, 987654321ULL);
        const int n = 256 * nb;
#ifdef DOTAB_PLAIN_ONLY
        float sink = 0;
        double ns_plain = best_ns(reps, iters, [&] { t.plain(n, &sink, r.row(0), r.act(0)); });
        std::printf("%-8s nb=%d n=%d plain=%.1f | control build\n", t.name, nb, n, ns_plain);
        if (sink == 12345.678f) std::printf("  (sink)\n");
        continue;
#endif

#ifndef DOTAB_PLAIN_ONLY
        // ---- 0-ULP checks on random blocks ----
        long bad_1 = 0, bad_x4 = 0, bad_mt = 0, nan_1 = 0, nan_x4 = 0, nan_mt = 0;
        const long check_mt = std::min(check_rows, 20000L);   // MT_ROWS x nt oracle calls per iteration
        std::mt19937_64 rng(1234567ULL);
        for (long it = 0; it < check_rows; ++it) {
            // fresh blocks every iteration, so a kernel cannot memoise anything
            for (auto& c : r.w) c = (uint8_t)(rng() >> 17);
            for (auto& c : r.a) c = (uint8_t)(rng() >> 17);
            float s1 = 0, s2 = 0;
            t.plain(n, &s1, r.row(0), r.act(0));
            t.opt(n, &s2, r.row(0), r.act(0));
            const int c1 = classify(s1, s2);
            if (c1 == 1) ++nan_1; else if (c1 == 2) ++bad_1;
            float o4[4] = {0, 0, 0, 0}, p4[4];
            t.x4(n, o4, r.w.data(), r.row_bytes, r.act(0));
            for (int k = 0; k < 4; ++k) {
                p4[k] = 0;
                t.plain(n, &p4[k], r.row(k), r.act(0));
                const int c4 = classify(o4[k], p4[k]);
                if (c4 == 1) ++nan_x4; else if (c4 == 2) ++bad_x4;
            }
            // mt(n, w, row_bytes, acts[], nt, out[], r0, r1, scale) writes out[t][i] = dot(row r0+i, act t) * scale,
            // i.e. one float per (row, token) - MT_ROWS x nt dots per call. Earlier versions handed it one float per
            // token and asked for 64 rows, which is a buffer overrun in both directions and made its numbers garbage.
            if (it < check_mt) {
            std::array<std::array<float, MT_ROWS>, 16> om2;
            const void* acts[16];
            float* outs[16];
            for (int k = 0; k < nt; ++k) { acts[k] = r.act(k); outs[k] = om2[k].data(); }
            const long check_mt = check_rows < 20000 ? check_rows : 20000;   // MT_ROWS x nt oracle calls per iteration
            for (int k = 0; k < nt; ++k) for (int i = 0; i < MT_ROWS; ++i) om2[k][i] = 0;
            t.mt(n, r.w.data(), r.row_bytes, acts, nt, outs, 0, MT_ROWS, 1.0f);
            for (int k = 0; k < nt; ++k) {
                for (int i = 0; i < MT_ROWS; ++i) {
                    float pm = 0;
                    t.plain(n, &pm, r.row(i), r.act(k));
                    const int cm = classify(om2[k][i], pm);
                    if (cm == 1) ++nan_mt; else if (cm == 2) ++bad_mt;
                }
            }
            }
        }

        // ---- timing, ns per call (and per row for the multi-row shapes) ----
        float sink = 0;
        double ns_plain = best_ns(reps, iters, [&] { t.plain(n, &sink, r.row(0), r.act(0)); });
        double ns_opt = best_ns(reps, iters, [&] { t.opt(n, &sink, r.row(0), r.act(0)); });
        float o4[4];
        double ns_x4 = best_ns(reps, iters, [&] { t.x4(n, o4, r.w.data(), r.row_bytes, r.act(0)); }) / 4.0;
        std::array<std::array<float, MT_ROWS>, 16> om2;
        const void* acts[16];
        float* outs[16];
        for (int k = 0; k < nt; ++k) { acts[k] = r.act(k); outs[k] = om2[k].data(); }
        double ns_mt = best_ns(reps, iters, [&] { t.mt(n, r.w.data(), r.row_bytes, acts, nt, outs, 0, MT_ROWS, 1.0f); })
                       / (double)(MT_ROWS * nt);
        std::printf("%-8s nb=%d n=%d plain=%.1f opt=%.1f x4perrow=%.1f mtperrow=%.1f | ulp_bad_opt=%ld ulp_bad_x4=%ld ulp_bad_mt=%ld nan_only_opt=%ld nan_only_x4=%ld nan_only_mt=%ld\n",
                    t.name, nb, n, ns_plain, ns_opt, ns_x4, ns_mt, bad_1, bad_x4, bad_mt, nan_1, nan_x4, nan_mt);
        if (sink == 12345.678f) std::printf("  (sink)\n");
#endif
    }
    return 0;
}
