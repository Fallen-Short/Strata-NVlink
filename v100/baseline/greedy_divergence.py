#!/usr/bin/env python3
"""greedy_divergence.py - quantify "parity: DIFFERS" for a non-bit-identical opt-in PR.

  ./greedy_divergence.py results/docker-b3sum/pp_b1/r1/greedy.txt results/docker-b3sum/pp_b3sum/r1/greedy.txt

`bench.sh` writes one `greedy.txt` per arm per round (raw `ncx gen --gen $GREEDY` stdout). bench.sh can only
say identical-or-not; this says *where and how much*, which is the number a decision needs. Motivating case:
PR #11172 (`NCX_PEER_SUM=1`) reorders expert-row summation - legal numerically, but the last bits move, so a
greedy stream can diverge with nothing wrong. Author's numbers: 97.89 % top-1, KLD 2.58e-03.

Text-level, not token-level: reports first divergence per prompt and overall agreement, which is enough to tell
"differs at token ~400 on 1 of 4 prompts" from "differs immediately everywhere". Divergence is not error - report
it beside the throughput delta and read the first one or two divergences before accepting a flag.
"""
import argparse
import re
import sys

MARK = re.compile(r"\n(?:(?:={3,}|-{3,}|#{3,})\n)")


def blocks(path, tail_only):
    raw = open(path, encoding="utf-8", errors="replace").read()
    chunks = [c.strip("\n") for c in MARK.split(raw) if c.strip()] or [raw]
    if tail_only:
        out = []
        for c in chunks:
            cut = max(c.rfind(m) + len(m) for m in ("[/INST]", "\n###", "assistant\n", "user\n"))
            out.append(c[cut:].strip() if cut > 0 else c)
        chunks = out
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tail", action="store_true", help="compare only the generated tail, not prompt+continuation")
    ap.add_argument("--chars", type=int, default=120, help="how much context to print around each first divergence")
    ns = ap.parse_args()

    A, B = blocks(ns.a, ns.tail), blocks(ns.b, ns.tail)
    print(f"blocks: A={len(A)} B={len(B)}" + ("  (different block counts - check the two runs used the same corpus)" if len(A) != len(B) else ""))
    n = min(len(A), len(B))
    agree = 0
    for i in range(n):
        a, b = A[i], B[i]
        if a == b:
            agree += 1
            print(f"block {i+1}: identical ({len(a)} chars)")
            continue
        lo, hi = 0, min(len(a), len(b))
        while lo < hi and a[lo] == b[lo]:
            lo += 1
        # nearest newline before the divergence = the line the model's output first disagrees on
        line_no = a[:lo].count("\n") + 1
        print(f"block {i+1}: DIFFERS at char {lo} (line {line_no}; len {len(a)} vs {len(b)})")
        print(f"   A: ...{a[max(0,lo-40):lo+ns.chars]!r}")
        print(f"   B: ...{b[max(0,lo-40):lo+ns.chars]!r}")
    if n:
        print(f"\nagreement: {agree}/{n} blocks identical ({100.0*agree/n:.1f} %)")
    return 0 if agree == n else 1


if __name__ == "__main__":
    sys.exit(main())
