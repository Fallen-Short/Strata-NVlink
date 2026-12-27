#!/usr/bin/env python3
"""greedy_divergence.py - quantify "parity: DIFFERS" for a non-bit-identical opt-in PR.

  ./greedy_divergence.py results/docker-b3sum/pp_b1/r1/greedy.txt results/docker-b3sum/pp_b3sum/r1/greedy.txt

`bench.sh` writes one `greedy.txt` per arm per round (raw `ncx gen --gen $GREEDY` stdout). bench.sh can only
say identical-or-not; this says *where and how much*, which is the number a decision needs. Motivating case:
PR #11172 (`NCX_PEER_SUM=1`) reorders expert-row summation - legal numerically, but the last bits move, so a
greedy stream can diverge with nothing wrong. Author's numbers: 97.89 % top-1, KLD 2.58e-03.

Text-level and token-level: timings are normalised out first, then (when `ncx gen` printed an id list) the first
diverging token position and overall token agreement are reported, beside the char-level view. That is enough to
tell "differs at token ~400 on 1 of 4 prompts" from "differs immediately everywhere". Divergence is not error -
report it beside the throughput delta and read the first one or two divergences before accepting a flag.
"""
import argparse
import re
import sys

MARK = re.compile(r"\n(?:(?:={3,}|-{3,}|#{3,})\n)")

# `ncx gen` prints wall-clock on the same line as the continuation ("... prefill 185 tok 1.406s | decode 32 tok
# 0.470s (68.0 tok/s) : 34 1073 2731 ..."), so comparing raw text reports a divergence at the first timing digit
# every time. Neutralise timings before diffing, then diff the emitted ids separately when they are present.
TIME = re.compile(r"\d+(?:\.\d+)?s\b")
RATE = re.compile(r"\(\d+(?:\.\d+)? tok/s\)")
IDSEP = re.compile(r"(?:\|\s*)?:\s")


def normalize(text: str) -> str:
    return RATE.sub("(TOKS/s)", TIME.sub("Ts", text))


def ids_of(text: str):
    """The emitted continuation as a list of token ids, when gen printed one ("... : 34 1073 2731")."""
    tail = IDSEP.split(text, 1)
    if len(tail) != 2:
        return None
    toks = tail[-1].split()
    if not toks or not all(t.isdigit() for t in toks[:8] if t):
        return None
    return toks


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
        a, b = normalize(A[i]), normalize(B[i])
        if a == b:
            agree += 1
            print(f"block {i+1}: identical ({len(a)} chars)")
            continue
        # token-level view first, when gen printed ids: "token 412 of 512 differs" is the decision-relevant
        # number, "char 36 differs" is not
        ia, ib = ids_of(a), ids_of(b)
        if ia and ib:
            m = min(len(ia), len(ib))
            k = 0
            while k < m and ia[k] == ib[k]:
                k += 1
            same = sum(1 for x, y in zip(ia, ib) if x == y)
            if k == m:
                print(f"block {i+1}: ids identical ({len(ia)} vs {len(ib)} emitted), text differs otherwise")
            else:
                print(f"block {i+1}: ids DIFFER at position {k} of {m}; token agreement {100.0*same/max(len(ia),len(ib)):.2f} % "
                      f"(A[{k}]={ia[k]} B[{k}]={ib[k]})")
                print(f"   A: {' '.join(ia[max(0,k-6):k+8])}")
                print(f"   B: {' '.join(ib[max(0,k-6):k+8])}")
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
