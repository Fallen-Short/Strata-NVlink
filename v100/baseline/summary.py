#!/usr/bin/env python3
"""summary.py - fold bench.sh results into one table with deltas and parity verdicts.

    python3 summary.py --results ~/strata-baseline/results/cmp1 --reference base
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys

BENCH_KEYS = ("decode_tok_s", "expert_hit_rate", "vram_used_gib", "ram_used_gib", "max_ctx", "tmax")
KLINE = re.compile(r"kbench T=(\d+)\s+(\S+)\s+(\d+) pairs.*?:\s+([\d.]+) us/layer-call = ([\d.]+) GB/s")


def arms_of(results: str) -> list[str]:
    out = []
    for p in sorted(glob.glob(os.path.join(results, "*"))):
        if os.path.isdir(p):
            out.append(os.path.basename(p))
    return out


def rounds_of(arm_dir: str) -> list[str]:
    def key(p: str) -> int:
        m = re.search(r"/r(\d+)$", p)
        return int(m.group(1)) if m else 0
    return sorted(glob.glob(os.path.join(arm_dir, "r*")), key=key)


def load_json(path: str):
    try:
        with open(path) as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else None
    except Exception:
        return None


def parse_kbench(path: str) -> dict:
    rows = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = KLINE.search(line)
                if m:
                    rows.append({"T": int(m.group(1)), "codec": m.group(2), "pairs": int(m.group(3)),
                                 "us_per_layer_call": float(m.group(4)), "gb_s": float(m.group(5))})
    except FileNotFoundError:
        pass
    if not rows:
        return {}
    return {
        "codec_rows": rows,
        "mean_us": statistics.mean(r["us_per_layer_call"] for r in rows),
        "min_us": min(r["us_per_layer_call"] for r in rows),
        "total_us": sum(r["us_per_layer_call"] for r in rows),
    }


def greedy_text(path: str) -> str:
    try:
        with open(path, errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except FileNotFoundError:
        return ""
    keep = [ln for ln in lines if not ln.startswith("decode ")]
    # Timing must not count as content: two runs of the same arm on the same corpus differ in wall-clock
    # only, and a sha over the raw text would call that a parity break (and hide a real one under noise).
    text = "\n".join(keep)
    text = re.sub(r"\d+(?:\.\d+)?s\b", "Ts", text)
    text = re.sub(r"\(\d+(?:\.\d+)? tok/s\)", "(TOKS/s)", text)
    return text


def md5_set(path: str) -> dict:
    out = {}
    try:
        with open(path, errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    out[parts[1].lstrip("./")] = parts[0]
    except FileNotFoundError:
        pass
    return out


def collect(results: str) -> dict:
    data = {}
    for arm in arms_of(results):
        adir = os.path.join(results, arm)
        prefill, extras, kb, greedy, golden = {}, {}, [], [], []
        for rd in rounds_of(adir):
            bj = load_json(os.path.join(rd, "bench.json"))
            if bj:
                for size, val in (bj.get("prefill_tok_s") or {}).items():
                    prefill.setdefault(str(size), []).append(float(val))
                for key in BENCH_KEYS:
                    if isinstance(bj.get(key), (int, float)):
                        extras.setdefault(key, []).append(bj[key])
            k = parse_kbench(os.path.join(rd, "kbench.out"))
            if k:
                kb.append(k)
            g = greedy_text(os.path.join(rd, "greedy.txt"))
            if g:
                greedy.append(g)
            m = md5_set(os.path.join(rd, "golden.md5"))
            if m:
                golden.append(m)
        data[arm] = {
            "prefill": {k: statistics.mean(v) for k, v in prefill.items()},
            "decode": statistics.mean(extras["decode_tok_s"]) if extras.get("decode_tok_s") else None,
            "hit": statistics.mean(extras["expert_hit_rate"]) if extras.get("expert_hit_rate") else None,
            "vram": statistics.mean(extras["vram_used_gib"]) if extras.get("vram_used_gib") else None,
            "ram": statistics.mean(extras["ram_used_gib"]) if extras.get("ram_used_gib") else None,
            "kbench_mean_us": statistics.mean(x["mean_us"] for x in kb) if kb else None,
            "kbench_total_us": statistics.mean(x["total_us"] for x in kb) if kb else None,
            "kbench_rows": kb[0]["codec_rows"] if kb else [],
            "greedy_sha": hashlib.sha256("\n".join(greedy).encode()).hexdigest()[:12] if greedy else None,
            "golden_sha": hashlib.sha256(json.dumps(golden, sort_keys=True).encode()).hexdigest()[:12] if golden else None,
            "golden_files": len(golden[0]) if golden else 0,
        }
    return data


def parity_cell(got, ref_sha, arm, ref, suffix):
    """Parity cell. Never report IDENTICAL when one side has no data - two empty
    artifacts are equal only as strings, and an empty run is not a parity result."""
    if arm == ref:
        return "REF"
    if not got or not ref_sha:
        return "n/a (no data)"
    return "IDENTICAL" if got == ref_sha else f"**DIFFERS**{suffix}"


def pct(new, ref):
    if not isinstance(new, (int, float)) or not isinstance(ref, (int, float)) or not ref:
        return "-"
    d = 100.0 * (new - ref) / ref
    return f"{d:+.2f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--reference", default=None, help="arm to diff against (default: first arm)")
    a = ap.parse_args()

    data = collect(a.results)
    if not data:
        print(f"no arms under {a.results}", file=sys.stderr)
        return 1
    ref = a.reference or ("base" if "base" in data else next(iter(data)))
    if ref not in data:
        print(f"reference arm {ref!r} not in {sorted(data)}", file=sys.stderr)
        return 1
    R = data[ref]
    sizes = sorted({s for arm in data.values() for s in arm["prefill"]}, key=lambda x: int(x))
    vs = f"vs {ref}"
    print(f"# {a.label or os.path.basename(a.results.rstrip('/'))}  (reference arm: {ref}, "
          f"averaged over rounds)\n")
    head = ["arm", "decode tok/s", vs]
    for s in sizes:
        head += [f"pp{s}", vs]
    head += ["kbench us/call", vs, "hit", "VRAM GiB", "greedy", "golden"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for arm in ([ref] + [x for x in data if x != ref]):
        d = data[arm]
        row = [arm,
               f"{d['decode']:.1f}" if d["decode"] else "-",
               pct(d["decode"], R["decode"])]
        for s in sizes:
            row += [f"{d['prefill'].get(s):.0f}" if d["prefill"].get(s) else "-",
                    pct(d["prefill"].get(s), R["prefill"].get(s))]
        row += [
            f"{d['kbench_mean_us']:.1f}" if d["kbench_mean_us"] else "-",
            pct(d["kbench_mean_us"], R["kbench_mean_us"]) if d["kbench_mean_us"] and R["kbench_mean_us"] else "-",
            f"{d['hit']:.3f}" if d["hit"] is not None else "-",
            f"{d['vram']:.1f}" if d["vram"] is not None else "-",
            parity_cell(d["greedy_sha"], R["greedy_sha"], arm, ref, ""),
            parity_cell(d["golden_sha"], R["golden_sha"], arm, ref,
                        f" ({d['golden_files']} files)"),
        ]
        print("| " + " | ".join(row) + " |")

    print("\n## gates")
    for arm, d in sorted(data.items()):
        if arm == ref:
            continue
        notes = []
        if not d["prefill"] and d["decode"] is None:
            notes.append("**NO DATA** - no bench.json parsed for this arm: nothing was measured, so no "
                         "gate can be read here. Check the rc lines above (a TAB-separated arm table that "
                         "uses spaces instead of tabs reaches docker with an empty image tag).")
        if d["greedy_sha"] and d["greedy_sha"] != R["greedy_sha"]:
            notes.append("greedy continuations DIFFER from the reference - acceptable only for a PR that does not claim bit-exactness")
        if d["golden_sha"] and d["golden_sha"] != R["golden_sha"]:
            notes.append(f"golden artifacts DIFFER ({d['golden_files']} files) - read together with the greedy verdict")
        if d["decode"] and R["decode"] and abs(100 * (d["decode"] - R["decode"]) / R["decode"]) > 5:
            notes.append(f"decode moved {pct(d['decode'], R['decode'])} (outside the +/-5 % band unless the arm claims a decode win)")
        if not d["kbench_rows"] and R["kbench_rows"]:
            notes.append("no kbench rows - kernel-class attribution missing")
        print(f"- **{arm}**: " + ("; ".join(notes) if notes else "clean: greedy and golden match, decode inside +/-5 %"))

    out = os.path.join(a.results, "summary.json")
    with open(out, "w") as f:
        json.dump({"reference": ref, "arms": data}, f, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
