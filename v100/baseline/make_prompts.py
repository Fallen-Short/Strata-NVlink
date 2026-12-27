#!/usr/bin/env python3
"""make_prompts.py - build the fixed NemoChonk prompt corpus the V100 baseline measures with.

Uses the pack's own Tekken v15 tokenizer (terminal/tools/nemochonk_tokenizer.py) and the model's own chat
template, so the ids are exactly what `ncx serve` would feed the engine. No randomness: the same pack and
the same arguments always give byte-identical ids, which is what makes the arms comparable.

The file format is what `ncx golden|bench|gen|ident --prompts FILE` parses: a top-level JSON ARRAY of
objects with "id" and "ids" (token ids). Metadata goes to a sidecar FILE.meta.json instead.

    python3 make_prompts.py --pack /data/models/NemoChonk-Nano-95B --out corpus/prompts.json --long 16384
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL_TOOLS = None


def find_repo() -> Path | None:
    # On a box where only v100/ was copied, there is no checkout above this directory - but the pinned source
    # is still on disk as the docker build's worktree, so accept an explicit pointer to terminal/tools first.
    cands = []
    for var in ("STRATA_SRC", "STRATA_TOKENIZER_TOOLS"):
        env = os.environ.get(var)
        if env:
            p = Path(env).expanduser()
            cands += [p, p.parent.parent]   # a checkout root, or terminal/tools -> its root
    for p in (*cands, HERE.parent.parent, HERE.parent.parent.parent, Path.home() / "strata-baseline"):
        if (p / "terminal" / "tools" / "nemochonk_tokenizer.py").is_file():
            return p
    return None


def codec_for(tokenizer_dir: Path):
    root = find_repo()
    if root is None:
        sys.exit(
            "cannot find terminal/tools/nemochonk_tokenizer.py. Run this from inside the Strata checkout "
            "(the v100/baseline directory lives under it), or point STRATA_SRC at a checkout root - for a "
            "docker-built image that is ~/strata-baseline/worktrees/docker-<label>."
        )
    # two paths: nemochonk_tokenizer / strata_tokenizer live in terminal/tools, while ChatCodec.render imports
    # strata_control.nemochonk_family (the real token ids) one level up in terminal/.
    sys.path.insert(0, str(root / "terminal" / "tools"))
    sys.path.insert(0, str(root / "terminal"))
    import nemochonk_tokenizer as nt  # noqa: E402

    return nt.ChatCodec.from_dir(tokenizer_dir), nt


def find_tokenizer_dir(pack: Path, override: str | None) -> Path:
    if override:
        d = Path(override)
        if not (d / "tokenizer.json").is_file():
            sys.exit(f"--tokenizer-dir {d} has no tokenizer.json")
        return d
    cands = [pack / "tokenizer", pack]
    if pack.is_file():  # a .strata pack can be a single file: look beside it
        cands = [pack.parent / "tokenizer", pack.parent]
    for d in cands:
        if (d / "tokenizer.json").is_file():
            return d
    sys.exit(
        f"no tokenizer.json under {pack}.\n"
        "  pass --tokenizer-dir <the pack's tokenizer/ folder> (it carries tokenizer.json + chat_template.jinja)"
    )


NEEDLE = "the deployment id is NFV-70-2291-7c4d and the retry budget is eleven"

SHORT = [
    (
        "retrieval_256",
        "Read the following operational note and answer the question at the end in one line.\n\n"
        f"NOTE: A dual V100-SXM2 serving pod keeps its expert tier pinned and the KV cache in int8. "
        f"Promotion is LRU over the resident slots, and a borrowed prefill chunk must be restored by the first "
        f"decode step or the pool is corrupted. The runbook says to check ptxas spill lines, then expert hit "
        f"rate, then clock throttling, in that order. {NEEDLE}. Repeat steps are capped at four per hour. "
        "The peer card never runs dense layers. Attention on Volta is mma.m8n8k4 for prompt passes.\n"
        "Question: what is the deployment id, and how many steps are the repeat cap?",
    ),
    (
        "code_384",
        "Write a C++20 header-only lock-free single-producer single-consumer ring buffer for power-of-two "
        "capacity with alignas(64) separated head/tail, an acquire/release memory order pair, a non-templated "
        "try_push/try_pop over void* plus a typed wrapper, and a size() that is not exact under concurrency "
        "but never negative. Add a short comment on why the dummy-slot technique is avoided here, and a unit "
        "test main() that pushes 1M items from the producer while a consumer drains and asserts the total and "
        "the ordering. Do not use mutexes, atomics are allowed.",
    ),
    (
        "prose_384",
        "Explain, in three sections of about one paragraph each, why a mixture-of-experts prompt path on a "
        "Volta tensor core behaves differently from an Ampere one: first what the tensor core can and cannot "
        "do on sm_70 compared to sm_80, then what that does to an expert MLP that is fed MXFP4 weights and "
        "int8 activations, and finally why a bit-identical result is still possible in that situation and what "
        "it costs in occupancy. Keep the tone engineering-note, no bullet lists.",
    ),
]

FILLER = [
    "The expert cache is an LRU over fixed slots; a miss is a pinned host read that the copy stream overlaps "
    "with the layer compute, so the cost of a miss is only the part the stream cannot hide.",
    "Prefill borrows the cold hot slots for its row scratch and must hand them back on the first decode step, "
    "which is why a prefill chunk boundary is a correctness point and not only a throughput one.",
    "On Volta the dense projections run as FP16 tensor-core GEMMs after a BF16 convert, because BF16 has no "
    "hardware path before Turing and the alternative is an FP32 SIMT kernel.",
    "The sparse indexer scores every block of the context before the attention kernel runs, so a faster "
    "indexer makes attention cheaper twice: fewer blocks, and a better-behaved gather.",
    "A peer card that only holds experts still costs NVLink bandwidth on every routed token, which is why "
    "the resident-slot ratio changes decode speed more than the total VRAM budget does.",
    "Speculative decoding is turned off when the plan cannot keep enough experts resident, because the "
    "verify window multiplies the expert traffic of a token that gets rejected anyway.",
    "Quantization choices move the crossover between compute-bound and copy-bound: an activation quant is "
    "cheap to compute but changes the accumulation order, and a weight quant only helps if the loader stops "
    "being the bottleneck.",
]


def build_long(codec, base_text: str, target: int) -> list[int]:
    """Reach exactly `target` ids by appending filler paragraphs and trimming the tail."""
    ids = codec.encode(base_text)
    unit = codec.encode("\n\n" + " ".join(FILLER))
    while len(ids) < target:
        ids = ids + unit
    return ids[:target]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True, help="path to the NemoChonk .strata pack (folder or file)")
    ap.add_argument("--tokenizer-dir", help="the pack's tokenizer/ folder (default: <pack>/tokenizer)")
    ap.add_argument("--out", required=True, help="prompts.json to write (consumed by ncx --prompts)")
    ap.add_argument("--long", type=int, default=16384, help="token length of the long-context prompt (default 16384)")
    ap.add_argument("--effort", default="high", help="reasoning_effort for the chat template: low|high|max")
    ap.add_argument("--no-chat", action="store_true", help="tokenise the raw text instead of the chat rendering")
    a = ap.parse_args()

    pack = Path(a.pack).expanduser()
    tdir = find_tokenizer_dir(pack, a.tokenizer_dir)
    codec, nt = codec_for(tdir)

    out_path = Path(a.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = []
    for pid, text in SHORT:
        if a.no_chat:
            ids = codec.encode(text)
            rendered = text
        else:
            rendered = codec.render([{"role": "user", "content": text}], reasoning_effort=a.effort)
            ids = codec.encode(rendered)
        prompts.append({"id": pid, "kind": "short", "text": rendered, "ids": ids})

    long_seed = SHORT[0][1] + "\n\n" + " ".join(FILLER)
    long_ids = build_long(codec, long_seed, a.long)
    prompts.append(
        {
            "id": f"context_{a.long}",
            "kind": "long",
            "note": "ids are truncated to exactly this length; the needle sentence is in the first paragraph",
            "ids": long_ids,
        }
    )

    out_path.write_text(json.dumps(prompts), encoding="utf-8")
    meta = {
        "pack": str(pack),
        "tokenizer_dir": str(tdir),
        "effort": a.effort,
        "chat": not a.no_chat,
        "vocab_note": "Tekken v15, 262144 ids; [INST]=3 [/INST]=4 [THINK]=34 [/THINK]=35",
        "lengths": {p["id"]: len(p["ids"]) for p in prompts},
        "sha256_ids": None,
    }
    h = 0
    for p in prompts:
        for i in p["ids"]:
            h = (h * 1000003 + i) & 0xFFFFFFFFFFFFFFFF
    meta["ids_hash"] = f"{h:016x}"
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"wrote {out_path} ({len(prompts)} prompts) and {out_path.with_suffix('.meta.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
