Empty on purpose. `NCX_PEER_PP=1` (upstream #10548) is the peer-pool prefill fix we most want, but it does not
apply at `BASE` (v0.2.41): 8 conflict hunks, and the calls it makes (`ncx::next_serve_prefill_chunk`,
`NCX_SERVE_SUPER`) were introduced after the pin by `0cf920432` "ncx: NVIDIA CUDA Stage 1 & 2 optimizations
(P03, P06-P10, P13, P15, P17, P20, P22)". Re-exporting it here would mean writing that serve-super plumbing
ourselves. It gets revisited when `BASE` moves. Evidence and the full Batch 3 triage: `docs/REPORT.md` §9.13,
`../PROVENANCE.md`.
