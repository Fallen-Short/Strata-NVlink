# Plan: staged prefill on GPU0 + resident decode on both cards (hybrid placement)

Status: **planned, not started**. Owner: agent (build/measure), user (approves box downtime windows).
Created: 2026-12-28. Evidence base: `docs/REPORT.md` §9.6, §9.8, §9.9, §9.18, §9.19.

---

## 1. Objective

Make one engine process deliver, in the **same run**, both of the wins we have already measured
separately:

| regime | measured today | source |
| --- | --- | --- |
| staged prefill, 1 card (`b1` + `NCX_PP_STAGE=64`) | **1523.9 tok/s @ 16K** (926.8 unpatched), decode ~67 tok/s at pos 185 | §9.6, §9.18 |
| `--peer-pool` residency, 2 cards | **62.5 tok/s decode @ 16K depth** (43.2 without), 661 tok/s prefill @ 16K | §9.9 |

Target shape: **prefill close to the staged single-card number, decode close to the peer-pool
number** — i.e. stop choosing between §9.9's two columns.

Definition of done: either (a) an image + arm that passes the acceptance gate in §7, or
(b) a recorded negative result (§9.20) with traces showing why the shape is not reachable,
plus the upstream question posted with our data.

## 2. Non-goals

- Not a general 2-card scheduler, no per-request placement policy (that is Route 1: two containers).
- Not a v0.2.44 pin upgrade (rejected in §9.16; `v100/` re-export stays box-only until separately decided).
- No numerics-changing knobs (`NCX_KV_TYPE`, expert dtype, trunk dtype). Parity is a gate, not a tuning axis.
- No change to the production serving container until the gate passes.

## 3. Mechanism, as read from the pinned tree (`b931c3063` + Batch 0/1, `~/strata-baseline/worktrees/docker-b1`)

All paths relative to `engine/src/nemochonk/ncx/`.

1. **Staging borrows local VRAM, it does not compute remotely.** `Engine::pp_begin`
   (`ncx_main.cu:3227–3270`) takes VRAM "from the coldest hot expert slots" to hold row scratch +
   the layer-major super-batch buffers + the static `ExpDesc` staging plan; `pp_end`
   (`:3440–3501`) returns it, zero-copying untouched lent slots, and the restore is counted inside
   prefill (`:5876`). Contract comment `:567`: *"The first decode step (or pp_end) puts the evicted
   experts back into the very same slots, so decode sees the same pool."*
2. **Peer-owned experts are already excluded from the local pool.** Sizing/order: `:2571`
   `if (peer) order.erase(... peer_own1[g] != 0 ...)`; decode dispatch skips them at `:4066`.
   Card 1's experts are reached over P2P, not through `tier`.
3. **The only thing that forbids the combination is one clause**, `ncx_main.cu:3236`:
   ```cpp
   if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
   ```
   `peer` is `std::unique_ptr<ncx::PeerExperts> peer` (`:725`), created by
   `Engine::setup_experts_peer()` (`ncx_peer_engine.inc:5,16`); `e.peer_pool = e.peer_dev >= 0 && peer_pool_arg`
   (`ncx_main.cu:5388`).
4. **Guard we must not trip over:** `--peer-device` on this pack falls into `one_card()`
   (`ncx_peer_engine.inc:13–31`), which prints `"[ncx] peer: peer plan: the two cards cannot hold all experts
   (experts 42.21 GiB, room 9.38 GiB on GPU0 + 14.56 GiB on GPU1)"` then
   `"[ncx] peer: %s; running the experts on GPU0 alone (as without --peer-device). NCX_PEER_STRICT=1 exits instead"`
   and **resets** `peer`, `peer_dev`, `peer_pool` before re-running `setup_experts()`. So every test arm that
   claims peer residency must run with **`NCX_PEER_STRICT=1`** (exit 6 on refusal), or it silently measures §9.19's
   single-card mode.

## 4. Chosen design

**D1 — env-gated gate lift (one line).** In `pp_begin`, replace `|| peer` with
`|| (peer && !std::getenv("NCX_PP_PEER_ALLOW"))`.

- Default behaviour is byte-identical (env unset) → safe to carry, safe to propose upstream.
- Activates with `NCX_PP_PEER_ALLOW=1` together with `--peer-pool`, `NCX_PP_STAGE=64`, `NCX_PEER_STRICT=1`.
- Rejected alternatives:
  - **D2 two containers + routing** — works today, but two processes cannot both own a 16 GB card; needs a
    placement-swap policy we do not have. Kept as fallback (Route 1).
  - **D3 runtime mode flip inside one process** (prefill → staged, then grow residency) — residency is decided
    at `setup_experts()` time (P2P handles, IPC, slot maps); a mid-process flip is a re-init of the expert
    tier, not a flag. Larger, riskier, no measurable upside over D1.

## 5. Step plan

Durations assume the box as it stands (BASE `b931c3063` = v0.2.41, `strata-exp:b1`/`:b0` images present,
pack cached). "Downtime" = the serving container `strata` on `:8080` is stopped, which takes this chat's
model with it.

| # | Step | Gate to proceed | Time | Downtime |
| --- | --- | --- | --- | --- |
| 0 | Upstream question + patch draft | user says go | 15 min | none |
| 1 | Produce `0001-...patch`, `git apply --check` clean on a clean `b931c3063` worktree | clean apply + default-path diff = 1 hunk only | 10 min | none |
| 2 | Build image `strata-exp:ppp` | build green, `BUILD.json` records patch, `ptxas` spill count within ±5 % of `b1`'s | ~35 min | none |
| 3 | Parity smoke: hybrid arm vs `strata-exp:b1` on greedy + golden at 1 depth | token streams identical; golden md5s identical | 5 min | ~4 min |
| 4 | Performance sweep, 3 arms × 4 depths | see §7 decision rule | ~20 min | ~20 min |
| 5 | Tuning pass (only if a single knob is the blocker) | re-run step 4 with the winning setting | ~20 min | ~20 min |
| 6 | Write up (§9.20 accept or reject), upstream reply with numbers, commit | — | 20 min | none |

### Step 0 — upstream + draft (free)

- Post on the sp-pp-pool / `#10671` thread: *"Is `|| peer` in `pp_begin` a correctness requirement or a
  never-tested combination? On a 2×V100 rig, peer-owned groups are already erased from the local pool order
  (`ncx_main.cu:2571`) and skipped in dispatch (`:4066`), so staging would only ever evict GPU0-local slots.
  We measured prefill 1523.9 tok/s staged-single-card vs 661 tok/s peer-pool at 16K."* Keep it factual; ask
  whether a `NCX_PP_PEER_ALLOW` opt-in would be welcome as a PR.
- Record the comment + link in `upstream/STATUS.md`.

### Step 1 — patch (free)

- Write `v100/series/batch5/peer-stage/0001-Batch-5-ncx_pp-allow-staged-prefill-under-peer-pool.patch`
  in the repo tree, and the same file on the box at `~/v100/series/batch5/peer-stage/`.
- Patch body must: (a) add the env check at `:3236`; (b) log once at activation, e.g.
  `[pp-pool] staging enabled with peer residency (NCX_PP_PEER_ALLOW)` so traces are unambiguous;
  (c) no other edits.
- Verify on the box. `~/strata-baseline/worktrees/docker-b1` **is** a git checkout at
  `HEAD = b931c30634583e5db46bb8ef95433b13d588c249` whose *working tree* carries Batch 0/1 as unstaged
  modifications (`git status --porcelain` shows ` M engine/src/nemochonk/ncx/ncx_main.cu` etc.), which is exactly
  the content `docker_build.sh --patches all` reproduces. So validate the patch against the working tree, not against
  a clean BASE:
  ```bash
  git -C ~/strata-baseline/worktrees/docker-b1 apply --check --verbose \
    ~/v100/series/batch5/peer-stage/0001-*.patch && echo APPLY_OK
  ```
  If instead we ever want the patch standalone against pristine BASE, regenerate it from
  `~/strata-baseline/docker-ctx/ppp` (the build's own context tree) rather than editing by hand.

### Step 2 — build (no downtime)

```bash
(setsid nohup ~/v100/baseline/docker/docker_build.sh --label ppp --patches all \
   --extra-patch ~/v100/series/batch5/peer-stage/0001-*.patch \
   > ~/v100/logs/build-ppp.log 2>&1 < /dev/null &)
# then:
docker run --rm --entrypoint cat strata-exp:ppp /opt/strata-exp/BUILD.json
grep -c "bytes spill" ~/strata-baseline/logs/docker-ppp.log
```
Expected `patches=` value ends with the batch-5 patch name. Compare `bytes spill` against `strata-exp:b1`'s
build log; a large jump in spill lines in the touched file is a reason to look at the generated code, not to
proceed.

### Step 3 — parity smoke (short downtime)

Use the accepted parity path (golden + greedy) rather than a new script; minimum useful check:

```bash
~/v100/baseline/decode_curve.sh strata-exp:b1 strata-exp:ppp --lengths "4096" --extra "--peer-pool"
# with env on the ppp arm only (needs the --env extension below)
```
Gate: greedy token ids byte-identical to the `b1` non-peer-pool reference AND golden md5s identical. If
tokens differ, stop — the combination is not numerics-neutral and this becomes a correctness investigation.

### Step 4 — performance sweep (~20 min downtime)

Prereq (small tooling edit, do in repo + box): **add `--env KEY=VAL` to `decode_curve.sh`** (it currently
hardcodes `-e NCX_PP_STAGE=${NCX_PP_STAGE:-64}` at `decode_curve.sh:114`; accept repeated `--env` flags into
an array appended to the `docker run` env list). This keeps every arm under one harness.

Arms (all `--lengths "1024 4096 16384"`, `--gen 96`, same pack, same pinned `NCX_PP_STAGE=64`):

| arm | image | flags | env |
| --- | --- | --- | --- |
| A (staged, 1 card) | `strata-exp:b1` | (none) | `NCX_PP_STAGE=64` |
| B (peer-pool) | `strata-exp:b1` | `--peer-pool` | `NCX_PP_STAGE=64 NCX_PEER_STRICT=1` |
| H (hybrid) | `strata-exp:ppp` | `--peer-pool` | `NCX_PP_STAGE=64 NCX_PEER_STRICT=1 NCX_PP_PEER_ALLOW=1` |

Run as one command (single downtime window):
```bash
(setsid nohup ~/v100/baseline/decode_curve.sh strata-exp:b1 strata-exp:ppp \
   --lengths "1024 4096 16384" --extra "--peer-pool" > ~/v100/logs/hybrid-sweep.log 2>&1 < /dev/null &)
```
(A has to run without `--extra`; if the script's per-image/per-extra tagging makes that awkward, run A
separately — it is the same script, so the numbers stay comparable.)

Capture per arm, from the run's `.txt` trace (this is the part that answers *why*):
- `[ncx] experts:` line → GPU1 expert count + GPU0 pool slot count (residency: A ~2923, B 7643, H 7643 expected).
- `[pp-pool] prefill chunk ... (super N, S=k, decode ...)` → does staging actually engage under peer, and to what `S`?
- `[pp-pool] + N staging slots ... scratch region now M slots` → 64 expected; 256 means auto-grow ate `pp_lm` (§9.16 lesson).
- `[pp-pool] restored N experts (...), X ms issue` and `[pp-pool] PCIe during the prefill: ... GiB/s` → restore cost and PCIe pressure vs peer traffic.
- `[ncx] peer: peer plan:` / `NCX_PEER_STRICT` refusal → any arm showing this is void.

### Step 5 — tuning pass (conditional)

Only if H engages staging but lands short: `NCX_PP_FRAC` (`:3243`, default 0.8) and `NCX_PP_STAGE`
(`:3245`, 64 → 32/96) are the two in-tree knobs that change how much of the pool staging borrows;
`--peer-share0` (`ncx_main.cu:5252 peer_share0_arg`) rebalances how much of the expert set card 0 keeps,
which is the closest thing to "give prefill more room on GPU0". One variable per run, 2 depths
(4096/16384), ~8 min each.

### Step 6 — write-up

- Accept → §9.20 with the arm table, the traces, and the driver change needed to run it in production
  (`STRATA_SET` flags + `NCX_PP_PEER_ALLOW=1` + `NCX_PEER_STRICT=1`), then open the upstream PR.
- Reject → §9.20 as a negative with the same traces (that is a useful answer to §9.19's open route), and
  pivot the effort to Route 1 (two containers) or the chat-depth peer-pool flip (both §9.9/§9.10).

## 6. Risks and mitigations

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Small local pool under peer-pool caps `S` (win never materialises) | **medium-high** — §9.6's +96 % borrowed against a 2923-slot pool; peer-pool leaves ~half | Read `super N, S=k` first; if `S=1` the result is already explained and Step 5 decides whether it's knob-limited |
| Prefill becomes NVLink-bound instead of PCIe-bound | medium | Compare the PCIe/peer lines; if prefill time tracks peer reads, the shape is fundamentally not reachable on this rig |
| `pp_end` restore competes with peer decode | medium | Restore ms are printed per chunk; compare H vs A at 4K and 16K |
| An arm silently falls back to single card (`one_card()`) | low with strict | `NCX_PEER_STRICT=1` on all peer arms + grep traces for `peer plan:` before reading any number |
| Numerics differ (gate not neutral) | low (placement-only change; §9.9's two modes were byte-identical) | Step 3 is a hard gate |
| Build perturbation changes unrelated kernels | low | spill-count check vs `b1`; greedy parity in Step 3 |
| Downtime annoys the user's other traffic | certain | Steps 3–5 are pre-announced, single-window, ≤20 min; never start a measurement run without a fresh go-ahead |

## 7. Acceptance gate (pre-registered, decided before Step 4)

Hybrid is adopted for the rig **only if all** of:

1. **Correctness**: greedy token streams identical to the `b1` reference AND all 4 golden files byte-identical.
2. **Prefill**: at depth 16384, `H ≥ 1.25 × B` (i.e. ≥ ~826 tok/s), and at 4096, `H ≥ 0.95 × A`.
3. **Decode**: at depth 16384, `H ≥ 0.95 × B` (≥ ~59.4 tok/s); at 1024, `H ≥ 0.95 × B`.
4. **Traces**: `super ≥ 4096, S ≥ 2` on the H arm and `+ 64 staging slots` (not 256) — otherwise the arm is labelled
   "staging did not engage" and the result is a mechanism finding, not a speed finding.

If 1 passes but 2 or 3 fail, the conclusion is recorded as: *the two wins are not both reachable inside one
process on 2×V100*, and Route 1 (two containers) becomes the recommendation.

## 8. Artifacts to produce

- `v100/series/batch5/peer-stage/0001-Batch-5-ncx_pp-allow-staged-prefill-under-peer-pool.patch` (repo + box).
- `v100/baseline/decode_curve.sh` with `--env` support (repo + box).
- Box logs: `~/v100/logs/build-ppp.log`, `~/strata-baseline/logs/docker-ppp.log`,
  `~/v100/logs/hybrid-sweep.log`, and the run's `~/strata-baseline/logs/decode-curve-*.txt|json`.
- `docs/REPORT.md` §9.20 (accept or reject), `upstream/STATUS.md` entry for the Step 0 question.
- Commit(s) to `Fallen-Short/Strata-NVlink` with the `Co-authored-by: pi-webapp <pi-webapp@emath.top>` trailer.

## 9. Open questions to resolve during execution

- Is `|| peer` correctness or inertia? (Step 0's answer may change Step 6's framing, and may pre-approve the PR.)
- Does the production container (`STRATA_SET=peer-device=1 ...`) want this mode at all, given §9.10's finding that
  the mode choice is answer-length dependent? Adoption may end up as "hybrid for chat depth, peer-device for long
  prefill" rather than a global switch.
- Should drivers start passing `NCX_PEER_STRICT=1` unconditionally when a peer split is intended? It will turn
  today's silent fallbacks into hard failures — valuable, but it must be a deliberate change (§9.19).
