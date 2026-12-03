# G001 — pre-registration

Written 2026-12-03 **before the adaptation runs**, after the substrate, world and
evaluator were implemented and after the developer-side feasibility probe
(`feasibility.py`, see §7). Nothing below is changed after the runs; any later
change would be recorded as a deviation in `001-result.md`.

## 1. What we try to find out

Can a system that starts with no hidden state and no way to tell apart two
identical empty ticks acquire, through random structural changes selected by a
scalar score, a structure that uses the past to produce the right output — and
does that structure survive a reset of its dynamic state?

## 2. Exact world (hidden from the system)

- Episode: bit `b ~ Bernoulli(1/2)`, length `L ~ Uniform{1,2,3}`.
- Ticks: `(s,d) = (1,b)` once, then `L` times `(0,0)`. The output bit on the
  **last** empty tick is scored against `b`. No reveal tick, no reset between
  episodes; the stream is continuous and the system starts from all-zero node
  values once per stream.
- The system never sees `b`, `L`, tick index, history or per-tick correctness.
  Adaptation sees only the scalar accuracy over a whole stream.

Clarification made by the agent: `L` is uniform over {1,2,3} (the постановка
says "1–3" without a distribution).

## 3. Substrate (innate, given by the developer — not acquired)

- Wires: `s`, `d`, `n0..n(k-1)`. Node `i` = two-input LUT over two wires
  (any 2 of the 16 truth tables), reading **current** `s,d` and **previous**
  node values; synchronous update; cycles and self-loops allowed.
- Output = one selected wire (a current input or an **updated** node).
- Initial structure: **0 nodes, output = d** (so the prediction on the last
  empty tick is always 0 → ≈50 %).
- Limit: ≤ 12 nodes.

## 4. Adaptation (developer-provided mechanism)

(1+1) random structural hill-climb. Per candidate:

1. Pick uniformly among the **valid** operators:
   - `add` (if k<12): new node, two inputs uniform over all wires incl. itself, LUT uniform over 16.
   - `remove` (if k>0): delete a random node; inputs/output pointing to it are
     re-randomised over remaining wires; higher wires renumbered.
   - `rewire_in` (if k>0): one random input of a random node → random wire.
   - `rewire_out`: output → random wire.
   - `change_fn` (if k>0): LUT of a random node → random one of 16.
2. Evaluate parent and candidate **on the same fresh 64-episode training stream**
   (L∈{1,2,3}). Fresh stream per comparison; seed `(run_seed·1000003 + c) mod 2³²`.
3. **Accept iff `score(candidate) ≥ score(parent)`** (ties accepted). Fixed now.

Why ties are accepted: with single-step mutations, `add` is always exactly
neutral (the new node is unread until a later `rewire`). Rejecting ties would
make it impossible to grow past 0 nodes. Consequence accepted in advance: with
noisy 64-episode scores the walk can drift on plateaus; the run's result is the
**final** structure, the best-by-training-score structure is reported as a
secondary diagnostic only.

Mutation RNG: `random.Random(run_seed)`, independent of stream seeds. Mutations
are never informed by `b`, `L`, or the world's hidden state.

## 5. Budget and seeds

| item | value |
|---|---|
| runs | 12 |
| run seeds | `20261203 + i`, i = 0..11 |
| candidates per run | 1000 |
| max nodes | 12 |
| training episodes per comparison | 64 (fresh each comparison) |
| test episodes | 2048 |
| test seed, main (L∈{1,2,3}) | 7001 |
| test seed, transfer (L∈{4,5,6}) | 7002 |
| trace seed | 9001 |

Training and test streams are independent. Test streams are never used for selection.

## 6. Measurements and pre-registered criteria

For the initial structure and for every run's final structure:

1. **Main test**: 2048 episodes, L∈{1,2,3}, frozen structure, state reset once. Also by L and by transition `b_prev→b` (first episode excluded from transitions).
2. **State-destroyed test**: same stream, all node values zeroed before **every** empty tick.
3. **Transfer test**: 2048 episodes, L∈{4,5,6}, no further adaptation.
4. **Restore test**: serialise → deserialise → fresh `System` → main test again (must reproduce bit-exactly).
5. For the best run: per-node causal interventions (node LUT → constant 0; node state zeroed every tick), and short traces.
6. Control: the initial structure on all tests (this is also the "no structural change" variant — with 0 nodes the only possible mutation is output s↔d, both 50 %).

Pre-registered **strong result**: main ≥ 0.95 in ≥1 run, initial ≈ 0.50,
state-destroyed within [0.45, 0.55]. Transfer: reported, no threshold fixed in
advance (per постановка). Report how many runs reach the strong result out of 12.

## 7. Feasibility facts known before the run (developer-side probe, `results/feasibility.json`)

These are properties of the substrate the developer chose, found by exhaustive
enumeration / random sampling **outside** the adaptation loop. Nothing found
here is inserted into any run.

- **Fact.** No structure with k ≤ 3 nodes is perfect on the main task (exhaustive: 144, 65 536, 64 000 000 structures).
- **Fact.** A structure perfect on the main task exists with k = 4 (hand-verified with the exact checker) and k = 5 (2 found in 2·10⁶ random samples). Its logic is `out(t) = d(t−1) ∨ (¬s(t−1) ∧ (d(t−2) ∨ d(t−3)))`: a **3-tick delay window with a 1-tick mask**, not a latch. It scores 100 % for L ≤ 3 and ≈50 % for L ≥ 4.
- **Fact.** No structure perfect for L ∈ {1..6} (a latch) for k ≤ 3 (exhaustive); none in 2·10⁶ random samples for k = 4, 5, 6.
- **Interpretation (not a fact).** A resettable latch `if s then d else self` needs a 3-input function; with 2-input LUTs and synchronous update the "hold", "set 0" and "set 1" cases collide on one wire. The substrate can express a *bounded* hold (window) but (probably) not an *unbounded* one at any k. The agent's first analysis also claimed the mask was impossible — that was wrong; the probe corrected it. Treat the latch claim as an open question, not a theorem.

## 8. Expectations recorded before the run

- Initial structure: main ≈ 0.50, state-destroyed ≈ 0.50, transfer ≈ 0.50.
- The search should readily find 1-tick delay structures (≈ 0.667: right only when L=1 or b=0) and 2-tick windows (≈ 0.833). A 3-tick window (≈ 0.972, leaks only at L=1 after L_prev=1) or the masked 3-tick window (1.000) may or may not be reached within 12 × 1000 single-step candidates — the mask requires a specific `¬s ∧ ·` node wired in a specific place.
- Every structure found is expected to transfer at ≈ 0.50 to L ∈ {4,5,6}, because no latch exists in this substrate to our knowledge. If a structure transfers ≫ 0.50, that would contradict the probe and is the most interesting possible outcome.
- State-destroyed ≈ 0.50 for all structures by construction (the output on an empty tick then depends only on `(0,0)`).
- Range of outcomes across 12 runs is itself a result; one lucky run is not reliability.

## 9. Developer contribution (explicit)

Substrate and its 2-input/synchronous limits; world and scoring; the 16 LUTs;
the five mutation operators and their uniform choice; tie-acceptance; seeds and
budget; the test design; the feasibility analysis in §7 (which revealed the
window+mask form — knowledge held by the developer, **not** by the system).

## 10. Deviations from the постановка

None in substrate, world or protocol. Clarifications: L uniform; fresh training
stream per comparison; "variant without structural changes" ≡ initial structure.
