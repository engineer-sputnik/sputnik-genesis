# G002 — pre-registration

Written 2026-12-03 **before the adaptation runs**, after the world, evaluator and
adaptation loop were implemented and after the pre-run checks (`precheck.py`,
§8). Nothing below changes after the runs; any later change is recorded as a
deviation in `002-result.md`. Постановка: [002-inherited-ability.md](../002-inherited-ability.md), commit `f01cfad`.

## 1. Question

Can an acquired computational organisation (r6 from G001: a 3-tick delay
window) become *material* for acquiring a qualitatively different ability —
combining a held past bit with the current input — through the same
undirected mutation mechanism, without manual assembly? Three distinct results
are distinguished in advance (§7): (a) new ability acquired at all, (b)
functional reuse of the inherited organisation in ≥ 1 run, (c) advantage of
inheritance over a random start of the same size and over an empty start.

## 2. World (hidden from the system) — fixed

Episode: `(1,b)`, `b~Bern(½)` → `L` empty ticks `(0,0)`, `L~U{1,2,3}` → query tick
`(q,0)`, `q~Bern(½)` independent of `b`; output on the query tick is scored,
correct = `b XOR q` → 4 empty ticks. **The stream starts with 4 empty ticks**
(fixed here; so the first episode is not special and r6 starts from its quiet
state). Continuous stream, reset once at start. Draw order per episode: b, q, L.
Only query ticks are scored; only the scalar accuracy reaches adaptation. The
4-tick separation is a developer-given simplification that isolates r6's trace;
no claim about arbitrary streams.

## 3. Substrate — unchanged

`experiments/001/substrate.py` imported as is (2-input LUT nodes, synchronous
update, output = current input or updated node).

## 4. Three starting organisations — fixed

- **A**: r6 from `experiments/001/results/best-structure.json`, all 12 nodes (4 live, 8 dead), output n1. Identities `A0..A11`.
- **B**: 12 nodes, each input uniform over all 14 wires, LUT uniform over 16, output uniform over 14 wires; `random.Random(3200 + run)`; no selection on the task. Identities `B0..B11`.
- **C**: G001's initial structure: 0 nodes, `out=d`. No identities.

Each run's starting structure is saved in `results/runs2.json`.

## 5. Adaptation — G001's, unchanged in meaning

`mutate` and `train_seed` imported from `experiments/001/adapt.py` without
change. Acceptance: `candidate ≥ parent` on the same fresh 64-episode training
stream (ties accepted). **Single deliberate change: `MAX_NODES = 16`** (same for
A, B, C), set by overriding the module constant. `run_adaptation2` is a
line-for-line copy of G001's loop; differences: (1) stream/evaluator from
`world2`, (2) an external identity list is updated from the accepted mutation's
`op`/`detail` (add → append `N<c>`; remove n j → delete index j) — it reads the
result and never touches the RNG or the child, (3) identities are stored with
each accepted structure. Mutation RNG `random.Random(run_seed)`, independent of
stream seeds. Nothing in the loop knows b, q, the query tick, or node origin.

## 6. Seeds and budget — fixed

| item | value |
|---|---|
| runs | 12 per condition, 36 total; **paired**: run i of A, B, C shares `run_seed` |
| run seeds | `20261220 + i`, i = 0..11 |
| B structure seed | `3200 + i` |
| candidates per run | 1000 |
| max nodes | 16 |
| training episodes per comparison | 64, fresh per candidate, seed `(run_seed·1000003 + c) mod 2³²` (G001 rule) |
| test stream | 2048 episodes, seed **8001** (never used for selection) |
| analysis stream (post-hoc trajectories) | 1024 episodes, seed **8003** |
| G001-world re-check | G001's own test seed 7001, 2048 episodes |
| trace seed | 9001 |

## 7. Measurements and pre-registered criteria

1. **Main test**: 2048 episodes, frozen structure, reset once. **Strong result: accuracy ≥ 0.95.** Report accuracy for all four (b,q) and each L (shortcut check).
2. **Trajectories** (post hoc, seed 8003): first accepted candidate with true accuracy ≥ 0.95; fraction of later accepted structures ≥ 0.95; whether the final is ≥ 0.95.
3. **Three results**: (a) ≥ 1 run anywhere with final ≥ 0.95; (b) ≥ 1 successful heir in A classified *reused* by §7.5; (c) descriptive comparison of success counts and accuracy distributions A/B/C — **no statistical claim** with 12 runs.
4. **Restore**: serialise → deserialise → fresh `System` → bit-exact outputs on the main test.
5. **Fate of the inherited mechanism** for every successful heir (A primarily; B/C described as needed), by node identity + function + intervention:
   - *A1 alive* = identity `A1` (r6's output node) present in the final structure.
   - *carries b* = A1's value right before the query equals b on ≥ 99 % of episodes.
   - *causally used* = paired counterfactual forcing A1 ∈ {0,1} at the query tick (all else unchanged) changes the output on ≥ 95 % of episodes, **and** output is correct when forced to b and wrong when forced to ¬b on ≥ 95 %.
   - **Preserved & reused**: A1 alive, carries b, causally used, final ≥ 0.95.
   - **Modified & reused**: A1 not alive or not carrying b, but some node X carries b (≥ 99 %) before the query, X is causally used by the same test, and X's computation still reads ≥ 1 inherited live node (A0/A2/A3) — checked by ablation (A0/A2/A3 → LUT 0 drops X's b-carrying).
   - **Preserved, not reused**: A1 alive and carries b, but not causally used.
   - **Destroyed / replaced**: no node satisfying the above; or A1 gone and the b-carrier does not depend on inherited nodes.
   - **Undetermined**: anything else (e.g. mechanism transformed, causal link not established).
   - Supporting: heir's accuracy in the **G001 world** (does the old ability still work?); ablations of inherited live core and of the output node.
   Node preservation alone is never counted as reuse.

## 8. Pre-run facts (`results/precheck.json`)

- r6 restores from JSON and reproduces G001 (0.9727 on G001's stream).
- In the new world r6's output **on the tick before the query equals b on 100 %** of episodes — the G001 ability is intact.
- r6 on XOR: **0.5093**; by (b,q): (0,0) 1.00, (0,1) 0.00, (1,0) 0.67, (1,1) 0.34 — exactly "outputs b for L ≤ 2 and 0 for L = 3, ignores q". r6's live core reads no `s`.
- B initials: 0.482–0.518; no node carries b before the query (max 0.51; one structure 0.67).
- C: 0.518 (`out=d=0`, correct iff b = q).
- Evaluator sanity: r6 + one XOR node on `(s, n1)` with the output on it scores **1.000**. A one-node composition exists. This is developer knowledge; it is not given to the search.

## 9. Expectations recorded before the run

- Initial accuracies as in §8 (~0.50 everywhere).
- **A**: the required step is a combiner reading `(s, n1)` with XOR and the output on it — one `add` or a repurposed dead node plus `rewire_out`. Intermediate plateaus exist (combiner on `(s, n3)` → 0.67, on `(s, n2)` → 0.83). Dead-node edits are neutral and therefore always accepted, but a dead node is also removed/re-edited with comparable rate, so the step is a race. Expect several but not all A runs ≥ 0.95 (guess 3–8 of 12), with the typical successful heir = r6 intact + a new or repurposed node `XOR(s, n1)`; classification mostly *preserved & reused*. Some heirs may instead rewire n1 itself and lose/alter the window.
- **C**: must build window and combiner within 1000 single-step candidates; expect 0–2 of 12.
- **B**: random raw material, no b-carrier; expect ≈ C, perhaps slightly different spread; 0–2 of 12.
- Successful heirs should show 1.00 in all four (b,q) cells and all L; any (b,q)-asymmetry would indicate a shortcut and is to be reported, not explained away.

## 10. Developer contribution (explicit)

Substrate and its limits; the new world, including its **artificial compatibility
with r6's trace** (L ≤ 3, 4-tick separation, XOR of the held bit with the
current `s`, query always after ≥ 1 empty tick so r6's output on the previous
tick is b); the choice of r6 as the inherited organisation; the random-B rule;
the mutation operator and tie-acceptance (inherited from G001, not improved);
the 16-node limit; seeds and budget; the knowledge that a one-node composition
exists (§8) — held by the developer, **not** by the system. Inheritance itself
is organised by the experimenter; nothing here is a self-developed inheritance
mechanism.

## 11. Deviations from the постановка

None. Clarifications: stream starts with 4 empty ticks (§2); G002 uses its own
master seed (20261220) independent of G001's; the adaptation loop is a copy of
G001's with identity bookkeeping added (§5); G001 code is not modified.
