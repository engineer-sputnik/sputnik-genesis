# G003 — pre-registration

Written 2026-12-03 **before the adaptation runs**, after the evaluator, loop and
analysis code were implemented and after the comparability checks
(`precheck3.py`, §5). Nothing below changes after the runs. Постановка: [003-value-of-the-past.md](../003-value-of-the-past.md), commit `464efc1`. Paired control: G002 (`080daeb`), its saved results used unchanged.

## 1. Question

Does partial *current* usefulness of a previously acquired mechanism in the new
task prolong its functional existence and raise the probability that it is
included in the new mechanism — without any protection, archive, or composition
operator? Controlled continuation of G002: **the only change is the weighting of
the training scalar.**

## 2. The single change

Training score on a stream: `S = (4·C0 + C1) / (4·N0 + N1)` — a correct answer on
a query with `q=0` weighs 4, with `q=1` weighs 1. Applied only by the external
evaluator; adaptation gets one number. On a shared stream the denominator is
common, so the loop compares the integer numerator `4·C0 + C1` (equivalent to
`>=` on S). Ties accepted as in G001/G002.

Analytical landmarks (balanced stream): r6 ignores q → correct at q=0 with 5/6,
at q=1 with 1/6 → **S = 0.7**, unweighted 0.5. Constant → 0.5. "b without q" →
**0.8**, unweighted 0.5. Correct XOR → 1.0. **0.8 weighted is not a success of
the new ability**; the main test stays unweighted.

## 3. Everything else — literally G002

World (`world2.episode_stream2`: `(1,b)`, L empties, query `(q,0)`, 4 empties, 4
leading empties, draw order b,q,L), run seeds `20261220+i`, training-stream
seeds `(run_seed·1000003 + c) mod 2³²`, B rule `random.Random(3200+i)`, starting
structures (A = r6 all 12 nodes; B = 12 random; C = empty), `mutate` from G001,
`MAX_NODES = 16`, 1000 candidates, 64 episodes per comparison, 12 runs per group
(36 new), test stream 8001 (2048 ep), analysis stream 8003 (1024 ep), G001
re-check stream 7001, trace seed 9001. G002 on the same seeds is the paired
unweighted control; its saved histories are analysed with the same code.

## 4. Code

`score3.py` (weighted + unweighted evaluator), `adapt_run3.py` (G002's loop with
numerator comparison; identical RNG use and identity bookkeeping), `fate3.py`
(carrier with polarity, core dependence by ablation, polarity-aware causal test,
checkpoints), `precheck3.py`, `run3.py`. G001/G002 files untouched.

## 5. Comparability checks — facts before the run (`results/precheck.json`)

- Starting structures identical to G002's saved initials: A ✓, B ✓ (12/12), C ✓.
- For all 36 (group, run): the first candidate's parent **unweighted** score on
  the training stream reproduces G002's recorded value; the first **mutation**
  (op + detail) is identical. Mutation sequences diverge afterwards only because
  structures diverge.
- Test stream 8001: P(b=1)=0.513, P(q=1)=0.4995, L≈uniform (0.325/0.338/0.336).
- Expected initials on 8001 (unweighted | weighted): **A r6 0.5093 | 0.7066**
  (q=0: 859/1025 = 0.838; q=1: 184/1023 = 0.180); B 0.482–0.518 | 0.486–0.510;
  C 0.5176 | 0.5097. Landmarks: XOR-composition 1.000 | 1.000; "b without q"
  0.5005 | **0.8003**. Developer sanity only; never fed to the search.

## 6. Measurements and criteria — fixed

1. **Main test (new ability): unweighted accuracy on 8001**, threshold **≥ 0.95**;
   four (b,q) cells, all L, and the 12-cell (b,q,L) breakdown. Weighted S on the
   same stream reported separately. Restore bit-exact. Trajectories on 8003
   (unweighted and weighted per accepted structure): first c with unweighted
   ≥ 0.95, first c with weighted ≥ 0.80, maxima, final.
2. **Heritage (A, G003 and G002 paired, same code)**: for c ∈ {0, 25, 50, 100,
   250, 500, 1000}: A1 present, all four former live nodes (A0–A3) present; if A1
   present, its value before the query on 8003: p = frac(== b), polarity (b if
   p ≥ 0.5 else ¬b, uniform per evaluation), strength max(p, 1−p); **carrier ⇔
   strength ≥ 0.99** (a constant node cannot reach it on a balanced stream);
   dependence of a carrier on the former core: LUT→0 of each present A0/A2/A3,
   strength after; **depends ⇔ any drops below 0.99**. A1 removal candidate
   (right-censored at 1000). Old **external** ability: G001 accuracy on 7001
   (may drop after the output moves to a combiner — reported, not equated with
   loss of the internal mechanism).
3. **Causal test for successful A (unweighted ≥ 0.95)**, polarity-aware, on
   8001: target = A1 if it is a carrier, else the first carrier. Criteria:
   carrier ≥ 0.99; forcing ∈ {0,1} changes the output on ≥ 0.95 of episodes;
   forcing the carrier's natural encoding of b → correct ≥ 0.95; forcing the
   opposite → incorrect ≥ 0.95. Then: **preserved & reused** = target is A1 and
   depends on ≥ 1 of A0/A2/A3; **transformed, link proven** = target ≠ A1 (or A1
   without core dependence) but depends on A0/A2/A3; **replaced** = used carrier
   with no dependence on A0/A2/A3 (dependence only on formerly dead A4–A11 =
   material); **undetermined** = otherwise. The same test is applied to G002's
   saved A r0 heir as a symmetric diagnostic only; G002's classification is not
   changed.
4. **Stuck-on-b diagnostic**: cells (0,0) and (1,0) ≥ 0.95 while (0,1) and (1,1)
   ≤ 0.05 on the main test — reports "b without q", never credited as XOR.
5. Paired A report (G002 vs G003): A1 removal times, A1 and core presence and
   carrier status at checkpoints, number of causally confirmed compositions,
   final unweighted/weighted, time to threshold. B and C: success counts and
   distributions — do they change at all. **No statistical law with 12 runs.**

## 7. Outcomes distinguished in advance (постановка)

mechanism survives longer but no composition → utility helps preservation, accumulation not proven ·
mechanism survives and is causally used → observed composition in an altered incentive system, not an autonomous preservation mechanism ·
mechanism destroyed but task solved → new ability instead of inheritance ·
all groups stuck on a partial solution (ignore q) → utility hindered ·
no change → one partial utility insufficient; other causes of G002 remain open.

## 8. Expectations recorded before the run

- **A1 survival.** In G002 all 12 A lost A1 by candidate 213 (median 23.5). In
  G003 removing A1 or moving the output off it drops S from ~0.7 to ~0.5
  (≈ 3.5 SD on 64 episodes) → expect almost all rejected; A1 censored at 1000
  in most or all A runs, core A0–A3 intact, A1 a carrier (polarity b) at every
  checkpoint in most runs. Slippage through noise ≈ 1 % per destructive attempt.
- **A outcomes.** Three attractors are visible to the weighted score: stay on
  A1 (0.7 / 0.5), "b without q" via a passthrough node on A1 (0.8 / 0.5), XOR
  composition (1.0 / 1.0). Expect a mix; compositions in a few runs (guess 2–6 of
  12), the "b without q" plateau in some, pure retention in others. Successful
  heirs classified mostly *preserved & reused* (A1 carrier + XOR/XNOR node
  reading `s` and A1).
- **B and C.** Start ≈ 0.5 weighted. The weighting rewards "b without q" over a
  constant, but they must first build a window (G002: 0/12 reached ≥ 0.95; max
  0.659 B, 0.518 C). Expect 0–2 of 12 each; possibly more time on the 0.8
  plateau than in G002.
- **Risk acknowledged:** partial utility may retain the old mechanism *and*
  block further change. If many A runs end with weighted ≥ 0.75 and unweighted
  ≈ 0.5, that is the outcome, not a failure to be fixed.

## 9. Developer contribution (explicit)

The weights 4/1 — an experimenter's intervention on the incentive system, not an
acquired ability and not a proof of the causes of G002; everything listed in
G002's prereg §10 (artificial compatibility of the world with r6's trace,
inheritance organised by the experimenter, mutation operator and tie acceptance
inherited unchanged); seeds, budget, criteria, and the landmark knowledge in §5
held by the developer, not the system.

## 10. Deviations from the постановка

None. Clarification: the loop compares integer numerators (mathematically the
prescribed `>=`); B's random rule is imported from G002's code to guarantee
identity; fate3's carrier criterion uses max(p, 1−p) so that ¬b-encoding carriers
are counted as the постановка requires.
