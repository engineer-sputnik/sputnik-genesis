"""G002 — world and external evaluator.

One episode (hidden regularity, never shown to the system):
    (1, b)                 signal tick, b ~ Bernoulli(1/2)
    (0, 0) x L             empty ticks, L ~ Uniform{1,2,3}
    (q, 0)                 QUERY tick, q ~ Bernoulli(1/2), independent of b;
                           the output on this tick is scored: correct = b XOR q
    (0, 0) x 4             separation before the next episode
The stream starts with 4 empty ticks so the first episode is not special.
It is continuous: no reset between episodes, reset once at stream start.
At q = 0 the query tick is indistinguishable from an empty tick.
Only the scalar accuracy over a stream is ever given to adaptation.

The separation interval is a deliberate simplification given by the developer;
it isolates the short trace of G001 and is NOT a claim about arbitrary streams.
"""

import random

LENGTHS = (1, 2, 3)
LEAD = 4
TAIL = 4


def episode_stream2(rng, n_episodes, lengths=LENGTHS, lead=LEAD, tail=TAIL):
    """Yield per tick: (s, d, is_query, b, q, L)."""
    for _ in range(lead):
        yield (0, 0, False, None, None, None)
    for _ in range(n_episodes):
        b = rng.getrandbits(1)
        q = rng.getrandbits(1)
        L = lengths[rng.randrange(len(lengths))]
        yield (1, b, False, b, q, L)
        for _ in range(L):
            yield (0, 0, False, b, q, L)
        yield (q, 0, True, b, q, L)
        for _ in range(tail):
            yield (0, 0, False, b, q, L)


def _tally(d, key, ok):
    e = d.setdefault(key, [0, 0])
    e[0] += ok
    e[1] += 1


def evaluate2(structure, stream):
    """Run a frozen structure; accuracy on query ticks only, with breakdowns."""
    from substrate import System
    sy = System(structure)
    sy.reset()
    n = correct = 0
    by_bq, by_L, by_bqL = {}, {}, {}
    outputs = []
    for (s, d, isq, b, q, L) in stream:
        out = sy.step(s, d)
        if isq:
            n += 1
            ok = int(out == (b ^ q))
            correct += ok
            outputs.append(out)
            _tally(by_bq, "%d,%d" % (b, q), ok)
            _tally(by_L, str(L), ok)
            _tally(by_bqL, "%d,%d,L%d" % (b, q, L), ok)
    return {
        "accuracy": correct / n if n else 0.0,
        "correct": correct, "n": n,
        "by_bq": {k: v for k, v in sorted(by_bq.items())},
        "by_L": {k: v for k, v in sorted(by_L.items())},
        "by_bqL": {k: v for k, v in sorted(by_bqL.items())},
        "outputs": outputs,
    }


def prequery_scan(structure, stream):
    """Per node: fraction of episodes where its value right BEFORE the query tick
    (i.e. what other nodes read on the query tick) equals b. Also the output on
    the tick before the query (the G001 ability in the new world)."""
    from substrate import System
    sy = System(structure)
    sy.reset()
    k = structure.n_nodes
    eq_b = [0] * k
    out_prev_ok = 0
    n = 0
    prev_out = None
    for (s, d, isq, b, q, L) in stream:
        if isq:
            n += 1
            for i in range(k):
                eq_b[i] += int(sy.state[i] == b)
            out_prev_ok += int(prev_out == b)
        prev_out = sy.step(s, d)
    return {"n": n, "node_eq_b_before_query": [round(x / n, 4) if n else None for x in eq_b],
            "output_before_query_eq_b": round(out_prev_ok / n, 4) if n else None}


def counterfactual(structure, stream, j):
    """Paired counterfactual on node j: at the query tick, with the state exactly as
    produced by the stream, compute the output (a) as is, (b) with node j forced to 0,
    (c) with node j forced to 1. Other states and the input q are unchanged.
    The stream then continues from the ORIGINAL post-tick state."""
    from substrate import System
    sy = System(structure)
    sy.reset()
    rows = []
    for (s, d, isq, b, q, L) in stream:
        if not isq:
            sy.step(s, d)
            continue
        snap = list(sy.state)
        out_orig = sy.step(s, d)
        after = list(sy.state)
        forced = {}
        for v in (0, 1):
            sy.state = list(snap)
            sy.state[j] = v
            forced[v] = sy.step(s, d)
        sy.state = after
        rows.append((b, q, L, snap[j], out_orig, forced[0], forced[1]))
    n = len(rows)

    def mean(xs):
        return round(sum(xs) / n, 4) if n else None
    return {
        "node": j, "n": n,
        "node_value_eq_b": mean([int(r[3] == r[0]) for r in rows]),
        "output_depends_on_node": mean([int(r[5] != r[6]) for r in rows]),
        "acc_original": mean([int(r[4] == (r[0] ^ r[1])) for r in rows]),
        "acc_forced_0": mean([int(r[5] == (r[0] ^ r[1])) for r in rows]),
        "acc_forced_1": mean([int(r[6] == (r[0] ^ r[1])) for r in rows]),
        "acc_forced_to_b": mean([int((r[5] if r[0] == 0 else r[6]) == (r[0] ^ r[1])) for r in rows]),
        "acc_forced_to_not_b": mean([int((r[6] if r[0] == 0 else r[5]) == (r[0] ^ r[1])) for r in rows]),
    }


def trace2(structure, rng, n_episodes):
    """Per-tick diagnostic trace (inputs, all node values, output, flags)."""
    from substrate import System
    sy = System(structure)
    sy.reset()
    ticks = []
    ep = 0
    for (s, d, isq, b, q, L) in episode_stream2(rng, n_episodes):
        out = sy.step(s, d)
        ticks.append({"ep": ep, "s": s, "d": d, "nodes": list(sy.state), "out": out,
                      "query": isq, "b": b, "q": q, "L": L, "target": (b ^ q) if isq else None})
        if isq:
            ep += 1
    return ticks
