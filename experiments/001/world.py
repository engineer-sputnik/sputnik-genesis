"""G001 — the world and the external evaluator.

Hidden regularity of the world (never shown to the system):
  an independent equiprobable bit b is presented ONCE as the tick (s=1, d=b);
  it is followed by L identical empty ticks (s=0, d=0), L drawn uniformly from
  a given set (main task: {1,2,3}); after the last empty tick the world reveals
  b to the evaluator only. The reveal is not an input tick.

The stream is continuous: the next episode's signal tick follows immediately.
The system is never reset between episodes, never sees L, b, the tick number,
or any per-tick correctness signal.

The evaluator scores the system's output bit on the LAST empty tick of each
episode against b. Adaptation receives only the scalar accuracy over a stream.
"""

import random

MAIN_LENGTHS = (1, 2, 3)
TRANSFER_LENGTHS = (4, 5, 6)


def episode_stream(rng, n_episodes, lengths):
    """Yield one tuple per tick: (s, d, is_last_empty, b, b_prev, L)."""
    b_prev = None
    for _ in range(n_episodes):
        b = rng.getrandbits(1)
        L = lengths[rng.randrange(len(lengths))]
        yield (1, b, False, b, b_prev, L)
        for t in range(1, L + 1):
            yield (0, 0, t == L, b, b_prev, L)
        b_prev = b


def evaluate(structure, stream, destroy_state_before_empty=False):
    """Run a frozen structure over a stream. Returns accuracy and breakdowns.

    destroy_state_before_empty: zero all node values before EVERY empty tick.
    This keeps topology and functions but removes access to the past.
    """
    from substrate import System
    sys = System(structure)
    sys.reset()
    n = 0
    correct = 0
    by_L = {}
    by_tr = {}
    outputs = []
    for (s, d, last, b, b_prev, L) in stream:
        if destroy_state_before_empty and s == 0:
            sys.zero_state()
        out = sys.step(s, d)
        if last:
            n += 1
            ok = int(out == b)
            correct += ok
            e = by_L.setdefault(L, [0, 0])
            e[0] += ok
            e[1] += 1
            if b_prev is not None:
                e = by_tr.setdefault("%d->%d" % (b_prev, b), [0, 0])
                e[0] += ok
                e[1] += 1
            outputs.append(out)
    return {
        "accuracy": correct / n if n else 0.0,
        "correct": correct,
        "n": n,
        "by_L": {str(k): v for k, v in sorted(by_L.items())},
        "by_transition": {k: v for k, v in sorted(by_tr.items())},
        "outputs": outputs,
    }


def trace(structure, rng, n_episodes, lengths):
    """Per-tick diagnostic trace of one stream (inputs, all node values, output)."""
    from substrate import System
    sys = System(structure)
    sys.reset()
    ticks = []
    ep = 0
    for (s, d, last, b, b_prev, L) in episode_stream(rng, n_episodes, lengths):
        out = sys.step(s, d)
        ticks.append({"ep": ep, "s": s, "d": d, "nodes": list(sys.state), "out": out,
                      "last": last, "b": b, "L": L})
        if last:
            ep += 1
    return ticks
