"""G003 — evaluator. The ONLY change relative to G002 is the weighting of the
training scalar: a correct answer on a query with q=0 counts 4, with q=1 counts 1.

    S = (4*C0 + C1) / (4*N0 + N1)

Adaptation receives one number. On a shared stream the denominator is common, so
the loop compares the integer numerator 4*C0 + C1 (equivalent to >= on S).
The main test of the new ability stays UNWEIGHTED (G002 semantics) and is
reported side by side with the weighted score. World, streams, seeds, input
order: literally G002 (world2.episode_stream2).
"""

from world2 import episode_stream2  # noqa: F401  (re-export: identical stream generator)


def _tally(d, key, ok):
    e = d.setdefault(key, [0, 0])
    e[0] += ok
    e[1] += 1


def evaluate3(structure, stream):
    """Run a frozen structure. Returns unweighted accuracy (G002 main test),
    weighted S, integer numerator, and breakdowns by (b,q), L, (b,q,L)."""
    from substrate import System
    sy = System(structure)
    sy.reset()
    C = {0: 0, 1: 0}
    N = {0: 0, 1: 0}
    by_bq, by_L, by_bqL = {}, {}, {}
    outputs = []
    for (s, d, isq, b, q, L) in stream:
        out = sy.step(s, d)
        if isq:
            ok = int(out == (b ^ q))
            N[q] += 1
            C[q] += ok
            outputs.append(out)
            _tally(by_bq, "%d,%d" % (b, q), ok)
            _tally(by_L, str(L), ok)
            _tally(by_bqL, "%d,%d,L%d" % (b, q, L), ok)
    n = N[0] + N[1]
    num = 4 * C[0] + C[1]
    den = 4 * N[0] + N[1]
    return {
        "accuracy": (C[0] + C[1]) / n if n else 0.0,   # unweighted (main test, G002 semantics)
        "weighted": num / den if den else 0.0,          # training scalar S
        "num": num, "den": den,                         # integer comparison, common denominator
        "C0": C[0], "N0": N[0], "C1": C[1], "N1": N[1], "n": n,
        "by_bq": {k: v for k, v in sorted(by_bq.items())},
        "by_L": {k: v for k, v in sorted(by_L.items())},
        "by_bqL": {k: v for k, v in sorted(by_bqL.items())},
        "outputs": outputs,
    }


def strip(r):
    r = dict(r)
    r.pop("outputs", None)
    return r


def frac(e):
    return round(e[0] / e[1], 3) if e[1] else None


def cells(t):
    m = t["main"]
    return {k: frac(v) for k, v in m["by_bq"].items()}, {k: frac(v) for k, v in m["by_L"].items()}, \
        {k: frac(v) for k, v in m["by_bqL"].items()}
