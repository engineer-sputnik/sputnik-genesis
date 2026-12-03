"""G001 — feasibility probe (developer-side analysis, NOT part of the experiment).

Question: does ANY structure of k two-input LUT nodes in this substrate solve
the world perfectly (100 % on every L in {1,2,3}, from every reachable start
state)?  This is a property of the substrate given by the developer, so it is
checked before the run and reported separately.  Nothing found here is ever
inserted into the adaptation loop.

Method: exhaustive enumeration for small k (output fixed to the last node by
relabeling; outputs s or d are trivially 50 %), random sampling for larger k.
For each structure the exact check is a BFS over episode-boundary states:
from every reachable state r and every (b, L), the output on the last empty
tick must equal b; the end state joins the reachable set.
"""

import itertools
import json
import random
import sys
import time

INPUTS = ((0, 0), (1, 0), (1, 1))  # (s,d): empty, signal with b=0, signal with b=1
LENGTHS = (1, 2, 3)


def configs(k):
    nw = 2 + k
    return [(a, b, lut) for a in range(nw) for b in range(nw) for lut in range(16)]


def tables(cfgs, k):
    """For each cfg: t[si] = list over states of the node's output bit."""
    out = []
    nst = 1 << k
    for (a, b, lut) in cfgs:
        t = []
        for (s, d) in INPUTS:
            row = [0] * nst
            for st in range(nst):
                va = s if a == 0 else d if a == 1 else (st >> (a - 2)) & 1
                vb = s if b == 0 else d if b == 1 else (st >> (b - 2)) & 1
                row[st] = (lut >> (2 * va + vb)) & 1
            t.append(row)
        out.append(t)
    return out


def hold(t0, k, st):
    n = 0
    for i in range(k):
        n |= t0[i][st] << i
    return n


def perfect_fast(tabs, k):
    """Exact check for L in {1,2,3} via BFS over reachable episode-boundary states."""
    t0 = [tabs[i][0] for i in range(k)]
    t1 = [tabs[i][1] for i in range(k)]
    t2 = [tabs[i][2] for i in range(k)]
    o = t0[k - 1]
    seen = set()
    stack = [0]
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        for want, tt in ((0, t1), (1, t2)):
            st = 0
            for i in range(k):
                st |= tt[i][r] << i
            n1 = st                      # n(0): read by the output on tick 1
            if o[n1] != want:
                return False
            n2 = hold(t0, k, n1)         # n(1): read on tick 2
            if o[n2] != want:
                return False
            n3 = hold(t0, k, n2)         # n(2): read on tick 3
            if o[n3] != want:
                return False
            n4 = hold(t0, k, n3)         # n(3): end state for L=3
            for e in (n2, n3, n4):
                if e not in seen:
                    stack.append(e)
    return True


def perfect_general(tabs, k, lengths):
    """Exact check for arbitrary L set: output right on every tick 1..max(lengths),
    end states for every L in lengths join the reachable set."""
    t0 = [tabs[i][0] for i in range(k)]
    t1 = [tabs[i][1] for i in range(k)]
    t2 = [tabs[i][2] for i in range(k)]
    o = t0[k - 1]
    Lmax = max(lengths)
    seen = set()
    stack = [0]
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        for want, tt in ((0, t1), (1, t2)):
            st = 0
            for i in range(k):
                st |= tt[i][r] << i
            n = st
            ends = []
            for L in range(1, Lmax + 1):
                if o[n] != want:
                    return False
                n = hold(t0, k, n)
                if L in lengths:
                    ends.append(n)
            for e in ends:
                if e not in seen:
                    stack.append(e)
    return True


def exhaustive(k, time_limit_s=None, lengths=(1, 2, 3)):
    cfgs = configs(k)
    tabs = tables(cfgs, k)
    n = len(cfgs)
    found = []
    count = 0
    t_start = time.time()
    truncated = False
    check = (lambda t: perfect_fast(t, k)) if lengths == (1, 2, 3) else (lambda t: perfect_general(t, k, lengths))
    for io in range(n):          # output node = last node (relabeling)
        to = tabs[io]
        for rest in itertools.product(range(n), repeat=k - 1):
            count += 1
            if check([tabs[i] for i in rest] + [to]):
                found.append([cfgs[i] for i in rest] + [cfgs[io]])
            if time_limit_s and (count & 0xFFFF) == 0 and time.time() - t_start > time_limit_s:
                truncated = True
                return count, found, truncated, time.time() - t_start
    return count, found, truncated, time.time() - t_start


def sampled(k, n_samples, seed, lengths=(1, 2, 3)):
    rng = random.Random(seed)
    nw = 2 + k
    found = []
    t_start = time.time()
    for _ in range(n_samples):
        nodes = [(rng.randrange(nw), rng.randrange(nw), rng.randrange(16)) for _ in range(k)]
        tabs = tables(nodes, k)
        ok = perfect_fast(tabs, k) if lengths == (1, 2, 3) else perfect_general(tabs, k, lengths)
        if ok:
            found.append(nodes)
    return n_samples, found, False, time.time() - t_start


def main():
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2_000_000
    out = {"question_A": "does any k-node 2-LUT structure solve the MAIN task perfectly (L in {1,2,3})?",
           "question_B": "does any k-node 2-LUT structure HOLD the bit for L in {1..6} (a latch)?",
           "A_main_L1_3": [], "B_latch_L1_6": []}
    for tag, lengths, ks_exh, ks_smp in (("A_main_L1_3", (1, 2, 3), (1, 2, 3), (4, 5)),
                                         ("B_latch_L1_6", tuple(range(1, 7)), (1, 2, 3), (4, 5, 6))):
        for k in ks_exh:
            count, found, trunc, dt = exhaustive(k, time_limit_s=limit, lengths=lengths)
            out[tag].append(dict(k=k, mode="exhaustive" if not trunc else "exhaustive(truncated)", structures=count,
                                 perfect=len(found), truncated=trunc, seconds=round(dt, 2), examples=found[:5]))
            print("%s k=%d %s: %d structures, perfect=%d, %.1fs" % (tag, k, "exhaustive" if not trunc else "TRUNCATED", count, len(found), dt), flush=True)
        for k in ks_smp:
            n_sm, found, trunc, dt = sampled(k, n_samples, seed=1000 + k, lengths=lengths)
            out[tag].append(dict(k=k, mode="sampled", structures=n_sm, perfect=len(found), truncated=False,
                                 seconds=round(dt, 2), examples=found[:5]))
            print("%s k=%d sampled: %d structures, perfect=%d, %.1fs" % (tag, k, n_sm, len(found), dt), flush=True)
    with open("results/feasibility.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
