"""G001 — adaptation mechanism (developer-provided).

(1+1) random structural hill-climb. Per candidate: propose ONE small random
structural change, evaluate parent and candidate on the SAME fresh training
stream, accept iff candidate score >= parent score (ties accepted; fixed in
prereg.md §4).

This module sees only scalar accuracies. It never sees b, L, the per-tick
correctness, or any test stream. It has no operation named "memory", no latch
templates, and no access to the world's hidden state.
"""

import random

from substrate import Structure, S, D, lut_str
from world import evaluate, episode_stream, MAIN_LENGTHS

MAX_NODES = 12


def train_seed(run_seed, c):
    return (run_seed * 1_000_003 + c) & 0xFFFFFFFF


def training_stream(run_seed, c, n_episodes):
    return list(episode_stream(random.Random(train_seed(run_seed, c)), n_episodes, MAIN_LENGTHS))


def _rand_wire(rng, n_nodes):
    return rng.randrange(2 + n_nodes)


def mutate(st, rng):
    """Return (op, detail, child)."""
    k = st.n_nodes
    ops = ["rewire_out"]
    if k < MAX_NODES:
        ops.append("add")
    if k > 0:
        ops += ["remove", "rewire_in", "change_fn"]
    op = ops[rng.randrange(len(ops))]
    child = st.copy()
    if op == "add":
        a, b = _rand_wire(rng, k + 1), _rand_wire(rng, k + 1)
        lut = rng.randrange(16)
        child.nodes.append((a, b, lut))
        detail = "add n%d=(%s,%s,%s)" % (k, child.wire_name(a), child.wire_name(b), lut_str(lut))
    elif op == "remove":
        j = rng.randrange(k)
        wj = 2 + j
        detail = "remove n%d" % j
        del child.nodes[j]
        nw = 2 + len(child.nodes)

        def rew(x):
            if x == wj:
                return rng.randrange(nw)
            return x - 1 if x > wj else x

        child.nodes = [(rew(a), rew(b), lut) for (a, b, lut) in child.nodes]
        child.output = rew(child.output)
        if child.output == wj and nw > wj:  # cannot happen: rew(wj) never returns wj
            child.output = rng.randrange(nw)
    elif op == "rewire_in":
        j = rng.randrange(k)
        a, b, lut = child.nodes[j]
        slot = rng.randrange(2)
        new = _rand_wire(rng, k)
        old = (a, b)[slot]
        detail = "rewire n%d.in%d %s->%s" % (j, slot, st.wire_name(old), st.wire_name(new))
        child.nodes[j] = (new, b, lut) if slot == 0 else (a, new, lut)
    elif op == "rewire_out":
        new = _rand_wire(rng, k)
        detail = "out %s->%s" % (st.wire_name(st.output), st.wire_name(new))
        child.output = new
    elif op == "change_fn":
        j = rng.randrange(k)
        a, b, lut = child.nodes[j]
        new = rng.randrange(16)
        detail = "n%d.lut %s->%s" % (j, lut_str(lut), lut_str(new))
        child.nodes[j] = (a, b, new)
    child.validate()
    return op, detail, child


def run_adaptation(initial, run_seed, n_candidates, train_episodes):
    rng = random.Random(run_seed)
    current = initial.copy()
    history = []
    best = current.copy()
    best_score = -1.0
    best_c = 0
    for c in range(1, n_candidates + 1):
        op, detail, cand = mutate(current, rng)
        stream = training_stream(run_seed, c, train_episodes)
        ps = evaluate(current, stream)["accuracy"]
        cs = evaluate(cand, stream)["accuracy"]
        accepted = cs >= ps
        h = {"c": c, "op": op, "detail": detail, "parent_score": ps, "cand_score": cs,
             "accepted": accepted}
        if accepted:
            current = cand
            h["structure"] = current.compact()
            if cs > best_score:
                best, best_score, best_c = current.copy(), cs, c
        history.append(h)
    return {"final": current, "history": history,
            "best_by_train": best, "best_by_train_score": best_score, "best_by_train_c": best_c}
