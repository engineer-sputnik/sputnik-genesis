"""G002 — adaptation loop.

The mutation operator and the acceptance rule are G001's, imported unchanged from
experiments/001/adapt.py (`mutate`, `train_seed`). The single deliberate change of
search limits, fixed by the постановка, is MAX_NODES = 16 (same for A, B, C).

`run_adaptation2` is a line-for-line copy of G001's `run_adaptation` with exactly
three differences: (1) the training stream and the evaluator come from world2
(the new world), (2) an external identity list is maintained for accepted
changes so inherited nodes can be followed through `remove`'s renumbering — it
reads `op`/`detail` after the mutation and never touches the RNG or the child;
(3) the identity list is stored with each accepted structure. Nothing here knows
about b, q, the query tick, or the origin of any node.
"""

import random

import adapt  # G001
from adapt import mutate, train_seed
from substrate import Structure

adapt.MAX_NODES = 16  # the only deliberate change to the search limits (постановка G002)

from world2 import evaluate2, episode_stream2  # noqa: E402


def training_stream2(run_seed, c, n_episodes):
    return list(episode_stream2(random.Random(train_seed(run_seed, c)), n_episodes))


def random_structure(seed, k=12):
    """Condition B: k nodes, both inputs uniform over all wires, LUT uniform over 16,
    output uniform over all wires. Fixed rule; no selection on the new task."""
    rng = random.Random(seed)
    nw = 2 + k
    nodes = [(rng.randrange(nw), rng.randrange(nw), rng.randrange(16)) for _ in range(k)]
    return Structure(nodes, rng.randrange(nw)).validate()


def run_adaptation2(initial, ident0, run_seed, n_candidates, train_episodes):
    rng = random.Random(run_seed)
    current = initial.copy()
    ident = list(ident0)
    history = []
    best = current.copy()
    best_score = -1.0
    best_c = 0
    best_ident = list(ident)
    for c in range(1, n_candidates + 1):
        op, detail, cand = mutate(current, rng)
        stream = training_stream2(run_seed, c, train_episodes)
        ps = evaluate2(current, stream)["accuracy"]
        cs = evaluate2(cand, stream)["accuracy"]
        accepted = cs >= ps
        h = {"c": c, "op": op, "detail": detail, "parent_score": ps, "cand_score": cs, "accepted": accepted}
        if accepted:
            current = cand
            # external identity bookkeeping (does not affect mutations or RNG)
            if op == "add":
                ident = ident + ["N%d" % c]
            elif op == "remove":
                j = int(detail.split("n")[1])
                ident = ident[:j] + ident[j + 1:]
            h["structure"] = current.compact()
            h["ident"] = list(ident)
            if cs > best_score:
                best, best_score, best_c, best_ident = current.copy(), cs, c, list(ident)
        history.append(h)
    return {"final": current, "final_ident": ident, "history": history,
            "best_by_train": best, "best_by_train_score": best_score, "best_by_train_c": best_c,
            "best_by_train_ident": best_ident}
