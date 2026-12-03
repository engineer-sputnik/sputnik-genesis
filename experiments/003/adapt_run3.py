"""G003 — adaptation loop.

Identical to G002's adapt_run.run_adaptation2 except that parent and candidate
are compared by the weighted integer numerator 4*C0 + C1 on the same fresh
64-episode stream (prereg §). Mutation operator, RNG seeding, training-stream
seeds, tie acceptance, MAX_NODES=16 and identity bookkeeping are G002's.
Nothing here knows q, b, the query tick, node identities or node origin.
"""

import random

import adapt  # G001
from adapt import mutate, train_seed
from substrate import Structure

adapt.MAX_NODES = 16  # as in G002

from world2 import episode_stream2  # noqa: E402
from score3 import evaluate3  # noqa: E402
from adapt_run import random_structure, training_stream2  # noqa: E402  (G002, identical rules)


def run_adaptation3(initial, ident0, run_seed, n_candidates, train_episodes):
    rng = random.Random(run_seed)
    current = initial.copy()
    ident = list(ident0)
    history = []
    best = current.copy()
    best_num = -1
    best_c = 0
    best_ident = list(ident)
    for c in range(1, n_candidates + 1):
        op, detail, cand = mutate(current, rng)
        stream = training_stream2(run_seed, c, train_episodes)
        ps = evaluate3(current, stream)
        cs = evaluate3(cand, stream)
        accepted = cs["num"] >= ps["num"]          # common denominator => equivalent to S_cand >= S_parent
        h = {"c": c, "op": op, "detail": detail,
             "parent_num": ps["num"], "cand_num": cs["num"], "den": ps["den"],
             "parent_score": round(ps["weighted"], 4), "cand_score": round(cs["weighted"], 4),
             "accepted": accepted}
        if accepted:
            current = cand
            if op == "add":
                ident = ident + ["N%d" % c]
            elif op == "remove":
                j = int(detail.split("n")[1])
                ident = ident[:j] + ident[j + 1:]
            h["structure"] = current.compact()
            h["ident"] = list(ident)
            if cs["num"] > best_num:
                best, best_num, best_c, best_ident = current.copy(), cs["num"], c, list(ident)
        history.append(h)
    return {"final": current, "final_ident": ident, "history": history,
            "best_by_train": best, "best_by_train_num": best_num, "best_by_train_c": best_c,
            "best_by_train_ident": best_ident}
