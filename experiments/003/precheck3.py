"""G003 — pre-run checks (постановка: проверить тождество потоков, стартовых структур, мутаций и
правила невзвешенной оценки относительно G002; зафиксировать ожидаемые начальные взвешенные и
невзвешенные оценки). Writes results/precheck.json. Nothing here is fed to the search.
"""

import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "001"))
sys.path.insert(0, os.path.join(HERE, "..", "002"))
sys.path.insert(0, HERE)

from substrate import Structure, S, D  # noqa: E402
from world2 import episode_stream2  # noqa: E402
from adapt import mutate  # noqa: E402
from adapt_run import random_structure, training_stream2  # noqa: E402  (G002)
from score3 import evaluate3, strip  # noqa: E402

N_RUNS = 12
MASTER_SEED = 20261220
RUN_SEEDS = [MASTER_SEED + i for i in range(N_RUNS)]
B_SEED0 = 3200
TEST_SEED_MAIN = 8001
TEST_EPISODES = 2048


def h(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main():
    os.chdir(HERE)
    G2 = json.load(open(os.path.join(HERE, "..", "002", "results", "runs2.json")))
    r6 = Structure.from_json(json.load(open(os.path.join(HERE, "..", "001", "results", "best-structure.json")))["structure"])
    out = {"note": "identity checks against G002 (runs2.json) and expected initial scores"}

    # 1. starting structures
    out["A_initial_identical_to_G002"] = r6.to_json() == G2["initials"]["A"]["structure"]
    out["B_initials_identical_to_G002"] = [random_structure(B_SEED0 + i).to_json() == G2["initials"]["B"][i]["structure"] for i in range(N_RUNS)]
    out["C_initial_identical_to_G002"] = Structure([], D).to_json() == G2["initials"]["C"]["structure"]

    # 2. input streams: same generator & seeds; G002's first-candidate parent score (unweighted) must reproduce
    rep = []
    for g in ("A", "B", "C"):
        for i, rs in enumerate(RUN_SEEDS):
            g2run = next(r for r in G2["runs"] if r["group"] == g and r["run"] == i)
            init = Structure.from_json(g2run["initial_structure"])
            h0 = g2run["history"][0]
            st1 = training_stream2(rs, 1, 64)
            acc = evaluate3(init, st1)["accuracy"]
            op, detail, child = mutate(init, random.Random(rs))
            rep.append({"group": g, "run": i,
                        "parent_unweighted_reproduced": round(acc, 4) == round(h0["parent_score"], 4),
                        "first_mutation_identical": (op == h0["op"] and detail == h0["detail"]),
                        "stream_c1_hash": h(list(st1))})
    out["per_run_identity"] = rep
    out["all_parent_scores_reproduced"] = all(x["parent_unweighted_reproduced"] for x in rep)
    out["all_first_mutations_identical"] = all(x["first_mutation_identical"] for x in rep)
    ms = list(episode_stream2(random.Random(TEST_SEED_MAIN), TEST_EPISODES))
    out["test_stream_8001_hash"] = h(list(ms))
    qs = [q for (_, _, isq, _, q, _) in ms if isq]
    bs = [b for (_, _, isq, b, _, _) in ms if isq]
    Ls = [L for (_, _, isq, _, _, L) in ms if isq]
    out["test_stream_base_rates"] = {"P_b1": round(sum(bs) / len(bs), 4), "P_q1": round(sum(qs) / len(qs), 4),
                                     "P_L": {str(L): round(Ls.count(L) / len(Ls), 4) for L in (1, 2, 3)}}

    # 3. expected initial scores on the main test stream (unweighted | weighted)
    exp = {}
    r = evaluate3(r6, ms)
    exp["A_r6"] = {"unweighted": r["accuracy"], "weighted": r["weighted"], "C0/N0": [r["C0"], r["N0"]], "C1/N1": [r["C1"], r["N1"]],
                   "by_bq": {k: [round(v[0] / v[1], 4), v[1]] for k, v in r["by_bq"].items()}}
    exp["B"] = [{"run": i, "unweighted": evaluate3(random_structure(B_SEED0 + i), ms)["accuracy"],
                 "weighted": evaluate3(random_structure(B_SEED0 + i), ms)["weighted"]} for i in range(N_RUNS)]
    c0 = evaluate3(Structure([], D), ms)
    exp["C"] = {"unweighted": c0["accuracy"], "weighted": c0["weighted"]}
    # landmarks (developer sanity, not fed to search)
    n1 = 3
    xor = Structure(r6.nodes + [(S, n1, 0b0110)], 14)                 # correct XOR -> 1.0 / 1.0
    bonly = Structure(r6.nodes + [(n1, n1, 0b1100)], 14)              # output = A1(t-1) = b, ignores q -> 0.5 / 0.8
    exp["landmark_xor_s_n1"] = {k: v for k, v in strip(evaluate3(xor, ms)).items() if k in ("accuracy", "weighted")}
    exp["landmark_b_without_q"] = {k: v for k, v in strip(evaluate3(bonly, ms)).items() if k in ("accuracy", "weighted")}
    exp["landmark_constant0"] = {"accuracy": 1 - out["test_stream_base_rates"]["P_q1"] * 1.0, "note": "see C (out=d=0)"}
    out["expected_initials_on_8001"] = exp
    json.dump(out, open("results/precheck.json", "w"), indent=1)
    for k, v in out.items():
        if k in ("per_run_identity",):
            print("identity: parents reproduced %s / first mutations identical %s (36 runs)" % (
                all(x["parent_unweighted_reproduced"] for x in v), all(x["first_mutation_identical"] for x in v)))
        else:
            print("%s: %s" % (k, v))


if __name__ == "__main__":
    main()
