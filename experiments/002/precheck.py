"""G002 — pre-run checks (протокол, шаг 1). Writes results/precheck.json.

  1. r6 restores from experiments/001/results/best-structure.json (bit-exact vs G001).
  2. r6's output on the tick right BEFORE the query carries b on the new stream.
  3. Initial XOR accuracy of every starting structure: A (r6), B (12 random, seeds 3200..3211), C (empty).
  4. Evaluator sanity: r6 plus one XOR node reading (s, n1) with the output on it must score 1.0
     (this verifies world+evaluator and shows a one-node composition exists; it is developer
     knowledge, never injected into any run).
  5. MAX_NODES=16 override is effective.
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "001"))
sys.path.insert(0, HERE)

from substrate import Structure, System, S, D  # noqa: E402
from world import evaluate as evaluate_g001, episode_stream as g001_stream, MAIN_LENGTHS  # noqa: E402
from world2 import evaluate2, episode_stream2, prequery_scan, LEAD  # noqa: E402
from adapt_run import random_structure, training_stream2  # noqa: E402
import adapt  # noqa: E402

TEST_SEED_MAIN = 8001
TEST_EPISODES = 2048
B_SEED0 = 3200
N_RUNS = 12


def main_stream():
    return list(episode_stream2(random.Random(TEST_SEED_MAIN), TEST_EPISODES))


def strip(r):
    r = dict(r)
    r.pop("outputs", None)
    return r


def main():
    os.chdir(HERE)
    r6 = Structure.from_json(json.load(open(os.path.join(HERE, "..", "001", "results", "best-structure.json")))["structure"])
    out = {"lead_empty_ticks": LEAD, "test_seed_main": TEST_SEED_MAIN, "test_episodes": TEST_EPISODES}

    # 1. restore check: same outputs as G001 recorded, on G001's own test stream
    g001 = evaluate_g001(r6, g001_stream(random.Random(7001), 2048, MAIN_LENGTHS))
    out["r6_restored_g001_main_accuracy"] = round(g001["accuracy"], 4)
    out["r6_restored_g001_outputs_sha_prefix"] = "".join(map(str, g001["outputs"][:32]))
    out["r6_describe"] = r6.describe()

    # 2 & 3. r6 in the new world
    ms = main_stream()
    out["A_r6_initial_xor"] = strip(evaluate2(r6, ms))
    out["A_r6_prequery"] = prequery_scan(r6, ms)
    # also without the 4 leading empties (first-episode transient, for the record only)
    ms0 = list(episode_stream2(random.Random(TEST_SEED_MAIN), TEST_EPISODES, lead=0))
    out["A_r6_initial_xor_no_lead"] = strip(evaluate2(r6, ms0))

    # 3. B and C initials
    out["B_initials"] = []
    for i in range(N_RUNS):
        st = random_structure(B_SEED0 + i)
        out["B_initials"].append({"run": i, "seed": B_SEED0 + i, "compact": st.compact(),
                                  "xor": strip(evaluate2(st, ms)), "prequery": prequery_scan(st, ms)})
    c0 = Structure([], D)
    out["C_initial_xor"] = strip(evaluate2(c0, ms))

    # 4. evaluator sanity: one-node composition r6 + XOR(s, n1)
    n1 = 2 + 1
    comp = Structure(r6.nodes + [(S, n1, 0b0110)], 2 + len(r6.nodes)).validate()
    out["sanity_r6_plus_xor_node"] = strip(evaluate2(comp, ms))

    # 5. limit override
    out["max_nodes_in_effect"] = adapt.MAX_NODES
    json.dump(out, open("results/precheck.json", "w"), indent=1)
    for k, v in out.items():
        if k in ("B_initials",):
            print("B initials XOR accuracy:", [b["xor"]["accuracy"] for b in v])
            print("B initials best node_eq_b_before_query:", [max(b["prequery"]["node_eq_b_before_query"] or [0]) for b in v])
        elif isinstance(v, dict) and "accuracy" in v:
            print("%s: accuracy=%.4f by_bq=%s by_L=%s" % (k, v["accuracy"],
                  {kk: "%.2f" % (x[0] / x[1]) for kk, x in v["by_bq"].items()},
                  {kk: "%.2f" % (x[0] / x[1]) for kk, x in v["by_L"].items()}))
        else:
            print("%s: %s" % (k, v))


if __name__ == "__main__":
    main()
