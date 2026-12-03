"""G001 — orchestrates: pre-registration dump, 12 adaptation runs, all tests,
restore test, causal interventions, traces, summary. Writes results/.

Reproduce (from repo root):
    nix develop --command python3 experiments/001/run.py
"""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

from substrate import Structure, System, S, D
from world import evaluate, episode_stream, trace, MAIN_LENGTHS, TRANSFER_LENGTHS
from adapt import run_adaptation, train_seed

N_RUNS = 12
N_CANDIDATES = 1000
MAX_NODES = 12
TRAIN_EPISODES = 64
TEST_EPISODES = 2048
MASTER_SEED = 20261203
RUN_SEEDS = [MASTER_SEED + i for i in range(N_RUNS)]
TEST_SEED_MAIN = 7001
TEST_SEED_TRANSFER = 7002
TRACE_SEED = 9001

HERE = os.path.dirname(os.path.abspath(__file__))


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main_stream():
    return list(episode_stream(random.Random(TEST_SEED_MAIN), TEST_EPISODES, MAIN_LENGTHS))


def transfer_stream():
    return list(episode_stream(random.Random(TEST_SEED_TRANSFER), TEST_EPISODES, TRANSFER_LENGTHS))


def full_tests(st):
    ms = main_stream()
    main = evaluate(st, ms)
    destroyed = evaluate(st, ms, destroy_state_before_empty=True)
    transfer = evaluate(st, transfer_stream())
    # restore: serialise -> deserialise -> fresh System -> same stream, bit-exact
    st2 = Structure.from_json(json.loads(json.dumps(st.to_json())))
    restored = evaluate(st2, ms)
    return {
        "structure": st.to_json(),
        "compact": st.compact(),
        "describe": st.describe(),
        "n_nodes": st.n_nodes,
        "main": strip(main),
        "main_outputs_sha1": hashlib.sha1("".join(map(str, main["outputs"])).encode()).hexdigest(),
        "state_destroyed": strip(destroyed),
        "transfer_4_6": strip(transfer),
        "restored_main": strip(restored),
        "restore_reproduces_exactly": restored["outputs"] == main["outputs"],
    }


def strip(r):
    r = dict(r)
    r.pop("outputs", None)
    r["accuracy"] = round(r["accuracy"], 4)
    return r


def frac(e):
    return round(e[0] / e[1], 4) if e[1] else None


def causal_tests(st):
    """Per-node interventions on the main stream: LUT->0 (kill node) and
    state-zeroed-every-tick (kill only its memory)."""
    ms = main_stream()
    base = evaluate(st, ms)["accuracy"]
    rows = []
    for j in range(st.n_nodes):
        killed = st.copy()
        a, b, _ = killed.nodes[j]
        killed.nodes[j] = (a, b, 0)
        k_acc = evaluate(killed, ms)["accuracy"]

        class ZeroOne(System):
            def __init__(self, structure, j):
                super().__init__(structure)
                self.j = j

            def step(self, s, d):
                self.state[self.j] = 0
                return super().step(s, d)

        sys_ = ZeroOne(st, j)
        n = correct = 0
        for (s, d, last, b, _bp, _L) in ms:
            out = sys_.step(s, d)
            if last:
                n += 1
                correct += int(out == b)
        rows.append({"node": j, "kill_lut0_main": round(k_acc, 4), "zero_state_each_tick_main": round(correct / n, 4)})
    return {"base_main": round(base, 4), "per_node": rows}


def traces(st):
    """A few episodes chosen to show identical empty input -> different correct outputs."""
    rng = random.Random(TRACE_SEED)
    ticks = trace(st, rng, 8, MAIN_LENGTHS)
    # keep episodes 1..5 for brevity
    return [t for t in ticks if t["ep"] < 5]


def main():
    os.chdir(HERE)
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    env = {
        "git_head": git_head(),
        "python": platform.python_version(),
        "nixpkgs_rev": json.load(open(os.path.join(HERE, "..", "..", "flake.lock")))["nodes"]["nixpkgs"]["locked"]["rev"]
        if os.path.exists(os.path.join(HERE, "..", "..", "flake.lock")) else None,
        "platform": platform.platform(),
    }
    prereg = {
        "master_seed": MASTER_SEED, "run_seeds": RUN_SEEDS, "n_runs": N_RUNS,
        "n_candidates": N_CANDIDATES, "max_nodes": MAX_NODES, "train_episodes": TRAIN_EPISODES,
        "test_episodes": TEST_EPISODES, "lengths_main": list(MAIN_LENGTHS), "lengths_transfer": list(TRANSFER_LENGTHS),
        "test_seed_main": TEST_SEED_MAIN, "test_seed_transfer": TEST_SEED_TRANSFER, "trace_seed": TRACE_SEED,
        "train_seed_rule": "(run_seed * 1000003 + candidate) mod 2^32",
        "acceptance": "candidate >= parent on the same fresh 64-episode stream (ties accepted)",
        "mutation_ops": ["add", "remove", "rewire_in", "rewire_out", "change_fn (uniform among valid, single step)"],
        "strong_result_rule": "main >= 0.95 in >= 1 run; initial ~0.50; state_destroyed in [0.45, 0.55]",
        "env": env,
    }
    json.dump(prereg, open("results/prereg.json", "w"), indent=1)

    initial = Structure([], D)
    out = {"prereg": prereg, "initial": full_tests(initial), "runs": []}
    print("initial:", initial.compact(), "main=%.3f destroyed=%.3f transfer=%.3f" % (
        out["initial"]["main"]["accuracy"], out["initial"]["state_destroyed"]["accuracy"], out["initial"]["transfer_4_6"]["accuracy"]), flush=True)

    best_i, best_acc = None, -1.0
    for i, rs in enumerate(RUN_SEEDS):
        t1 = time.time()
        res = run_adaptation(initial, rs, N_CANDIDATES, TRAIN_EPISODES)
        fin = full_tests(res["final"])
        bst = full_tests(res["best_by_train"])
        n_acc = sum(h["accepted"] for h in res["history"])
        run = {
            "run": i, "seed": rs, "n_accepted": n_acc, "seconds": round(time.time() - t1, 1),
            "final_training_score": res["history"][-1]["cand_score"] if res["history"][-1]["accepted"] else res["history"][-1]["parent_score"],
            "final": fin,
            "best_by_train": {"c": res["best_by_train_c"], "train_score": res["best_by_train_score"], "tests": bst},
            "history": res["history"],
        }
        out["runs"].append(run)
        m = fin["main"]["accuracy"]
        if m > best_acc:
            best_i, best_acc = i, m
        print("run %2d seed=%d acc=%4d  final k=%2d main=%.3f destr=%.3f transf=%.3f | best-seen c=%4d k=%2d main=%.3f  (%.0fs)" % (
            i, rs, n_acc, fin["n_nodes"], m, fin["state_destroyed"]["accuracy"], fin["transfer_4_6"]["accuracy"],
            res["best_by_train_c"], bst["n_nodes"], bst["main"]["accuracy"], time.time() - t1), flush=True)
        json.dump(out, open("results/runs.json", "w"), indent=1)

    # causal tests + traces on the best final structure by main-test accuracy
    best_st = Structure.from_json(out["runs"][best_i]["final"]["structure"])
    out["causal"] = {"run": best_i, "structure": best_st.compact(), **causal_tests(best_st)}
    out["traces"] = {"run": best_i, "structure": best_st.compact(), "ticks": traces(best_st)}
    json.dump(out, open("results/runs.json", "w"), indent=1)

    # summary
    lines = []
    lines.append("G001 summary  git=%s  python=%s  nixpkgs=%s" % (env["git_head"], env["python"], env["nixpkgs_rev"]))
    lines.append("prereg: %s" % json.dumps({k: prereg[k] for k in ("n_runs", "n_candidates", "max_nodes", "train_episodes", "test_episodes", "acceptance")}))
    lines.append("")
    lines.append("%-6s %-7s %-4s | %-6s %-6s %-6s | %-7s %-7s %-7s %-7s | %s" % (
        "struct", "k", "acc", "main", "destr", "transf", "L=1", "L=2", "L=3", "L=4-6", "transitions 0->0 0->1 1->0 1->1"))
    r0 = out["initial"]
    lines.append(fmt_row("init", r0, 0, 0))
    for run in out["runs"]:
        lines.append(fmt_row("r%d.fin" % run["run"], run["final"], run["run"], run["n_accepted"]))
        lines.append(fmt_row("r%d.best" % run["run"], run["best_by_train"]["tests"], run["run"], run["n_accepted"]))
    strong = [run["run"] for run in out["runs"]
              if run["final"]["main"]["accuracy"] >= 0.95 and 0.45 <= run["final"]["state_destroyed"]["accuracy"] <= 0.55]
    lines.append("")
    lines.append("strong result (final structure): runs %s of %d" % (strong, N_RUNS))
    lines.append("restore reproduces exactly in all runs: %s" % all(run["final"]["restore_reproduces_exactly"] for run in out["runs"]))
    mains = [run["final"]["main"]["accuracy"] for run in out["runs"]]
    lines.append("final main accuracy: min=%.3f max=%.3f mean=%.3f" % (min(mains), max(mains), sum(mains) / len(mains)))
    lines.append("")
    lines.append("causal (run %d): base main=%.3f" % (best_i, out["causal"]["base_main"]))
    for row in out["causal"]["per_node"]:
        lines.append("  node %d: lut->0: %.3f   state zeroed each tick: %.3f" % (row["node"], row["kill_lut0_main"], row["zero_state_each_tick_main"]))
    lines.append("best final structure: %s" % best_st.describe())
    txt = "\n".join(lines)
    open("results/summary.txt", "w").write(txt + "\n")
    print("\n" + txt)
    print("total %.0fs" % (time.time() - t0))


def fmt_row(label, t, run, acc):
    m = t["main"]
    byL = {k: frac(v) for k, v in m["by_L"].items()}
    tr = {k: frac(v) for k, v in m["by_transition"].items()}
    return "%-7s k=%-2d acc=%-4d | %-6.3f %-6.3f %-6.3f | %-7s %-7s %-7s %-7.3f | %s" % (
        label, t["n_nodes"], acc, m["accuracy"], t["state_destroyed"]["accuracy"], t["transfer_4_6"]["accuracy"],
        byL.get("1"), byL.get("2"), byL.get("3"), t["transfer_4_6"]["accuracy"],
        "  ".join("%s:%.2f" % (k, v) for k, v in tr.items()))


if __name__ == "__main__":
    main()
