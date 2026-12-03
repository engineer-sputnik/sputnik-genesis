"""G002 — orchestrates: pre-registration dump, 36 runs (A/B/C x 12), tests,
trajectories, fate analysis, traces, summary. Writes results/.

Reproduce (from repo root):
    nix develop --command python3 experiments/002/precheck.py
    nix develop --command python3 experiments/002/run2.py
"""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "001"))
sys.path.insert(0, HERE)

from substrate import Structure, D  # noqa: E402
from world import evaluate as evaluate_g001, episode_stream as g001_stream, MAIN_LENGTHS  # noqa: E402
from world2 import evaluate2, episode_stream2, trace2, prequery_scan  # noqa: E402
from adapt_run import run_adaptation2, random_structure, training_stream2  # noqa: E402
import adapt  # noqa: E402
from fate import fate  # noqa: E402

GROUPS = ("A", "B", "C")
N_RUNS = 12
N_CANDIDATES = 1000
MAX_NODES = 16
TRAIN_EPISODES = 64
TEST_EPISODES = 2048
ANALYSIS_EPISODES = 1024
MASTER_SEED = 20261220
RUN_SEEDS = [MASTER_SEED + i for i in range(N_RUNS)]
B_SEED0 = 3200
TEST_SEED_MAIN = 8001
TEST_SEED_ANALYSIS = 8003
G001_TEST_SEED = 7001
TRACE_SEED = 9001
STRONG = 0.95


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main_stream():
    return list(episode_stream2(random.Random(TEST_SEED_MAIN), TEST_EPISODES))


def g001_stream_():
    return list(g001_stream(random.Random(G001_TEST_SEED), TEST_EPISODES, MAIN_LENGTHS))


def full_tests(st, ms):
    main = evaluate2(st, ms)
    st2 = Structure.from_json(json.loads(json.dumps(st.to_json())))
    restored = evaluate2(st2, ms)
    return {"structure": st.to_json(), "compact": st.compact(), "describe": st.describe(), "n_nodes": st.n_nodes,
            "main": strip(main), "main_outputs_sha1": hashlib.sha1("".join(map(str, main["outputs"])).encode()).hexdigest(),
            "restored_main": strip(restored), "restore_reproduces_exactly": restored["outputs"] == main["outputs"]}


def strip(r):
    r = dict(r)
    r.pop("outputs", None)
    return r


def frac(e):
    return round(e[0] / e[1], 3) if e[1] else None


def cells(t):
    m = t["main"]
    return {k: frac(v) for k, v in m["by_bq"].items()}, {k: frac(v) for k, v in m["by_L"].items()}


def trajectory(history, stream):
    out = []
    for h in history:
        if h["accepted"]:
            acc = evaluate2(Structure.from_compact(h["structure"]), stream)["accuracy"]
            out.append((h["c"], round(acc, 3)))
    ge = [c for c, a in out if a >= STRONG]
    first = ge[0] if ge else None
    after = [a for c, a in out if first is not None and c >= first]
    return {"first_c_ge_095": first, "max": max(a for _, a in out) if out else None,
            "final": out[-1][1] if out else None,
            "frac_ge_095_after_first": (round(sum(a >= STRONG for a in after) / len(after), 3) if after else None),
            "n_accepted": len(out), "points": out}


def main():
    os.chdir(HERE)
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    env = {"git_head": git_head(), "python": platform.python_version(),
           "nixpkgs_rev": json.load(open(os.path.join(HERE, "..", "..", "flake.lock")))["nodes"]["nixpkgs"]["locked"]["rev"],
           "platform": platform.platform()}
    prereg = {"groups": list(GROUPS), "master_seed": MASTER_SEED, "run_seeds": RUN_SEEDS, "b_seed0": B_SEED0,
              "n_runs_per_group": N_RUNS, "n_candidates": N_CANDIDATES, "max_nodes": MAX_NODES,
              "max_nodes_in_effect": adapt.MAX_NODES, "train_episodes": TRAIN_EPISODES, "test_episodes": TEST_EPISODES,
              "analysis_episodes": ANALYSIS_EPISODES, "test_seed_main": TEST_SEED_MAIN,
              "test_seed_analysis": TEST_SEED_ANALYSIS, "g001_test_seed": G001_TEST_SEED, "trace_seed": TRACE_SEED,
              "train_seed_rule": "(run_seed * 1000003 + candidate) mod 2^32 (G001 rule)",
              "acceptance": "candidate >= parent on the same fresh 64-episode stream (ties accepted) — G001",
              "strong_result": "final main accuracy >= 0.95 on 2048-episode test",
              "lead_empty_ticks": 4, "env": env}
    json.dump(prereg, open("results/prereg.json", "w"), indent=1)

    r6 = Structure.from_json(json.load(open(os.path.join(HERE, "..", "001", "results", "best-structure.json")))["structure"])
    ms = main_stream()
    g1s = g001_stream_()
    out = {"prereg": prereg, "initials": {}, "runs": []}

    # initials on all tests (A once, B per run, C once)
    out["initials"]["A"] = {"structure": r6.to_json(), "compact": r6.compact(), **full_tests(r6, ms), "ident": ["A%d" % i for i in range(12)]}
    out["initials"]["B"] = []
    for i in range(N_RUNS):
        st = random_structure(B_SEED0 + i)
        out["initials"]["B"].append({"run": i, "seed": B_SEED0 + i, "structure": st.to_json(), "compact": st.compact(), **full_tests(st, ms)})
    c0 = Structure([], D)
    out["initials"]["C"] = {"structure": c0.to_json(), "compact": c0.compact(), **full_tests(c0, ms), "ident": []}
    print("initials XOR: A=%.3f  B=%s  C=%.3f" % (out["initials"]["A"]["main"]["accuracy"],
          ["%.2f" % b["main"]["accuracy"] for b in out["initials"]["B"]], out["initials"]["C"]["main"]["accuracy"]), flush=True)

    analysis_stream = list(episode_stream2(random.Random(TEST_SEED_ANALYSIS), ANALYSIS_EPISODES))
    for g in GROUPS:
        for i, rs in enumerate(RUN_SEEDS):
            t1 = time.time()
            if g == "A":
                init, ident0 = r6, ["A%d" % k for k in range(12)]
            elif g == "B":
                init, ident0 = Structure.from_json(out["initials"]["B"][i]["structure"]), ["B%d" % k for k in range(12)]
            else:
                init, ident0 = c0, []
            res = run_adaptation2(init, ident0, rs, N_CANDIDATES, TRAIN_EPISODES)
            fin = full_tests(res["final"], ms)
            traj = trajectory(res["history"], analysis_stream)
            fin_st = Structure.from_json(fin["structure"])
            pq = prequery_scan(fin_st, ms) if res["final_ident"] else {"node_eq_b_before_query": [], "output_before_query_eq_b": None}
            inh = [(res["final_ident"][j], round(pq["node_eq_b_before_query"][j], 3)) for j in range(len(res["final_ident"])) if res["final_ident"][j].startswith("A")]
            run = {"group": g, "run": i, "seed": rs, "initial_structure": init.to_json(), "initial_ident": ident0,
                   "inherited_alive_with_eq_b": inh, "A1_alive": "A1" in res["final_ident"],
                   "A1_eq_b": next((v for idn, v in inh if idn == "A1"), None),
                   "output_before_query_eq_b": pq["output_before_query_eq_b"],
                   "n_accepted": sum(h["accepted"] for h in res["history"]), "seconds": round(time.time() - t1, 1),
                   "final": fin, "final_ident": res["final_ident"],
                   "best_by_train": {"c": res["best_by_train_c"], "train_score": res["best_by_train_score"],
                                     "tests": full_tests(res["best_by_train"], ms), "ident": res["best_by_train_ident"]},
                   "trajectory": traj, "history": res["history"]}
            out["runs"].append(run)
            bq, L = cells(fin)
            print("%s run %2d: acc=%4d k=%2d main=%.3f cells(b,q)=%s L=%s restore=%s | traj first>=.95=%s final=%s max=%s (%.0fs)" % (
                g, i, run["n_accepted"], fin["n_nodes"], fin["main"]["accuracy"], bq, L, fin["restore_reproduces_exactly"],
                traj["first_c_ge_095"], traj["final"], traj["max"], time.time() - t1), flush=True)
            json.dump(out, open("results/runs2.json", "w"), separators=(",", ":"))

    # fate analysis for every run with final >= STRONG (all groups; A is the point)
    out["fate"] = []
    for run in out["runs"]:
        if run["final"]["main"]["accuracy"] >= STRONG:
            st = Structure.from_json(run["final"]["structure"])
            f = fate(st, run["final_ident"], ms, g1s)
            out["fate"].append({"group": run["group"], "run": run["run"], **f})
            print("fate %s r%02d: %s | A1 alive=%s carries=%s used=%s | g001-world=%.3f | carriers=%s" % (
                run["group"], run["run"], f["classification"], f["A1_alive"], f["A1_carries_b"], f["causally_used"],
                f["g001_world_accuracy"], f["carriers_b_before_query"]), flush=True)
    json.dump(out, open("results/runs2.json", "w"), separators=(",", ":"))

    # traces: first successful A heir (else first successful anywhere)
    cand = [r for r in out["runs"] if r["final"]["main"]["accuracy"] >= STRONG]
    pick = next((r for r in cand if r["group"] == "A"), cand[0] if cand else None)
    if pick:
        st = Structure.from_json(pick["final"]["structure"])
        out["traces"] = {"group": pick["group"], "run": pick["run"], "ident": pick["final_ident"], "structure": pick["final"]["compact"],
                         "ticks": [t for t in trace2(st, random.Random(TRACE_SEED), 6) if t["ep"] < 4]}
    json.dump(out, open("results/runs2.json", "w"), separators=(",", ":"))

    write_summary(out)
    print("total %.0fs" % (time.time() - t0))


def write_summary(out):
    L = []
    L.append("G002 summary  git=%s python=%s nixpkgs=%s" % (out["prereg"]["env"]["git_head"], out["prereg"]["env"]["python"], out["prereg"]["env"]["nixpkgs_rev"]))
    L.append("strong result: final main >= 0.95 (2048 ep, seed %d); paired seeds A/B/C; max nodes %d" % (TEST_SEED_MAIN, MAX_NODES))
    L.append("")
    L.append("%-7s %-3s | %-6s | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s | %-7s %-7s %-7s | %s" % (
        "group", "run", "k", "b,q=00", "01", "10", "11", "L=1", "L=2", "L=3", "rest.", "main", "traj1st", "trajEnd", "classification"))
    a = out["initials"]["A"]
    bq, Lc = cells(a)
    L.append("%-7s %-3s | %-6d | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s | %-7.3f" % ("init A", "", a["n_nodes"], bq["0,0"], bq["0,1"], bq["1,0"], bq["1,1"], Lc["1"], Lc["2"], Lc["3"], "-", a["main"]["accuracy"]))
    binit = out["initials"]["B"]
    L.append("%-7s %-3s | %-6s | main over 12 random starts: min=%.3f mean=%.3f max=%.3f" % ("init B", "", "12", min(x["main"]["accuracy"] for x in binit), sum(x["main"]["accuracy"] for x in binit) / 12, max(x["main"]["accuracy"] for x in binit)))
    c = out["initials"]["C"]
    bq, Lc = cells(c)
    L.append("%-7s %-3s | %-6d | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s | %-7.3f" % ("init C", "", c["n_nodes"], bq["0,0"], bq["0,1"], bq["1,0"], bq["1,1"], Lc["1"], Lc["2"], Lc["3"], "-", c["main"]["accuracy"]))
    fates = {(f["group"], f["run"]): f for f in out.get("fate", [])}
    for run in out["runs"]:
        f = run["final"]
        bq, Lc = cells(f)
        tr = run["trajectory"]
        L.append("%-7s %-3d | %-6d | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s | %-7.3f %-7s %-7s | %s" % (
            run["group"], run["run"], f["n_nodes"], bq["0,0"], bq["0,1"], bq["1,0"], bq["1,1"], Lc["1"], Lc["2"], Lc["3"],
            "ok" if f["restore_reproduces_exactly"] else "NO", f["main"]["accuracy"], tr["first_c_ge_095"], tr["final"],
            fates.get((run["group"], run["run"]), {}).get("classification", "")))
    L.append("")
    for g in GROUPS:
        rs = [r for r in out["runs"] if r["group"] == g]
        accs = [r["final"]["main"]["accuracy"] for r in rs]
        succ = [r["run"] for r in rs if r["final"]["main"]["accuracy"] >= STRONG]
        L.append("%s: strong %2d/12 (runs %s) | final main min=%.3f mean=%.3f max=%.3f | all (b,q) cells >= 0.99 in successful: %s" % (
            g, len(succ), succ, min(accs), sum(accs) / len(accs), max(accs),
            all(all(v >= 0.99 for v in cells(r["final"])[0].values()) and all(v >= 0.99 for v in cells(r["final"])[1].values()) for r in rs if r["run"] in succ)))
    L.append("restore bit-exact in all 36: %s" % all(r["final"]["restore_reproduces_exactly"] for r in out["runs"]))
    L.append("")
    for f in out.get("fate", []):
        L.append("fate %s r%02d: %s" % (f["group"], f["run"], f["classification"]))
        L.append("   inherited alive: %s | A1 alive=%s carries=%s used=%s | carriers(b before query)=%s" % (
            f["inherited_alive"], f["A1_alive"], f["A1_carries_b"], f["causally_used"], f["carriers_b_before_query"]))
        if "counterfactual" in f:
            cf = f["counterfactual"]
            L.append("   counterfactual on %s: depends=%.3f  acc orig=%.3f forced0=%.3f forced1=%.3f forced-to-b=%.3f forced-to-not-b=%.3f" % (
                cf["ident"], cf["output_depends_on_node"], cf["acc_original"], cf["acc_forced_0"], cf["acc_forced_1"], cf["acc_forced_to_b"], cf["acc_forced_to_not_b"]))
        if f.get("output_node"):
            L.append("   output node: %s" % f["output_node"])
        L.append("   ablations (LUT->0): %s | g001-world acc=%.3f" % (f["ablations"], f["g001_world_accuracy"]))
    open("results/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
