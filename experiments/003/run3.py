"""G003 — orchestrates: pre-registration dump, 36 weighted runs (A/B/C x 12, G002 seeds),
tests, trajectories, heritage checkpoints (G003 and paired G002), causal tests,
summary. Writes results/.

Reproduce (from repo root):
    nix develop --command python3 experiments/003/precheck3.py
    nix develop --command python3 experiments/003/run3.py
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
sys.path.insert(0, os.path.join(HERE, "..", "002"))
sys.path.insert(0, HERE)

from substrate import Structure, D  # noqa: E402
from world import evaluate as evaluate_g001, episode_stream as g001_stream, MAIN_LENGTHS  # noqa: E402
from world2 import episode_stream2, trace2  # noqa: E402
from adapt_run import random_structure  # noqa: E402  (G002 rule)
from score3 import evaluate3, strip, frac, cells  # noqa: E402
from adapt_run3 import run_adaptation3  # noqa: E402
from fate3 import checkpoints_a, a1_removal_c, causal_test3, CHECKPOINTS  # noqa: E402
import adapt  # noqa: E402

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
W_PLATEAU = 0.80
W_Q0, W_Q1 = 4, 1


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main_stream():
    return list(episode_stream2(random.Random(TEST_SEED_MAIN), TEST_EPISODES))


def full_tests(st, ms):
    m = evaluate3(st, ms)
    st2 = Structure.from_json(json.loads(json.dumps(st.to_json())))
    r = evaluate3(st2, ms)
    return {"structure": st.to_json(), "compact": st.compact(), "describe": st.describe(), "n_nodes": st.n_nodes,
            "main": strip(m), "main_outputs_sha1": hashlib.sha1("".join(map(str, m["outputs"])).encode()).hexdigest(),
            "restored_main": strip(r), "restore_reproduces_exactly": r["outputs"] == m["outputs"]}


def stuck_on_b(t):
    bq = {k: frac(v) for k, v in t["main"]["by_bq"].items()}
    return (bq.get("0,0", 0) >= 0.95 and bq.get("1,0", 0) >= 0.95 and bq.get("0,1", 1) <= 0.05 and bq.get("1,1", 1) <= 0.05)


def trajectory(history, stream):
    pts = []
    for h in history:
        if h["accepted"]:
            e = evaluate3(Structure.from_compact(h["structure"]), stream)
            pts.append((h["c"], round(e["accuracy"], 3), round(e["weighted"], 3)))
    first_u = next((c for c, u, w in pts if u >= STRONG), None)
    first_w = next((c for c, u, w in pts if w >= W_PLATEAU), None)
    return {"first_c_unweighted_ge_095": first_u, "first_c_weighted_ge_080": first_w,
            "max_unweighted": max(u for _, u, _ in pts) if pts else None,
            "max_weighted": max(w for _, _, w in pts) if pts else None,
            "final_unweighted": pts[-1][1] if pts else None, "final_weighted": pts[-1][2] if pts else None,
            "n_accepted": len(pts), "points": pts}


def main():
    os.chdir(HERE)
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    env = {"git_head": git_head(), "python": platform.python_version(),
           "nixpkgs_rev": json.load(open(os.path.join(HERE, "..", "..", "flake.lock")))["nodes"]["nixpkgs"]["locked"]["rev"],
           "platform": platform.platform()}
    prereg = {"groups": list(GROUPS), "master_seed": MASTER_SEED, "run_seeds": RUN_SEEDS, "b_seed0": B_SEED0,
              "n_runs_per_group": N_RUNS, "n_candidates": N_CANDIDATES, "max_nodes": MAX_NODES, "max_nodes_in_effect": adapt.MAX_NODES,
              "train_episodes": TRAIN_EPISODES, "test_episodes": TEST_EPISODES, "analysis_episodes": ANALYSIS_EPISODES,
              "weights": {"q0": W_Q0, "q1": W_Q1}, "score": "S = (4*C0 + C1) / (4*N0 + N1); loop compares numerator 4*C0+C1 (>=)",
              "test_seed_main": TEST_SEED_MAIN, "test_seed_analysis": TEST_SEED_ANALYSIS, "g001_test_seed": G001_TEST_SEED,
              "trace_seed": TRACE_SEED, "main_test": "UNWEIGHTED accuracy on 8001, strong >= 0.95 (G002 semantics)",
              "checkpoints": list(CHECKPOINTS), "carrier_threshold": 0.99, "causal_threshold": 0.95, "plateau_weighted": W_PLATEAU,
              "paired_control": "G002 results/runs2.json (same seeds), analysed with the same code", "env": env}
    json.dump(prereg, open("results/prereg.json", "w"), indent=1)

    r6 = Structure.from_json(json.load(open(os.path.join(HERE, "..", "001", "results", "best-structure.json")))["structure"])
    G2 = json.load(open(os.path.join(HERE, "..", "002", "results", "runs2.json")))
    ms = main_stream()
    g1s = list(g001_stream(random.Random(G001_TEST_SEED), TEST_EPISODES, MAIN_LENGTHS))
    anas = list(episode_stream2(random.Random(TEST_SEED_ANALYSIS), ANALYSIS_EPISODES))
    out = {"prereg": prereg, "runs": []}

    for g in GROUPS:
        for i, rs in enumerate(RUN_SEEDS):
            t1 = time.time()
            if g == "A":
                init, ident0 = r6, ["A%d" % k for k in range(12)]
            elif g == "B":
                init, ident0 = random_structure(B_SEED0 + i), ["B%d" % k for k in range(12)]
            else:
                init, ident0 = Structure([], D), []
            res = run_adaptation3(init, ident0, rs, N_CANDIDATES, TRAIN_EPISODES)
            fin = full_tests(res["final"], ms)
            traj = trajectory(res["history"], anas)
            run = {"group": g, "run": i, "seed": rs, "initial_structure": init.to_json(), "initial_ident": ident0,
                   "n_accepted": sum(h["accepted"] for h in res["history"]), "seconds": round(time.time() - t1, 1),
                   "final": fin, "final_ident": res["final_ident"], "stuck_on_b": stuck_on_b(fin),
                   "best_by_train": {"c": res["best_by_train_c"], "train_num": res["best_by_train_num"],
                                     "tests": full_tests(res["best_by_train"], ms), "ident": res["best_by_train_ident"]},
                   "trajectory": traj, "history": res["history"]}
            if g == "A":
                run["a1_removed_at_c"] = a1_removal_c(res["history"], ident0)
                run["checkpoints"] = checkpoints_a(res["history"], ident0, init, anas, g1s)
            out["runs"].append(run)
            bq, Lc, _ = cells(fin)
            print("%s r%02d: acc=%4d k=%2d | unweighted=%.3f weighted=%.3f | (b,q)=%s L=%s | restore=%s stuck_on_b=%s | traj: 1st unw>=.95=%s 1st w>=.80=%s max unw=%.3f w=%.3f | A1 removed at %s (%.0fs)" % (
                g, i, run["n_accepted"], fin["n_nodes"], fin["main"]["accuracy"], fin["main"]["weighted"], bq, Lc,
                fin["restore_reproduces_exactly"], run["stuck_on_b"], traj["first_c_unweighted_ge_095"], traj["first_c_weighted_ge_080"],
                traj["max_unweighted"], traj["max_weighted"], run.get("a1_removed_at_c", "-"), time.time() - t1), flush=True)
            json.dump(out, open("results/runs3.json", "w"), separators=(",", ":"))

    # causal test for successful runs (all groups; A is the point)
    out["causal"] = []
    for run in out["runs"]:
        if run["final"]["main"]["accuracy"] >= STRONG:
            st = Structure.from_json(run["final"]["structure"])
            c = causal_test3(st, run["final_ident"], ms)
            out["causal"].append({"group": run["group"], "run": run["run"], **c})
            print("causal %s r%02d: %s | carriers=%s used=%s | %s" % (
                run["group"], run["run"], c["classification"], c.get("carriers"), c.get("used"),
                {u: {k: v[k] for k in ("polarity", "output_depends", "acc_forced_natural", "acc_forced_opposite", "depends_on_former_core", "reads_A1_directly", "in")} for u, v in c.get("per_carrier", {}).items()} if c.get("per_carrier") else ""), flush=True)
    # symmetric diagnostic on G002's saved A r0 heir (classification of G002 unchanged)
    g2a0 = next(r for r in G2["runs"] if r["group"] == "A" and r["run"] == 0)
    out["g002_symmetric_diagnostic"] = {"note": "polarity-aware test applied to G002 A r0 final; G002 classification unchanged",
                                        **causal_test3(Structure.from_json(g2a0["final"]["structure"]), g2a0["final_ident"], ms)}
    # paired heritage for G002 A runs with the same code
    out["g002_A_heritage"] = []
    for r in G2["runs"]:
        if r["group"] != "A":
            continue
        init = Structure.from_json(r["initial_structure"])
        out["g002_A_heritage"].append({"run": r["run"], "a1_removed_at_c": a1_removal_c(r["history"], r["initial_ident"]),
                                       "checkpoints": checkpoints_a(r["history"], r["initial_ident"], init, anas, g1s)})
    # traces for the first successful A (else first successful)
    succ = [r for r in out["runs"] if r["final"]["main"]["accuracy"] >= STRONG]
    pick = next((r for r in succ if r["group"] == "A"), succ[0] if succ else None)
    if pick:
        st = Structure.from_json(pick["final"]["structure"])
        out["traces"] = {"group": pick["group"], "run": pick["run"], "ident": pick["final_ident"], "structure": pick["final"]["compact"],
                         "ticks": [t for t in trace2(st, random.Random(TRACE_SEED), 6) if t["ep"] < 4]}
    json.dump(out, open("results/runs3.json", "w"), separators=(",", ":"))
    write_summary(out, G2)
    print("total %.0fs" % (time.time() - t0))


def fmt_cp(cp):
    if not cp["A1_present"]:
        return "c=%-4d A1=-   core=%d" % (cp["c"], len(cp["core_present"]))
    s = "c=%-4d A1=%s%s core=%d" % (cp["c"], cp["polarity"][0] if cp["is_carrier"] else ".",
                                    ("(%.2f)" % cp["strength"]) if cp["is_carrier"] else "(%.2f)" % cp["strength"], len(cp["core_present"]))
    if cp["is_carrier"] and "core_dep" in cp:
        s += " dep=%s" % ("Y" if cp["core_dep"]["depends_on_former_core"] else "n")
    return s


def write_summary(out, G2):
    L = []
    e = out["prereg"]["env"]
    L.append("G003 summary  git=%s python=%s nixpkgs=%s" % (e["git_head"], e["python"], e["nixpkgs_rev"]))
    L.append("training S = (4*C0+C1)/(4*N0+N1); main test UNWEIGHTED on 8001 (2048 ep), strong >= 0.95; paired control G002 (same seeds)")
    L.append("")
    L.append("%-3s %-3s | %-6s %-6s | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s %-5s | %-8s %-8s %-8s %-8s | %s" % (
        "g", "run", "unw", "w", "b,q=00", "01", "10", "11", "L=1", "L=2", "L=3", "rest.", "stuck", "trj1st.95", "trj1st.80", "maxU", "maxW", "A1 removed / classification"))
    for run in out["runs"]:
        f = run["final"]
        bq, Lc, _ = cells(f)
        tr = run["trajectory"]
        cls = next((c["classification"] for c in out.get("causal", []) if c["group"] == run["group"] and c["run"] == run["run"]), "")
        L.append("%-3s %-3d | %-6.3f %-6.3f | %-6s %-6s %-6s %-6s | %-6s %-6s %-6s | %-5s %-5s | %-8s %-8s %-8.3f %-8.3f | %s %s" % (
            run["group"], run["run"], f["main"]["accuracy"], f["main"]["weighted"], bq["0,0"], bq["0,1"], bq["1,0"], bq["1,1"],
            Lc["1"], Lc["2"], Lc["3"], "ok" if f["restore_reproduces_exactly"] else "NO", "Y" if run["stuck_on_b"] else "n",
            tr["first_c_unweighted_ge_095"], tr["first_c_weighted_ge_080"], tr["max_unweighted"], tr["max_weighted"],
            run.get("a1_removed_at_c", "-"), cls))
    L.append("")
    for g in GROUPS:
        rs = [r for r in out["runs"] if r["group"] == g]
        u = [r["final"]["main"]["accuracy"] for r in rs]
        w = [r["final"]["main"]["weighted"] for r in rs]
        succ = [r["run"] for r in rs if r["final"]["main"]["accuracy"] >= STRONG]
        L.append("%s: strong (unweighted>=0.95) %2d/12 %s | final unweighted min/mean/max %.3f/%.3f/%.3f | weighted %.3f/%.3f/%.3f | stuck_on_b %d | weighted>=0.75 & unweighted<0.6: %d | all 4 (b,q)>=0.99 & L>=0.99 in successful: %s" % (
            g, len(succ), succ, min(u), sum(u) / len(u), max(u), min(w), sum(w) / len(w), max(w), sum(r["stuck_on_b"] for r in rs),
            sum(1 for r in rs if r["final"]["main"]["weighted"] >= 0.75 and r["final"]["main"]["accuracy"] < 0.6),
            all(all(v >= 0.99 for v in cells(r["final"])[0].values()) and all(v >= 0.99 for v in cells(r["final"])[1].values()) for r in rs if r["run"] in succ)))
    L.append("restore bit-exact in all 36: %s" % all(r["final"]["restore_reproduces_exactly"] for r in out["runs"]))
    L.append("")
    L.append("Heritage, A runs (checkpoints on 8003; polarity b/not-b, strength; dep = carrier depends on former core A0/A2/A3 by ablation):")
    L.append("  G003:")
    for r in out["runs"]:
        if r["group"] == "A":
            L.append("   r%02d A1 removed at %-5s | %s | g001 external at c=0/1000: %.3f/%.3f" % (
                r["run"], r["a1_removed_at_c"], " | ".join(fmt_cp(cp) for cp in r["checkpoints"]),
                r["checkpoints"][0]["g001_external"], r["checkpoints"][-1]["g001_external"]))
    L.append("  G002 (same code, saved histories):")
    for r in out["g002_A_heritage"]:
        L.append("   r%02d A1 removed at %-5s | %s | g001 external at c=0/1000: %.3f/%.3f" % (
            r["run"], r["a1_removed_at_c"], " | ".join(fmt_cp(cp) for cp in r["checkpoints"]),
            r["checkpoints"][0]["g001_external"], r["checkpoints"][-1]["g001_external"]))
    L.append("")
    for c in out.get("causal", []):
        L.append("causal %s r%02d: %s | all four core present=%s | used=%s | A1 preserved-but-unused=%s" % (c["group"], c["run"], c["classification"], c.get("all_four_core_present"), c.get("used"), c.get("A1_preserved_unused")))
        for idn, v in c.get("per_carrier", {}).items():
            L.append("   carrier %-5s pol=%-6s strength=%.3f in=%s | depends=%.3f nat=%.3f opp=%.3f used=%s | core_dep=%s ablation=%s reads_A1=%s" % (
                idn, v["polarity"], v["strength"], v["in"], v["output_depends"], v["acc_forced_natural"], v["acc_forced_opposite"], v["causally_used"],
                v["depends_on_former_core"], v["core_ablation"], v["reads_A1_directly"]))
    d = out.get("g002_symmetric_diagnostic", {})
    L.append("G002 A r0 symmetric diagnostic: %s | used=%s" % (d.get("classification"), d.get("used")))
    for idn, v in d.get("per_carrier", {}).items():
        L.append("   carrier %-5s pol=%-6s strength=%.3f in=%s | depends=%.3f nat=%.3f opp=%.3f used=%s | core_dep=%s ablation=%s" % (
            idn, v["polarity"], v["strength"], v["in"], v["output_depends"], v["acc_forced_natural"], v["acc_forced_opposite"], v["causally_used"], v["depends_on_former_core"], v["core_ablation"]))
    open("results/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
