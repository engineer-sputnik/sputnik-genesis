"""G003 — fate of the inherited mechanism, with polarity (протокол наблюдения §2–3).

A carrier is a node whose value right before the query equals b (polarity b) or
equals not-b (polarity not b) on >= 99 % of a balanced independent stream.
Polarity is fixed per evaluation (uniform over the stream). Preservation of an
identifier is not preservation of a mechanism: the carrier's dependence on the
former live core (A0, A2, A3; A1 itself when it is not the carrier) is checked
by LUT->0 ablation with polarity-aware strength max(p, 1-p). Constant or
uninformative nodes cannot reach 0.99 on a balanced stream (strength ~ 0.5).
"""

from substrate import Structure
from world import evaluate as evaluate_g001
from world2 import prequery_scan
from substrate import System

CHECKPOINTS = (0, 25, 50, 100, 250, 500, 1000)
CORE = ("A0", "A1", "A2", "A3")
CARRIER = 0.99
CAUSAL = 0.95


def structure_at(history, ident0, init, c):
    """(Structure, ident) after all accepted mutations with c' <= c; the initial if none."""
    st, idn = init, list(ident0)
    for h in history:
        if h["accepted"] and h["c"] <= c:
            st, idn = Structure.from_compact(h["structure"]), list(h["ident"])
    return st, idn


def a1_removal_c(history, ident0):
    """Candidate index at which identity A1 was removed, or None (right-censored at 1000)."""
    ident = list(ident0)
    for h in history:
        if not h["accepted"]:
            continue
        if h["op"] == "add":
            ident = ident + ["N%d" % h["c"]]
        elif h["op"] == "remove":
            j = int(h["detail"].split("n")[1])
            gone = ident[j]
            ident = ident[:j] + ident[j + 1:]
            if gone == "A1":
                return h["c"]
    return None


def _strength(p):
    return max(p, 1 - p)


def carrier_status(st, idx, stream):
    p = prequery_scan(st, stream)["node_eq_b_before_query"][idx]
    return {"p_eq_b": round(p, 4), "polarity": "b" if p >= 0.5 else "not b",
            "strength": round(_strength(p), 4), "is_carrier": _strength(p) >= CARRIER}


def core_dependence(st, ident, idx, stream):
    """Ablate every present former-core node other than idx; strength of idx after each."""
    out = {}
    for j, idn in enumerate(ident):
        if idn in CORE and j != idx:
            s2 = st.copy()
            a, b, _ = s2.nodes[j]
            s2.nodes[j] = (a, b, 0)
            p = prequery_scan(s2, stream)["node_eq_b_before_query"][idx]
            out[idn] = round(_strength(p), 4)
    return {"ablated": out, "depends_on_former_core": (any(v < CARRIER for v in out.values()) if out else None)}


def _cf_rows(st, stream, j):
    sy = System(st)
    sy.reset()
    rows = []
    for (s, d, isq, b, q, L) in stream:
        if not isq:
            sy.step(s, d)
            continue
        snap = list(sy.state)
        out_orig = sy.step(s, d)
        after = list(sy.state)
        forced = {}
        for v in (0, 1):
            sy.state = list(snap)
            sy.state[j] = v
            forced[v] = sy.step(s, d)
        sy.state = after
        rows.append((b, q, snap[j], out_orig, forced[0], forced[1]))
    return rows


def causal_test3(st, ident, stream):
    """Polarity-aware causal test on the query tick, applied to EVERY carrier (strength >= 0.99);
    classification follows the causally used carrier(s). Criteria per carrier: forcing in {0,1}
    changes the output on >= 95 % of episodes; forcing the natural encoding of b -> correct >= 95 %;
    forcing the opposite -> incorrect >= 95 %. Link to the former live core = LUT->0 ablation of the
    present A0/A2/A3 nodes drops the carrier's strength below 0.99."""
    k = st.n_nodes
    pq = prequery_scan(st, stream)["node_eq_b_before_query"]
    carriers = [i for i in range(k) if _strength(pq[i]) >= CARRIER]
    r = {"carriers": [(ident[i], "b" if pq[i] >= 0.5 else "not b", round(_strength(pq[i]), 4)) for i in carriers],
         "all_four_core_present": [x for x in CORE if x in ident]}
    if not carriers:
        r.update({"classification": "undetermined (no carrier)", "used": []})
        return r
    per = {}
    for i in carriers:
        pol = "b" if pq[i] >= 0.5 else "not b"
        rows = _cf_rows(st, stream, i)
        n = len(rows)

        def mean(xs):
            return round(sum(xs) / n, 4) if n else None
        nat = lambda b: b if pol == "b" else 1 - b
        dep = mean([int(r_[4] != r_[5]) for r_ in rows])
        acc_n = mean([int((r_[4] if nat(r_[0]) == 0 else r_[5]) == (r_[0] ^ r_[1])) for r_ in rows])
        acc_o = mean([int((r_[5] if nat(r_[0]) == 0 else r_[4]) == (r_[0] ^ r_[1])) for r_ in rows])
        used = dep >= CAUSAL and acc_n >= CAUSAL and acc_o <= 1 - CAUSAL
        cd = core_dependence(st, ident, i, stream)
        a, b_, _ = st.nodes[i]
        reads_A1 = (ident[i] != "A1") and (2 + ident.index("A1") in (a, b_) if "A1" in ident else False)
        per[ident[i]] = {"polarity": pol, "strength": round(_strength(pq[i]), 4), "output_depends": dep,
                         "acc_forced_natural": acc_n, "acc_forced_opposite": acc_o, "causally_used": bool(used),
                         "depends_on_former_core": cd["depends_on_former_core"], "core_ablation": cd["ablated"],
                         "reads_A1_directly": bool(reads_A1), "in": [st.wire_name(a), st.wire_name(b_)]}
    r["per_carrier"] = per
    used = [idn for idn, v in per.items() if v["causally_used"]]
    r["used"] = used
    r["A1_preserved_unused"] = ("A1" in per) and ("A1" not in used)
    if not used:
        cls = "preserved, not reused" if "A1" in per else "undetermined (carriers not causally used)"
    elif "A1" in used and per["A1"]["depends_on_former_core"]:
        cls = "preserved & reused"
    elif any(per[u]["depends_on_former_core"] for u in used):
        cls = "transformed, link to former core proven"
    else:
        cls = "replaced (carrier independent of former core)"
    r["classification"] = cls
    return r


def checkpoints_a(history, ident0, init, stream, g001_stream):
    """Per checkpoint: presence of A1 and of all four core nodes, A1 carrier status with polarity,
    dependence of a carrier on the former core, and the old EXTERNAL ability (G001 accuracy)."""
    out = []
    for c in CHECKPOINTS:
        st, idn = structure_at(history, ident0, init, c)
        row = {"c": c, "k": st.n_nodes, "A1_present": "A1" in idn, "core_present": [x for x in CORE if x in idn],
               "g001_external": round(evaluate_g001(st, g001_stream)["accuracy"], 4)}
        if "A1" in idn:
            i = idn.index("A1")
            cs = carrier_status(st, i, stream)
            row.update(cs)
            if cs["is_carrier"]:
                row["core_dep"] = core_dependence(st, idn, i, stream)
        out.append(row)
    return out
