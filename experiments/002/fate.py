"""G002 — fate of the inherited mechanism (протокол, шаг 3).

Classification follows prereg.md §7.5 exactly. Node identities come from the
external bookkeeping in adapt_run.run_adaptation2 (A* = inherited from r6,
B* = random start, N* = added during the run). Preservation alone is never
counted as reuse: a node must carry b before the query AND the output must
causally depend on it (paired counterfactual), or a transformed carrier must
still depend on inherited nodes (ablation).
"""

from substrate import Structure, LUT_NAMES
from world import evaluate as evaluate_g001
from world2 import evaluate2, prequery_scan, counterfactual

CARRIES = 0.99
CAUSAL = 0.95


def _frac(r):
    return round(r["accuracy"], 4)


def _ablate(st, idx, main_stream):
    s2 = st.copy()
    a, b, _ = s2.nodes[idx]
    s2.nodes[idx] = (a, b, 0)
    return {"lut0_main": _frac(evaluate2(s2, main_stream)),
            "lut0_prequery": prequery_scan(s2, main_stream)["node_eq_b_before_query"]}


def fate(structure, ident, main_stream, g001_stream):
    k = structure.n_nodes
    assert len(ident) == k, (len(ident), k)
    r = {"ident": list(ident),
         "inherited_alive": [ident[i] for i in range(k) if ident[i].startswith("A")],
         "describe": structure.describe(),
         "output_wire": structure.wire_name(structure.output)}
    pq = prequery_scan(structure, main_stream)
    r["node_eq_b_before_query"] = dict(zip(ident, pq["node_eq_b_before_query"]))
    r["output_before_query_eq_b"] = pq["output_before_query_eq_b"]
    r["g001_world_accuracy"] = _frac(evaluate_g001(structure, g001_stream))
    if structure.output >= 2:
        oi = structure.output - 2
        a, b, lut = structure.nodes[oi]
        r["output_node"] = {"ident": ident[oi], "in": [structure.wire_name(a), structure.wire_name(b)],
                            "lut": LUT_NAMES[lut]}
    carriers = [i for i in range(k) if (pq["node_eq_b_before_query"][i] or 0) >= CARRIES]
    r["carriers_b_before_query"] = [ident[i] for i in carriers]
    inv_carriers = [i for i in range(k) if (pq["node_eq_b_before_query"][i] or 0) <= 1 - CARRIES]
    r["carriers_not_b_before_query"] = [ident[i] for i in inv_carriers]
    a1 = [i for i in range(k) if ident[i] == "A1"]
    r["A1_alive"] = bool(a1)
    a1_carries = bool(a1) and (pq["node_eq_b_before_query"][a1[0]] or 0) >= CARRIES
    r["A1_carries_b"] = a1_carries

    # counterfactual target: A1 if alive and carrying b, else the first carrier
    target = a1[0] if a1_carries else (carriers[0] if carriers else (inv_carriers[0] if inv_carriers else None))
    r["counterfactual_target_is_inverted_carrier"] = bool(target is not None and not a1_carries and not carriers)
    cf = None
    if target is not None:
        cf = counterfactual(structure, main_stream, target)
        r["counterfactual"] = dict(cf, ident=ident[target])
    # for an inverted carrier the roles of b and not-b swap; "used" means the forced value that equals the
    # node's true encoding yields correct outputs and the other one does not
    used = cf is not None and cf["output_depends_on_node"] >= CAUSAL and (
        (cf["acc_forced_to_b"] >= CAUSAL and cf["acc_forced_to_not_b"] <= 1 - CAUSAL)
        or (cf["acc_forced_to_not_b"] >= CAUSAL and cf["acc_forced_to_b"] <= 1 - CAUSAL))

    # ablations of inherited live core (A0, A2, A3 and A1 if not the target) and of the target's carriers
    r["ablations"] = {}
    for i in range(k):
        if ident[i].startswith("A") and i != target:   # every inherited identity, incl. formerly dead ones
            ab = _ablate(structure, i, main_stream)
            r["ablations"][ident[i]] = {"main": ab["lut0_main"],
                                        "target_still_carries_b": ab["lut0_prequery"][target] if target is not None else None}
    if target is not None and ident[target] != "A1" and r["ablations"]:
        # does a non-A1 carrier depend on inherited nodes? (prereg names the former live core A0/A2/A3;
        # we record both: dependence on any inherited node, and on the former live core specifically)
        dep_any = any(v["target_still_carries_b"] < CARRIES for v in r["ablations"].values())
        dep_core = any(v["target_still_carries_b"] < CARRIES for idn, v in r["ablations"].items() if idn in ("A0", "A1", "A2", "A3"))
        r["carrier_depends_on_inherited_any"] = dep_any
        r["carrier_depends_on_inherited_former_core"] = dep_core
        r["carrier_depends_on_inherited"] = dep_core  # prereg §7.5 letter
    else:
        r["carrier_depends_on_inherited_any"] = r["carrier_depends_on_inherited_former_core"] = None
        r["carrier_depends_on_inherited"] = None

    # classification (prereg §7.5)
    if a1_carries and used:
        cls = "preserved & reused"
    elif not a1_carries and carriers and used and r["carrier_depends_on_inherited"]:
        cls = "modified & reused"
    elif a1_carries and not used:
        cls = "preserved, not reused"
    elif not carriers:
        cls = "destroyed / replaced"
    elif carriers and used and not r["carrier_depends_on_inherited"]:
        cls = "destroyed / replaced (new carrier independent of inherited nodes)"
    else:
        cls = "undetermined"
    r["classification"] = cls
    r["causally_used"] = bool(used)
    return r
