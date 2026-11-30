"""Schedule-table-level comparison of the current trees (ref) with the geometric trees
(l1 / king / comb): hook cuts, tree-edge lengths, cat-qubit idling, displacement classes per layer.

Usage: python -I tree_eval.py OUT_JSON MODE [MODE ...]
Cat-qubit positions per geo_tree.cell (R half shifted by 7; ring pair r in row r). No circuit is
generated and no noise applied.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "switching"), str(HERE)]
import geo_tree  # noqa: E402

out = Path(sys.argv[1])
if out.exists():
    raise SystemExit(f"{out} already exists, refusing to overwrite")
modes = sys.argv[2:]
res = {"script": "tree_eval.py", "placement": "R half shifted by 7 cells; cat qubit w=260+3k+s at cell (k//7, k%7); rows wrapped", "modes": {}}
import core.double_check as dc  # noqa: E402
orig = (dc._cat_prep, dc._cat_merge)
for m in modes:
    dc._cat_prep, dc._cat_merge = orig
    if m.startswith("comb"):          # comb:<orient>:<rc>:<jc>[:<prep adjacency>]
        _, o_, rc_, jc_, *pa = m.split(":")
        geo_tree.patch_comb(pa[0] if pa else "l1", o_, int(rc_), int(jc_))
    else:
        geo_tree.patch(m)
    from routes.route2 import catm3z_context  # noqa: E402
    try:
        ctx = catm3z_context(5)
    except Exception as e:  # noqa: BLE001
        res["modes"][m] = {"error": repr(e)}
        print(m, "ERROR", e)
        continue
    geo_tree.cell_check(ctx)
    plan = ctx["plan"]
    r = {"first_t": plan.first_t, "last_t": plan.last_t, "B": plan.B}
    # hook cuts
    hc = {X: plan.trees[X]["hook_cuts"] for X in plan.trees}
    r["hook_min_cut_size_ge2"] = {X: min((c for s, _, c in v if s >= 2), default=None) for X, v in hc.items()}
    r["hook_cut1_size_ge2"] = {X: sum(1 for s, _, c in v if s >= 2 and c < 2) for X, v in hc.items()}
    r["n_hooks"] = {X: len(v) for X, v in hc.items()}
    # tree edges
    el = defaultdict(Counter)
    disp = defaultdict(set)
    for X, tr in plan.trees.items():
        for kind, key in (("split", "split"), ("merge", "mcx")):
            for t, es in tr[key].items():
                for a, b in es:
                    dr, dj = geo_tree.dcell(a, b)
                    el[kind][f"L1={dr + dj},Linf={max(dr, dj)}"] += 1
                    (ra, ja), (rb, jb) = geo_tree.cell(a), geo_tree.cell(b)
                    disp[(kind, t)].add(((rb - ra) % 5, jb - ja))
        r.setdefault("layers", {})[X] = {"split": len(tr["split"]), "merge": len(tr["mcx"]),
                                         "t_root": tr["t_root"], "mx": tr["mx"]}
    r["edge_len"] = {k: dict(sorted(v.items())) for k, v in el.items()}
    r["max_L1"] = max(int(s.split(",")[0][3:]) for v in el.values() for s in v)
    r["disp_classes_per_step"] = {f"{k}@{t}": len(v) for (k, t), v in sorted(disp.items())}
    r["disp_classes_total"] = sum(len(v) for v in disp.values())
    # idling: steps without an operation between the first and last operation of each cat qubit
    touch = defaultdict(set)
    for t, o in plan.ops.items():
        for kind, items in o.items():
            for x in items:
                qs = x if kind == "CX" else [x[1]] if kind in ("MX", "MZ") else [x]
                for q in qs:
                    touch[q].add(t)
    ff = {w: min(t for X in plan.feeds for a, _, t in plan.feeds[X] if a == w) for w in plan.cat}
    lf = {w: max(t for X in plan.feeds for a, _, t in plan.feeds[X] if a == w) for w in plan.cat}
    r["cat_idle_prep"] = sum(sum(1 for t in range(min(touch[q]), ff[q]) if t not in touch[q]) for q in plan.cat)
    r["cat_idle_merge"] = sum(sum(1 for t in range(lf[q] + 1, max(touch[q])) if t not in touch[q]) for q in plan.cat)
    idle = {q: (max(ts) - min(ts) + 1 - len(ts)) for q, ts in touch.items() if q in set(plan.cat)}
    r["cat_idle_total"] = sum(idle.values())
    r["cat_idle_max"] = max(idle.values())
    r["cat_idle_hist"] = dict(sorted(Counter(idle.values()).items()))
    res["modes"][m] = r
    print(m, json.dumps({k: r[k] for k in ("first_t", "last_t", "hook_min_cut_size_ge2", "hook_cut1_size_ge2",
                                           "max_L1", "disp_classes_total", "cat_idle_total", "cat_idle_prep", "cat_idle_merge", "cat_idle_max")},
                        ensure_ascii=False))
out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
