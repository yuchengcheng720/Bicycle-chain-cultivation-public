# Figures and cost reports

Scripts that regenerate the paper's data figures and the cost numbers behind Table IV from
the shipped `data/` directory. Outputs (`.pdf`/`.svg`/`.png`) are written into `out/` next to
the scripts.

| Script | Produces | Paper item |
|---|---|---|
| `gen_route1_cost.py` | Route-1 (megaquop) error-rate figure and report | Fig. 4(a) numbers; the \|Y> figure, Fig. 11 (`--model uniform_Y`); Sec. III B / App. E.3 numbers via `--report` |
| `gen_route2_cost.py` | Route-2 (gigaquop) error-rate figure and report | Fig. 4(b) numbers; Sec. III C numbers via `--report` |
| `gen_route_cost.py` | The two-panel combined figure | Fig. 4 |
| `gen_comparison.py` | The scheme-comparison figure (pinned Table IV entries) | Fig. 6; Table IV |
| `route2_volume.py` | Gigaquop space-time volume V_T (per-round live-qubit accounting) | Table IV "our volume" row; App. E.3 |

Usage (from the repository root, matplotlib required):

```
python figures/gen_route1_cost.py --report              # numbers quoted in the text
python figures/gen_route1_cost.py                       # both models into figures/out/: route1_cost and route1_cost_uniformY (Fig. 11)
python figures/gen_route1_cost.py --model uniform_Y     # only the |Y> variant (Fig. 11)
python figures/gen_route2_cost.py --report
python figures/gen_route_cost.py                        # Fig. 4 (both panels)
python figures/gen_comparison.py                        # Fig. 6 (pinned Table IV entries)
python figures/route2_volume.py [shots=4000000] [seed=20261119]
```

Data dependencies (all inside the repository): `data/route1/`, `data/route2/` and
`data/stage1/`. The digitized Chen points `overhead_comparison/data/chen_points_p1e-3.csv` are
not read by these scripts; they belong to `overhead_comparison/`, which takes the Table IV Chen
entries from them.
`route2_volume.py` imports the shipped `switching` module to build the route-2 circuit.

Conventions worth knowing:

- Route 1: curves come from `curves.csv` rows with `W = 1` (hard postselection after the
  switching round) and `confidence = g_eff_aug`; P_block is metric `any`, 1-F is metric
  `per_ring_weighted`, plotted on the same tau rows. Only front points (error rate below the
  previous kept point's Wilson 95% lower bound) are plotted, split where consecutive kept
  points are more than GAP = 0.08 apart in A_T; only the segment containing the operating
  point is drawn. The operating point is the last point of the sweep.
- Route 2: plotted points are unweighted count crossings (highest tau cell still leaving
  >= K failed shots), thinned to a minimum A_T spacing (MIN_DX); the operating
  point is the pooled K = 10 crossing (end of sweep), asserted equal to the campaign's
  `tau_final_v2_tables.json` entry (MIN_DX thinning; see the script constant).
- `gen_comparison.py` plots the Table IV entries as pinned constants; their derivations and
  sources are documented in `overhead_comparison/README.md` and its scripts.
- Figure styling comes from `paper.mplstyle` (a self-contained style sheet; the private
  style sheet and panel-alignment QA tooling used while preparing the paper are not part of
  this repository and are not needed to reproduce any number).
