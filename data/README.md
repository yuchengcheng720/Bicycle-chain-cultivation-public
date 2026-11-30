# Data — summaries of the formal runs

This directory ships the sufficient statistics of the formal sampling runs of stage 1 and the
two routes, so that each value the paper quotes from these runs can be recomputed without the
raw data
(the raw data of the two routes, 17.6 GB, are deposited in a Zenodo record; see `ZENODO.md`).

| Subdirectory | Content | Paper sections |
|---|---|---|
| `stage1/` | The two 1e10-shot stage-1 (Steane cultivation) formal batches: run manifests, circuits, summaries | Sec. III A; App. D.4/E.3/E.4/E.7 |
| `route1/` | The two 5e8-shot route-1 (megaquop, BC(3,7)) formal batches: summaries, manifests, full postselection sweeps | Sec. III B; Fig. 4(a); Fig. 11; App. E.3/E.7 |
| `route2/` | Release edition of the route-2 (gigaquop) 5e10 GPU campaign curated package: sufficient statistics, tau tables, identity records, per-wave table | Sec. III C; Fig. 4(b); Table IV; Fig. 6(b); App. E.3 |

- `SUMMARY.csv` — every simulated number cited in the paper with its location in the paper,
  the shipped data file and field it comes from, how it was produced, and how to verify it.
  A *simulated number* is a value this work obtained by sampling or by exactly enumerating
  the circuits of its own protocol (stage 1, the two routes, the global double check and its
  variants), or a value derived from such values (ratios, floors, attempts per state,
  space-time volumes, and the volume ratios against the compared schemes). Not counted:
  code parameters and circuit sizes, decoder parameters (Table V), plotting choices,
  literature values, the error rates and volumes of the compared schemes
  (`../overhead_comparison/README.md`), and the Clifford-surrogate rate 3.42e-7 quoted in the footnote of Sec. III A (taken from the
  published `stats.csv` of Gidney, Shutty and Jones, arXiv:2409.17595, like the 9.73e-7 next to it). The file has 62 rows. Rows 40-62 point to outputs under
  `../verification/circuit_level/`, to `../figures/` reports and to
  `../overhead_comparison/README.md` as well as to files in this directory. Row 62 is the ratio of the stage-1 p_init to the literature value 9.73e-7; that
  value itself is not counted. Row 26 states what the shipped data support (a lower bound on the fraction of
  stopped decodes without a solution).
- `MANIFEST.sha256` — sha256 of every file in this directory tree.

Entry points for recomputation: `python route2/verify_curated.py` (24 anchors),
`figures/gen_route1_cost.py --report`, `figures/gen_route2_cost.py --report`,
`figures/route2_volume.py`. Run manifests document parameters and seeds; each subdirectory
README explains how to rerun the batch from scratch.

## License

The data files in this directory are licensed under Creative Commons Attribution 4.0
International (CC BY 4.0); see `../LICENSE-DATA`. The `route2/verify_curated.py` entry point is
code and remains under the MIT License.
