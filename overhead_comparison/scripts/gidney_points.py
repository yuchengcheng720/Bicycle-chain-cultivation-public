"""Read the p = 1e-3 'This Work' points of Gidney, Shutty, Jones (arXiv:2409.17595) from its public data.

Input: assets/emulated-historical-stats.csv of github.com/Strilanc/magic-state-cultivation @ 871e68f
(md5 1a07ac72f83455d65e4a2b431ce6567f; not vendored, pass the local path).
For each point prints the error rate per kept state (already doubled in that csv, Assumption 3.1) and the
expected volume per kept state in qubit*rounds, as in its historical-comparison plot: the metadata field v
(its lifetime-integrated volume, cumulative qubit count) when present, else q*r*(shots+2)/(kept+1).
Table IV uses the last point of the d1=3 curve (gap 69, V = 8070.6) and of the d1=5 curve
(gap 116, V = 127164.4), recounted with live qubits by gidney_live_volume.py.
Output: data/gidney_points_p1e-3.csv.
Usage: python -I gidney_points.py <emulated-historical-stats.csv> > ../data/gidney_points_p1e-3.csv
"""
import csv, json, sys
if len(sys.argv) < 2:
    sys.exit("usage: python -I gidney_points.py <emulated-historical-stats.csv>")
SRC = sys.argv[1]
print("state,d1,d2,gap,qubits,rounds,keep,err_per_kept,errors,volume")
for r in csv.DictReader(open(SRC), skipinitialspace=True):
    m = json.loads(r["json_metadata"])
    if "This Work" not in m.get("c", "") or m.get("p") != 1e-3:
        continue
    s, e, d = int(r["shots"]), int(r["errors"]), int(r["discards"])
    v = m.get("v") or m["q"] * ((m.get("r") or 0) + (m.get("r2") or 0)) * (s + 2) / (s - d + 1)
    print(f'{m["state"]},{m.get("d1")},{m.get("d2")},{m.get("gap","")},{m["q"]},{m.get("r")},'
          f'{(s-d)/s:.4f},{e/(s-d):.3e},{e},{v:.1f}')
