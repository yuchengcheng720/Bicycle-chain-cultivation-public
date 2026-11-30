"""Route-1 (megaquop, BC(3,7)) error-rate figure: per-state infidelity and block error rate
against the mean cultivation attempts per magic state A_T = 1/(eta*kappa).

Main-text figure (Fig. 4(a), drawn together with the gigaquop panel by gen_route_cost.py;
the standalone route1_cost output is kept for reference) and the |Y> figure, Fig. 11
(--model uniform_Y).

Data (the two 5e8-shot formal batches shipped in data/route1/):
  curves = the full postselection sweep of curves.csv (rows W = 1, confidence = g_eff_aug):
    P_block = metric "any"; 1-F = metric "per_ring_weighted" (same tau grid, row-aligned,
    asserted in the script);
  operating point = the last point of the sweep (summary.json
    windows["1"].any.g_eff_aug.targets is only used to locate and cross-check rows).
Plotting rule: only measured points on the "monotone decreasing front" are drawn - scanning
rows in order of increasing A_T, a row is kept when its error rate falls below the Wilson
95% lower bound of the previous kept point (a significant decrease); rows where more
attempts do not lower the error rate (plateaus) are dropped. The front is determined from
P_block alone; 1-F is drawn on the same tau rows (both curves share tau rows, and the
operating-point row is identified by its unique n_keep). Kept points split into segments
wherever consecutive A_T differ by more than GAP = 0.08 (the removed plateau lies between);
only the segment containing the operating point (the main curve) is drawn; other segments
and isolated points are dropped. Measured points on the main curve are drawn as visible
markers connected by lines, with Wilson bands along the curve. The script asserts that the
operating point lies within the main curve's A_T range with kept points within
Delta A_T <= 0.01 on both sides.
Hard-postselection-only reference = summary.json windows["1"] (hard postselection after the
switching round, no soft filter): the numbers the text quotes, printed by --report and not
drawn. --report also prints windows["4"] (all detectors of the three noisy rounds, "full hard
W=4") for comparison; the paper does not quote it.
Conventions: the operating point is chosen by block error rate P_block (App. E.2);
the main ordinate = the 2l-ring average infidelity E[sum w_i]/2l (T: Zbar -> 1, Xbar/Ybar ->
1/2; Y: Xbar, Zbar -> 1, Ybar -> 0; switching/routes/route1.py ring_failure_weight). Y's
P_block counts only rings with Xbar/Zbar residuals (run/settle.py failure_metrics_wide), a
different criterion from T - the two are not directly comparable. Floors: per-state p_init
and whole-block 2l*p_init. eta and p_init are taken per model from its own stage-1 batch
(see MODELS).
Space-time volume (uniform T only, printed by --report): V_T =
V_1/kappa + V_2/(2l*kappa) with V_1 counted over the four stage-1 rounds (injection,
stabilizer round, the two double-check rounds): V_1 = (13 + 14 + 15 s_25 + 15 s_33)/eta with
s_25 = 0.84840 and s_33 = 0.81136 (live-qubit convention as in Chen's volume_calc.py); V_2 =
84 (1 + 2 kappa_h1) (App. E.3 cost paragraph). The script also computes the variant
V_2 = 84 (1 + kappa_h1 + kappa_h2), with hard postselection also after round 2, a comparison
quantity of this script that the paper does not use.
Usage: python figures/gen_route1_cost.py [--model all|uniform_T|uniform_Y] [--report]
Outputs go to figures/out/route1_cost.{pdf,svg,png} (or route1_cost_uniformY.*); --report
prints the paper-quoted numbers to stderr without drawing.
"""
import argparse, csv, json, sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SW = ROOT / "data/route1"
ST1 = ROOT / "data/stage1"
STYLE = HERE / "paper.mplstyle"
OUTDIR = HERE / "out"
NBLK = 6                 # 2l, l = 3

#: The two shipped models. eta = keep_rate_raw of the stage-1 formal batch summary:
#:   uniform_T 0.6751101347  <- data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019
#:   uniform_Y 0.7251812706  <- data/stage1/Y/unitary-Y-double-compact-shots10000000000-formal-seed20261024
#: p_init = the route-1 batch manifest params.p_init (3.356e-7 / 1.409e-7); the script
#: asserts it agrees with the stage-1 kept_err to within 0.5%.
MODELS = {
    "uniform_T": dict(run="T/route1_T_l3_p0.001_R3_N500000000_seed20261111",
                      stage1="unitary-T-zflag-compact-shots10000000000-formal-seed20261019",
                      out="route1_cost", zoom=(2.54, 2.95), ylim=(1.3e-7, 1.2e-4), volume=True,
                      labels=((0.90, 0.80, "right"), (0.01, 0.155, "left")), ann_fw=None, x6=0.27, xp=0.45, wrap=True),
    "uniform_Y": dict(run="Y/route1_Y_l3_p0.001_R3_N500000000_seed20261112",
                      stage1="Y/unitary-Y-double-compact-shots10000000000-formal-seed20261024",
                      out="route1_cost_uniformY", zoom=(2.37, 2.80), ylim=(7e-8, 1.2e-4), label="",
                      labels=((0.85, 0.80, "right"), (0.25, 0.105, "left")), ann_fw=None, x6=0.005),
}
CONF = "g_eff_aug"
OP = "5e-06"            # the P_block = 5e-6 target shelf of summary.json, used to locate rows

#: Stage-1 space-time volume (App. E.3): four rounds counted after Gidney 2409.17595 Fig. 15
#: (injection, stabilizer round, the two double-check rounds). Survival at the start of each
#: round (constants from a 2e6-shot stim sample of the stage-1 circuit; the shipped fixed-seed
#: resample verification/circuit_level/volume/resample_arrival.py agrees within 3 sigma): injection 1, stabilizer round 1
#: (0.99689 after step 19, taken as 1), first magic check s_25 = 0.84840 (after step 25),
#: second s_33 = 0.81136 (after step 33). Live qubits per round follow Chen 2503.18657
#: volume_calc.py::active_qubits_calc (counted after the round's resets; measured qubits
#: leave): 13, 14, 15, 15 (the two Z flags included in the double-check rounds; qubits 4
#: and 5 are measured away in the stabilizer round). Only used for uniform_T.
N1, S1_ROUNDS = (13, 14, 15, 15), (1.0, 1.0, 0.84840, 0.81136)
#: Stage 2: 84 physical qubits per round (manifest circuit.num_qubits = 90 minus the 6
#: noiseless reference qubits), R = 3 noisy rounds.
N2 = 84
# Okabe-Ito palette
BLUE, VERM, GREY, BLACK = "#0072B2", "#D55E00", "#7F7F7F", "#000000"
FS = 7.2  # annotation font size: mathtext subscripts must stay >= 5 pt


def load(name):
    cfg = MODELS[name]
    run = SW / cfg["run"]
    S = json.load(open(run / "summary.json"))
    man = json.load(open(run / "manifest.json"))
    s1 = json.load(open(ST1 / cfg["stage1"] / "summary.json"))
    eta, p_init = s1["keep_rate_raw"], man["params"]["p_init"]
    assert abs(p_init / s1["kept_err"] - 1) < 5e-3, (name, p_init, s1["kept_err"])
    assert S["N"] == 5e8 and not S["partial"]
    rows = {"any": [], "per_ring_weighted": []}
    for r in csv.DictReader(open(run / "curves.csv")):
        if r["W"] == "1" and r["confidence"] == CONF and r["metric"] in rows:
            rows[r["metric"]].append(r)
    a, w = rows["any"], rows["per_ring_weighted"]
    assert len(a) == len(w) and all(x["tau"] == y["tau"] and x["n_keep"] == y["n_keep"] for x, y in zip(a, w))
    g = lambda rs, k: np.array([float(r[k]) for r in rs])
    k = g(a, "total_retention")
    d = dict(name=name, cfg=cfg, S=S, eta=eta, p_init=p_init, N=S["N"], kappa=k, x=1.0 / (eta * k),
             pb=g(a, "err"), pb_lo=g(a, "err_lo95"), pb_hi=g(a, "err_hi95"), pb_n=g(a, "fail_count"),
             fw=g(w, "err"), fw_lo=g(w, "err_lo95"), fw_hi=g(w, "err_hi95"),
             tau_p=[r["tau"] for r in a], tau_f=[r["tau"] for r in w], nk=g(a, "n_keep"))
    w1, w4 = S["windows"]["1"], S["windows"]["4"]
    d["hard"] = dict(kappa=w1["hard_retention"], pb=w1["any"]["no_gap_filter"]["err"],
                     fw=w1["per_ring_weighted"]["no_gap_filter"]["err"])
    for key, tg in (("op", OP), ("op1e5", "1e-05")):
        op = w1["any"][CONF]["targets"][tg]["point"]
        opw = w1["per_ring_weighted"][CONF]["targets"][tg]["point"]
        assert op["tau"] == opw["tau"]
        d[key] = dict(kappa=op["retention"], pb=op["err"], fw=opw["err"], fails=op["fail_count"], n_keep=op["n_keep"])
    d["kp"] = front(d["x"], d["pb"], d["pb_lo"])
    xo = 1 / (eta * d["op"]["kappa"])
    xs = d["x"][d["kp"]]             # the operating point must sit inside the kept front (points within 0.01 on both sides)
    assert (np.abs(xs[xs <= xo] - xo).min() <= 0.01) and (np.abs(xs[xs >= xo] - xo).min() <= 0.01), name
    # Common rows: the front is determined from P_block alone (front + GAP split + the
    # main segment containing the operating point); 1-F is drawn on the same tau rows. The
    # operating-point row (the summary 5e-6 point, located by its unique n_keep) is used
    # only by --report and to locate the main segment; it is not added to the drawn points.
    j = np.where(d["nk"] == d["op"]["n_keep"])[0]
    assert len(j) == 1 and abs(d["pb"][j[0]] - d["op"]["pb"]) < 1e-15 and abs(d["fw"][j[0]] - d["op"]["fw"]) < 1e-15, name
    seg = main_seg(d, d["kp"])
    # Drawn points = the main segment's front rows themselves, matching the caption rule
    # ("below the previous point's Wilson lower bound, in contiguous segments spaced < 0.08").
    kc = np.array(sorted(seg.tolist(), key=lambda i: d["x"][i]))
    assert [d["tau_p"][i] for i in kc] == [d["tau_f"][i] for i in kc]      # both curves share tau rows
    d["kc"], d["op_row"] = kc, int(j[0])
    d["full_hard"] = dict(kappa=w4["hard_retention"], pb=w4["any"]["err"], fw=w4["per_ring_weighted"]["err"],
                          fails=w4["any"]["fail_count"], counts=w4["per_ring_counts"]["point"])
    d["h2"] = S["windows"]["2"]["hard_retention"]
    return d


def front(x, e, lo):
    """Monotone decreasing front: scan by increasing A_T, keep a row when its error rate is
    below the previous kept point's Wilson 95% lower bound; returns kept row indices (A_T
    increasing)."""
    o = np.argsort(x, kind="stable")
    keep = [o[0]]
    for i in o[1:]:
        if e[i] < lo[keep[-1]]:
            keep.append(i)
    return np.array(keep)


def volume_model(d):
    """Space-time volume (qubit*rounds per output magic state), Gidney 2409.17595 Fig. 15
    convention (early discards charged in expectation, divided by the final survival)."""
    eta, h1, h2 = d["eta"], d["hard"]["kappa"], d["h2"]
    return {"v1": sum(n * f for n, f in zip(N1, S1_ROUNDS)) / eta, "v2_route": N2 * (1 + 2 * h1), "v2_hard": N2 * (1 + h1 + h2)}


def v_t(kappa, v2, vm):
    return vm["v1"] / np.asarray(kappa, float) + v2 / (NBLK * np.asarray(kappa, float))


def report(d, vm=None):
    """Numbers quoted in Sec. III B / App. E.3 (|Y> variant: App. E.7) (all printed by this function)."""
    p = lambda *s: print(*s, file=sys.stderr)
    eta, h, op, fh = d["eta"], d["hard"], d["op"], d["full_hard"]
    at = lambda k: 1 / (eta * k)
    p(f"== {d['name']}  eta={eta}  p_init={d['p_init']}  N={d['N']:.0e}")
    p(f"  hard W=1: kappa={h['kappa']:.6f} A_T={at(h['kappa']):.4f} P_block={h['pb']:.4e} 1-F={h['fw']:.4e}")
    kc = d["kc"]
    fwc = d["fw"][kc]
    p(f"  common rows: {len(kc)} (A_T {d['x'][kc].min():.3f}-{d['x'][kc].max():.3f}; P_block=5e-6 row tau={d['tau_p'][d['op_row']]} "
      f"{'plotted' if d['op_row'] in set(kc.tolist()) else 'not plotted (not a front row)'}); "
      f"1-F rises along common rows: {int((np.diff(fwc) > 0).sum())}; P_block rises: {int((np.diff(d['pb'][kc]) > 0).sum())}")
    o5 = d["op1e5"]
    p(f"  P_block=1e-5 target: kappa={o5['kappa']:.6f} A_T={at(o5['kappa']):.4f} P_block={o5['pb']:.4e} 1-F={o5['fw']:.4e} "
      f"fails={o5['fails']:.0f}  P_block ratio hard/target={h['pb'] / o5['pb']:.3f}  A_T ratio={h['kappa'] / o5['kappa']:.4f}")
    p(f"  P_block={OP} shelf: kappa={op['kappa']:.6f} A_T={at(op['kappa']):.4f} P_block={op['pb']:.4e} 1-F={op['fw']:.4e} "
      f"fails={op['fails']:.0f} n_keep={op['n_keep']:.0f}  P_block ratio hard/shelf={h['pb'] / op['pb']:.3f}  A_T ratio={h['kappa'] / op['kappa']:.4f}")
    for t in ("3e-05",):
        q = d["S"]["windows"]["1"]["any"][CONF]["targets"][t]["point"]
        qw = d["S"]["windows"]["1"]["per_ring_weighted"][CONF]["targets"][t]["point"]
        p(f"  P_block={t} target: kappa={q['retention']:.6f} A_T={at(q['retention']):.4f} P_block={q['err']:.4e} 1-F={qw['err']:.4e} n_keep={q['n_keep']:.0f}")
    c = fh["counts"]
    p(f"  full hard W=4: kappa={fh['kappa']:.6f} A_T={at(fh['kappa']):.4f} P_block={fh['pb']:.4e} 1-F={fh['fw']:.4e} "
      f"fails={fh['fails']:.0f} Zbar rings={sum(c['Z'])} other rings={sum(c['X']) + sum(c['Y'])} "
      f"floor-expected Zbar rings={NBLK * d['p_init'] * c['n_keep']:.1f}  shelf/full-hard kappa={op['kappa'] / fh['kappa']:.3f}")
    floor = NBLK * d["p_init"]
    p(f"  floors: p_init={d['p_init']:.4e}  2l*p_init={floor:.4e}  share at the {OP} shelf={floor / op['pb']:.3f}")
    for tgt in (3e-6, 4e-6):
        j = np.where(d["pb"] <= tgt)[0]; j = j[np.argmax(d["kappa"][j])]
        p(f"  P_block<={tgt:.0e}: kappa={d['kappa'][j]:.5f} A_T={d['x'][j]:.4f} P_block={d['pb'][j]:.4e} "
          f"fails={d['pb_n'][j]:.0f} floor share={floor / d['pb'][j]:.3f} 1-F={d['fw'][j]:.4e}")
    p(f"  kappa_h1^(-2/3)={h['kappa'] ** (-2 / 3):.4f}  kappa_h1^(-4/3)={h['kappa'] ** (-4 / 3):.4f}")
    jl = last_point(d)
    if not vm:
        p(f"  op (scan end, last plotted point): kappa={d['kappa'][jl]:.6f} A_T={d['x'][jl]:.4f} "
          f"P_block={d['pb'][jl]:.4e} 1-F={d['fw'][jl]:.4e} floor share={floor / d['pb'][jl]:.3f}")
    if vm:
        p(f"  volume: V1={vm['v1']:.3f} V2_route={vm['v2_route']:.3f} V2_hard={vm['v2_hard']:.3f}")
        p(f"  op (scan end, sole main-text working point): kappa={d['kappa'][jl]:.6f} A_T={d['x'][jl]:.4f} "
          f"P_block={d['pb'][jl]:.4e} 1-F={d['fw'][jl]:.4e} floor share={floor / d['pb'][jl]:.3f} "
          f"n_keep={d['nk'][jl]:.0f} V_T={v_t(d['kappa'][jl], vm['v2_route'], vm):.2f}")
        jn = int(np.argmin(np.where(d["x"] > d["x"][jl], d["x"], np.inf)))   # the scan row right after it
        p(f"  next scan row after it: kappa={d['kappa'][jn]:.6f} A_T={d['x'][jn]:.4f} "
          f"P_block={d['pb'][jn]:.4e} 1-F={d['fw'][jn]:.4e} V_T={v_t(d['kappa'][jn], vm['v2_route'], vm):.2f}")
        p(f"  V_T: hard-only={v_t(h['kappa'], vm['v2_route'], vm):.2f} {OP}-shelf={v_t(op['kappa'], vm['v2_route'], vm):.2f} "
          f"1e-5-target={v_t(o5['kappa'], vm['v2_route'], vm):.2f} "
          f"full-hard={v_t(fh['kappa'], vm['v2_hard'], vm):.2f}")
        for ref, tgt in (("Chen MSC-3 2.1e-6 @994", 2.1e-6), ("Claes 1e-6 @900", 1e-6)):
            j = np.where(d["fw"] <= tgt)[0]; j = j[np.argmax(d["kappa"][j])]
            p(f"  first point with 1-F<={tgt:.1e} ({ref}): kappa={d['kappa'][j]:.5f} P_block={d['pb'][j]:.4e} "
              f"1-F={d['fw'][j]:.4e} V_T={v_t(d['kappa'][j], vm['v2_route'], vm):.2f}")


def floors(ax, d):
    x6, xp = d["cfg"].get("x6", 0.995), d["cfg"].get("xp", 0.005)
    for y, lab, xl in ((d["p_init"], r"$p_{\mathrm{init}}$", xp), (NBLK * d["p_init"], r"$6\,p_{\mathrm{init}}$", x6)):
        ax.axhline(y, color=GREY, lw=0.6, ls=":", zorder=0)
        ax.annotate(lab, (xl, y), xycoords=("axes fraction", "data"), xytext=(0, -1.5), textcoords="offset points",
                    ha="right" if xl > 0.5 else "left", va="top", fontsize=FS, color=GREY)


GAP = 0.08   # front points farther apart than GAP in A_T (a deleted plateau between) break the line and band


def segments(x, k):
    """Split kept points k (A_T increasing) into segments at A_T gaps > GAP."""
    cut = np.where(np.diff(x[k]) > GAP)[0] + 1
    return np.split(k, cut)


def plot_front(ax, d, k, xv, y, lo, hi, color, ls, marker, lw, alpha, band=True):
    for seg in segments(d["x"], k):
        if band:
            ax.fill_between(xv[seg], lo[seg], hi[seg], color=color, alpha=alpha, lw=0)
        ax.plot(xv[seg], y[seg], color=color, lw=lw, ls=ls, marker=marker, ms=2.0, mew=0)


def main_seg(d, k):
    """After splitting kept points k into segments: the one containing the operating-point
    A_T (the main curve)."""
    xo = 1 / (d["eta"] * d["op"]["kappa"])
    seg = [g for g in segments(d["x"], k) if d["x"][g].min() <= xo <= d["x"][g].max()]
    assert len(seg) == 1, (d["name"], xo)
    return seg[0]


def in_zoom(d, k):
    """Front kept points k that fall inside the x-axis range (by increasing A_T)."""
    z = d["cfg"]["zoom"]
    return k[(d["x"][k] >= z[0]) & (d["x"][k] <= z[1])]


def fmt_fw(v, two=False):
    mm, e = f"{v:.2e}".split("e")
    if two:      # narrow panel: fold to two lines
        return rf"$1-F=$" + "\n" + rf"${mm}\times10^{{{int(e)}}}$"
    return rf"$1-F={mm}\times10^{{{int(e)}}}$"


def last_point(d):
    """The largest-A_T row among the common tau rows (the second operating point)."""
    kf = in_zoom(d, d["kc"])
    return int(kf[np.argmax(d["x"][kf])])


def draw_zoom(ax, d):
    """Main panel: front measured points of P_block and 1-F (markers + line + Wilson 95%
    band); the vertical line marks the end of the sweep (the sole operating point)."""
    floors(ax, d)
    kp = kf = in_zoom(d, d["kc"])      # both curves share the same tau rows
    plot_front(ax, d, kp, d["x"], d["pb"], d["pb_lo"], d["pb_hi"], VERM, "--", "s", 0.8, 0.15)
    plot_front(ax, d, kf, d["x"], d["fw"], d["fw_lo"], d["fw_hi"], BLUE, "-", "o", 0.9, 0.18)
    xo = 1 / (d["eta"] * d["op"]["kappa"])
    lab, af = fmt_fw(d["op"]["fw"]), d["cfg"]["ann_fw"]
    # Sole operating point = the end of the sweep (the largest-A_T common row). The narrow
    # appendix panel annotates no values (they live in the text and the caption).
    j = last_point(d)
    ax.axvline(d["x"][j], color=BLACK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.plot([d["x"][j]], [d["pb"][j]], marker="o", ms=5.2, mfc="none", mec=VERM, mew=0.9, zorder=4)
    ax.plot([d["x"][j]], [d["fw"][j]], marker="o", ms=5.2, mfc="none", mec=BLUE, mew=0.9, zorder=4)
    if d["cfg"].get("volume"):         # the narrow appendix panel annotates no values (they would collide); see text and caption
        pbm, pbe = f"{d['pb'][j]:.2e}".split("e")
        ax.annotate(rf"$P_{{\mathrm{{block}}}}={pbm}\times10^{{{int(pbe)}}}$", (d["x"][j], d["pb"][j]), xytext=(-6, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=FS, color=VERM)
        ax.annotate(fmt_fw(d["fw"][j]), (d["x"][j], d["fw"][j]), xytext=(-6, -7.5), textcoords="offset points",   # tucked below the p_init line, not crossing it
                    ha="right", va="top", fontsize=FS, color=BLUE)
    if af is None:       # appendix panel: operating-point values are in the text and caption; only P_block is annotated
        pass
    elif af == "left":     # lower left of the vertical line (the right side is taken by the P_block curve)
        ax.annotate(lab, (xo, d["op"]["fw"]), xytext=(-6, -3), textcoords="offset points",
                    ha="right", va="top", fontsize=FS, color=BLUE)
    else:                # placed away in data coordinates, a thin line pointing back to the operating point
        ax.annotate(lab, (xo, d["op"]["fw"]), xytext=af, textcoords="data", ha="left", va="center",
                    fontsize=FS, color=BLUE, arrowprops=dict(arrowstyle="-", lw=0.5, color=BLUE, shrinkA=1, shrinkB=3))
    (xb, yb, hb), (xf, yf, hf) = d["cfg"]["labels"]
    sep = "\n" if not d["cfg"].get("volume") or d["cfg"].get("wrap") else " "     # narrow panel and wrap: fold the labels
    sep2 = "\n" if d["cfg"].get("wrap") else " "   # wrap: fold the 1-F label to three lines, clear of the operating-point line
    ax.text(xb, yb, rf"block error{sep}rate $P_{{\mathrm{{block}}}}$", transform=ax.transAxes, color=VERM, fontsize=FS,
            ha=hb, va="bottom", linespacing=1.15)
    ax.text(xf, yf, rf"per-state{sep}infidelity{sep2}$1-F$", transform=ax.transAxes, color=BLUE, fontsize=FS, ha=hf,
            va="bottom", linespacing=1.15)
    ax.set_xlim(*d["cfg"]["zoom"])


def kappa_axis(ax, d):
    inv = lambda v: 1 / (d["eta"] * np.maximum(np.asarray(v, float), 1e-9))
    top = ax.secondary_xaxis("top", functions=(inv, inv))
    z = d["cfg"]["zoom"]
    klo, khi = 1 / (d["eta"] * z[1]), 1 / (d["eta"] * z[0])
    step = 0.01 if khi - klo < 0.06 else 0.02 if khi - klo < 0.12 else 0.05
    top.set_xticks(np.arange(np.ceil(klo / step) * step, khi + 1e-12, step).round(2))
    top.set_xlabel(r"retention $\kappa$", labelpad=2)


def style():
    plt.style.use(STYLE)
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 7.5,
                         "axes.spines.right": True, "axes.spines.top": True})   # closed four-side frame


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    print(out.with_suffix(".pdf"))


def main_figure(d):
    """The main-text Fig. 4(a) panel (a single panel; the space-time comparison lives in
    Sec. V / gen_comparison.py)."""
    vm = volume_model(d)
    report(d, vm)
    fig, ax0 = plt.subplots(figsize=(3.375, 2.55), layout="constrained")
    ax0.set_yscale("log")
    ax0.set_ylim(*d["cfg"]["ylim"])
    ax0.set_ylabel("error rate", labelpad=1)
    draw_zoom(ax0, d)
    ax0.set_xlabel(r"cultivation attempts per magic state $A_T = 1/(\eta\kappa)$")
    kappa_axis(ax0, d)
    out = OUTDIR / d["cfg"]["out"]
    save(fig, out)
    plt.close(fig)


def appendix_figure(d):
    """An appendix panel (the |Y> variant): same drawing as the main panel, narrower, no
    value annotations."""
    report(d)
    fig, ax = plt.subplots(figsize=(2.33, 2.35), layout="constrained")
    ax.set_yscale("log")
    ax.set_ylim(*d["cfg"]["ylim"])
    ax.set_ylabel("error rate", labelpad=1)
    draw_zoom(ax, d)
    ax.set_xlabel(r"attempts per magic state $A_T$")
    if d["cfg"]["zoom"][1] - d["cfg"]["zoom"][0] < 0.2:
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.04))
    kappa_axis(ax, d)
    if d["cfg"]["label"]:
        ax.text(-0.25, 1.03, d["cfg"]["label"], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    save(fig, OUTDIR / d["cfg"]["out"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["all", *MODELS])
    ap.add_argument("--report", action="store_true", help="only print the paper-quoted numbers, draw nothing")
    a = ap.parse_args()
    style()
    for name in (MODELS if a.model == "all" else [a.model]):
        d = load(name)
        if a.report:
            report(d, volume_model(d) if d["cfg"].get("volume") else None)
        elif d["cfg"].get("volume"):
            main_figure(d)
        else:
            appendix_figure(d)


if __name__ == "__main__":
    main()
