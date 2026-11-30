"""Route-2 (gigaquop, l = 5, T blocks) error-rate figure: error rates against the mean
cultivation attempts per magic state A_T = 1/(eta*kappa) — the Fig. 4(b) panel.

Data: the curated package of the route-2 GPU production campaign (5e10 shots exact T),
shipped as data/route2/ (--data overrides the directory). Circuit: 2l = 10 encoded input
blocks, each carrying the stage-1 output as a logical Zbar error with probability p_init
(stage 1 itself is not simulated in the campaign) -> BC(5,7) -> global double check
(CATM3_Z) -> BC(5,13); p = 1e-3 uniform depolarizing; hard postselection = layers <= 3
(193 detectors); soft confidence g_eff_aug (c = 2.4); iteration cap 1e4, fp32.
Curves are computed directly from the package's sufficient statistics (the same conventions
as its verify_curated.py; the script asserts the anchors of tau_final_v2_tables.json):
  the hist_g_eff_aug histograms of stats/{m0r,m1n}_sufficient.npz (tau grid = cell edges,
  [-48, 96] step 1/64, cell k lower edge tau = -48 + (k-1)/64, cell 0 = -inf) plus all
  23,130 retained hard-sample rows (rows_g_eff_aug, rows_fail_prob_rings) of
  stats/{m0r,m1n}_retained_rows.npz.
  n_keep(tau) = histogram suffix sum (over all accepted shots), kappa = n_keep/N, N = 5e10;
  P_block = unweighted failed-shot count / n_keep (each retained row counts 1; the same
  meaning as route 1's metric "any");
  1-F = sum_shot sum_r q_r / (2l * n_keep) (exact per-ring conditional failure
  probabilities q_r: Zbar residual 1, Xbar/Ybar residual 1/2; the same meaning as route 1's
  per_ring_weighted);
  Wilson 95%: P_block from (integer count, n_keep); 1-F from (sum_r q_r / 2l, n_keep) (the
  same method as switching settle's per_ring_weighted).
Operating point (pooled unweighted count K = 10, the end of the sweep): the highest cell
still leaving >= K failed shots (the campaign's own definition,
tau_final_v2_tables.json curves.pooled.unweighted_crossings["10"]).
Plotted points = count crossings: for every K (from the cell-1 count down to K_END = 10),
the highest cell that still leaves >= K failed shots (the same definition as the operating
point); thinned from the operating point outward to a minimum A_T spacing of MIN_DX; 1-F is
drawn on the same tau rows. Along these points both P_block and 1-F decrease strictly
monotonically (--report prints the check). Cell 0 (the -inf row) holds every
non-converged shot, among them the 5,456 non-converged retained rows (rejected at every threshold); its P_block 8.30e-6 is only printed by --report, not drawn.
The p_init floor lines are not drawn (route 2 has an extra double-check round, so the input
error is not a lower bound, unlike the megaquop route; p_init only enters --report).
eta and p_init come from the stage-1 formal batch summary
data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/summary.json
(keep_rate_raw 0.6751101347, kept_err 3.356e-7).
The space-time volume V_T is computed by route2_volume.py (Table IV), not here.
Usage: python figures/gen_route2_cost.py [--data DIR] [--report]
Output: figures/out/route2_cost.{pdf,svg,png}.
"""
import argparse, json, sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data/route2"
ST1 = ROOT / "data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019"
STYLE = HERE / "paper.mplstyle"
OUTDIR = HERE / "out"
NRING = 10               # 2l, l = 5
N_SHOTS = 50_000_000_000
K_OP = 10                # operating point: unweighted count K = 10 = end of sweep
K_END = 10               # last plotted point: the K = 10 crossing (curve end)
LABEL_K = (352, 200, 100, 50, 25, 10)   # points whose failure counts are labelled on the P_block curve; always plotted
LO, STEP, NB = -48.0, 1 / 64, 9218
Z95 = 1.959963984540054
MIN_DX = 0.003           # plotted-point thinning: minimum A_T spacing (all 300+ crossings would merge into a line at column width)
ZOOM = (26.585, 27.36)
YLIM = (1e-10, 3e-7)   # after the K = 10 operating point the curve reaches 1e-10; leave room for the 1-F annotation
BLUE, VERM, GREY, BLACK = "#0072B2", "#D55E00", "#7F7F7F", "#000000"
FS = 7.2


def hist_bins(values):
    """Confidence -> histogram cell index (character-for-character the same method as
    verify_curated.py's hist_bins, including the +/-1 floating-point cell-edge fix)."""
    n_in = NB - 2
    c = np.asarray(values, dtype=np.float64).ravel()
    out = np.zeros(c.shape, np.int64)
    fin = np.isfinite(c)
    cf = c[fin]
    t = np.clip(np.floor((cf - LO) / STEP), -1.0, float(n_in)).astype(np.int64)
    t = np.where((t >= 0) & (cf < LO + t * STEP), t - 1, t)
    t = np.where((t < n_in) & (cf >= LO + (t + 1) * STEP), t + 1, t)
    out[fin] = np.clip(t + 1, 0, n_in + 1)
    return out


def wilson(s, n):
    s, n = np.asarray(s, float), np.asarray(n, float)
    p = s / n
    z2 = Z95 * Z95
    den = 1.0 + z2 / n
    ctr = (p + z2 / (2 * n)) / den
    half = (Z95 / den) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return np.maximum(0.0, ctr - half), np.minimum(1.0, ctr + half)


def load(data):
    s1 = json.load(open(ST1 / "summary.json"))
    eta, p_init = s1["keep_rate_raw"], s1["kept_err"]
    hist, ca, rg, conv = 0, [], [], []
    n_acc = n_shots = 0
    for m in ("m0r", "m1n"):
        s = np.load(data / "stats" / f"{m}_sufficient.npz", allow_pickle=False)
        r = np.load(data / "stats" / f"{m}_retained_rows.npz", allow_pickle=False)
        assert int(s["hist_g_eff_aug"].sum()) == int(s["n_accepted"])
        hist = hist + s["hist_g_eff_aug"].astype(np.int64)
        n_acc += int(s["n_accepted"]); n_shots += int(s["n_shots"])
        ca.append(np.asarray(r["rows_g_eff_aug"], np.float64))
        rg.append(np.asarray(r["rows_fail_prob_rings"], np.float64))
        conv.append(np.asarray(r["rows_converged"], bool))
    assert n_shots == N_SHOTS and len(hist) == NB
    ca, rg, conv = np.concatenate(ca), np.concatenate(rg), np.concatenate(conv)
    assert len(ca) == 23130 and (rg.max(axis=1) > 0).all()
    b = hist_bins(ca)
    suf = lambda a: a[::-1].cumsum()[::-1]
    nk = suf(hist)
    cnt = suf(np.bincount(b, minlength=NB))
    ring = suf(np.bincount(b, weights=rg.sum(axis=1), minlength=NB)) / NRING    # sum_shot (sum_r q_r / 2l)
    tau = np.r_[-np.inf, LO + np.arange(NB - 1) * STEP]
    kappa = nk / N_SHOTS
    d = dict(eta=eta, p_init=p_init, n_acc=n_acc, tau=tau, nk=nk, cnt=cnt, kappa=kappa, x=1 / (eta * kappa),
             pb=cnt / nk, fw=ring / nk, n_bin0=int((b == 0).sum()), n_bin0_nonconv=int(((b == 0) & ~conv).sum()),
             n_nonconv=int((~conv).sum()), cell=b, n_rings=(rg > 0).sum(axis=1))
    d["pb_lo"], d["pb_hi"] = wilson(cnt, nk)
    d["fw_lo"], d["fw_hi"] = wilson(ring, nk)
    # Operating point: the highest cell with count suffix >= K; checked bitwise against the campaign's official table
    d["op"] = int(np.flatnonzero(cnt >= K_OP)[-1])
    t = json.load(open(data / "tau/tau_final_v2_tables.json"))
    ref = t["curves"]["pooled"]["unweighted_crossings"][str(K_OP)]
    j = d["op"]
    assert ref["bin"] == j and ref["n_keep"] == int(nk[j]) and ref["cnt"] == int(cnt[j]) and ref["P_block"] == cnt[j] / nk[j], ref
    assert abs(ref["wilson95"][0] - d["pb_lo"][j]) < 1e-20 and abs(ref["wilson95"][1] - d["pb_hi"][j]) < 1e-20
    # Plotted points: count crossings K = cnt[1] .. K_END (cells >= 1; cell 0 = the -inf row of non-converged etc., see the header), thinned from the operating point outward by MIN_DX
    ks = sorted({int(np.flatnonzero(cnt >= K)[-1]) for K in range(K_END, int(cnt[1]) + 1)}, key=lambda i: d["x"][i])
    def thin(seq):                       # seq starts at the operating point and goes outward; keep points spaced by |Delta A_T| >= MIN_DX
        out = [seq[0]]
        for i in seq[1:]:
            if abs(d["x"][i] - d["x"][out[-1]]) >= MIN_DX:
                out.append(i)
        return out
    assert j in ks and ks[-1] == int(np.flatnonzero(cnt >= K_END)[-1])
    p = ks.index(j)
    left, right = thin(ks[p::-1]), thin(ks[p:])
    if right[-1] != ks[-1]: right[-1] = ks[-1]     # the K_END end point is always plotted (replacing the last thinned point)
    keep = left[::-1] + right[1:]
    d["lab"] = {K: int(np.flatnonzero(cnt >= K)[-1]) for K in LABEL_K if K <= int(cnt[1])}
    keep = sorted(set(keep) | set(d["lab"].values()), key=lambda i: d["x"][i])
    d["n_cross"] = len(ks)
    d["kc"] = np.array(keep)
    return d


def ks_end(d):
    return int(np.flatnonzero(d["cnt"] >= K_END)[-1])


def report(d):
    p = lambda *s: print(*s, file=sys.stderr)
    j, eta = d["op"], d["eta"]
    row = lambda name, i: p(
        f"  {name}: bin={i} tau={d['tau'][i]:.6g} n_keep={int(d['nk'][i])} kappa={d['kappa'][i]:.6f} "
        f"A_T={d['x'][i]:.4f} cnt={int(d['cnt'][i])} P_block={d['pb'][i]:.4e} [{d['pb_lo'][i]:.3e}, {d['pb_hi'][i]:.3e}] "
        f"1-F={d['fw'][i]:.4e} [{d['fw_lo'][i]:.3e}, {d['fw_hi'][i]:.3e}]")
    p(f"== route2 T l=5 5e10  eta={eta}  p_init={d['p_init']:.4e}  accepted={d['n_acc']}  hard kappa={d['n_acc'] / N_SHOTS:.8f}")
    p(f"  bin0 (tau=-inf/<-48) hard rows={d['n_bin0']} (non-converged {d['n_bin0_nonconv']} of {d['n_nonconv']})")
    row("no filter (bin0, incl. non-converged)", 0)
    row("hard only, non-converged rejected (bin1, tau=-48)", 1)
    for K in (100, 50, 30, 25, 20, 15, 10):
        row(f"K={K}" + ("  <== working point" if K == K_OP else ""), int(np.flatnonzero(d["cnt"] >= K)[-1]))
    kc = d["kc"]
    p(f"  plotted rows: {len(kc)} of {d['n_cross']} count crossings K={K_END}..{int(d['cnt'][1])} (A_T {d['x'][kc].min():.3f}-{d['x'][kc].max():.3f}, "
      f"op plotted: {j in set(kc.tolist())}, last = K_END: {kc[-1] == ks_end(d)}); rises along plotted rows: P_block {int((np.diff(d['pb'][kc]) > 0).sum())}, "
      f"1-F {int((np.diff(d['fw'][kc]) > 0).sum())}")
    p(f"  output vs input: 1-F(op)/p_init = {d['fw'][j] / d['p_init']:.3e}")
    nr = lambda sel: np.bincount(d["n_rings"][sel], minlength=NRING + 1)[1:].tolist()
    p(f"  failed rings per failed shot (counts for 1..{NRING} rings): hard only {nr(d['cell'] >= 0)}; "
      f"at the working point {nr(d['cell'] >= j)}")


def style():
    plt.style.use(STYLE)
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 7.5,
                         "axes.spines.right": True, "axes.spines.top": True})


def sci(v):
    mm, e = f"{v:.2e}".split("e")
    return rf"{mm}\times10^{{{int(e)}}}"


def draw(ax, d):
    k = d["kc"]
    k = k[(d["x"][k] >= ZOOM[0]) & (d["x"][k] <= ZOOM[1])]
    for y, lo, hi, c, ls, mk, lw, al in ((d["pb"], d["pb_lo"], d["pb_hi"], VERM, "--", "s", 0.8, 0.15),
                                         (d["fw"], d["fw_lo"], d["fw_hi"], BLUE, "-", "o", 0.9, 0.18)):
        ax.fill_between(d["x"][k], lo[k], hi[k], color=c, alpha=al, lw=0)
        ax.plot(d["x"][k], y[k], color=c, lw=lw, ls=ls, marker=mk, ms=2.0, mew=0)
    j = d["op"]
    ax.axvline(d["x"][j], color=BLACK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    for y, c in ((d["pb"], VERM), (d["fw"], BLUE)):
        ax.plot([d["x"][j]], [y[j]], marker="o", ms=5.2, mfc="none", mec=c, mew=0.9, zorder=4)
    ax.annotate(rf"$P_{{\mathrm{{block}}}}={sci(d['pb'][j])}$", (d["x"][j], d["pb"][j]), xytext=(-6, 16),
                textcoords="offset points", ha="right", va="bottom", fontsize=FS, color=VERM)
    ax.annotate(rf"$1-F={sci(d['fw'][j])}$", (d["x"][j], d["fw"][j]), xytext=(-6, -12),
                textcoords="offset points", ha="right", va="top", fontsize=FS, color=BLUE)
    ax.text(0.90, 0.72, "block error\nrate $P_{\\mathrm{block}}$", transform=ax.transAxes, color=VERM, fontsize=FS,
            ha="right", va="bottom", linespacing=1.15)
    ax.text(0.03, 0.04, "per-state\ninfidelity $1-F$", transform=ax.transAxes, color=BLUE, fontsize=FS,
            ha="left", va="bottom", linespacing=1.15)
    for K, i in d["lab"].items():          # failure counts (unweighted) in black by the orange points, upper right (the curve falls to the right); the end point is labelled straight above
        end = i == d["kc"][-1]
        ax.annotate(str(int(d["cnt"][i])), (d["x"][i], d["pb"][i]), xytext=(-4, 4) if end else (3, 3),
                    textcoords="offset points", ha="right" if end else "left", va="bottom", fontsize=FS - 1.2, color=BLACK)
    ax.set_xlim(*ZOOM)


def kappa_axis(ax, d):
    inv = lambda v: 1 / (d["eta"] * np.maximum(np.asarray(v, float), 1e-9))
    top = ax.secondary_xaxis("top", functions=(inv, inv))
    top.set_xticks([0.0545, 0.0550, 0.0555])
    top.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.4f"))
    top.set_xlabel(r"retention $\kappa$", labelpad=2)


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    print(out.with_suffix(".pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--report", action="store_true", help="only print the readings, draw nothing")
    a = ap.parse_args()
    with np.errstate(divide="ignore", invalid="ignore"):     # empty cells at the top of the tau grid have n_keep = 0
        d = load(a.data)
    report(d)
    if a.report:
        return
    style()
    fig, ax = plt.subplots(figsize=(3.375, 2.55), layout="constrained")
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.set_ylabel("error rate", labelpad=1)
    draw(ax, d)
    ax.set_xlabel(r"cultivation attempts per magic state $A_T = 1/(\eta\kappa)$")
    kappa_axis(ax, d)
    save(fig, OUTDIR / "route2_cost")
    plt.close(fig)


if __name__ == "__main__":
    main()
