"""Gidney 2409.17595 end-to-end volume (cultiv._stats_util.compute_expected_injection_growth_volume, repo 871e68f)
recomputed with live qubits (reset adds, M/MX/MPP removes; a layer counts the qubits live while its gates run),
same layers and same DEM-based survival.  Prints his own value as a check.
Usage: python -I gidney_live_volume.py <gidney_repo>/src [r_end]   (r_end defaults to 1, as in his volume circuit;
       his error and discard statistics come from circuits with r_end = 5, metadata r2 = 5; repo github.com/Strilanc/magic-state-cultivation @ 871e68f, not vendored)
Expected: d1=3 his 1819.275, live 1482.222 (x0.81473; Table IV 8071 -> 6575);
          d1=5 his 645.079,  live 520.900  (x0.80750; Table IV 127164 -> 102685)."""
import collections
import sys

if len(sys.argv) < 2:
    sys.exit("usage: python -I gidney_live_volume.py <gidney_repo>/src [r_end]")
sys.path.append(sys.argv[1])
# pygltflib (3D viz) and chromobius (decoder) are not installed and not needed for circuit construction or the
# DEM-based volume; stub them so the package imports.
import types  # noqa: E402


class _Dummy:
    def __init__(self, *a, **k):
        pass


def _stub(name):
    m = types.ModuleType(name)
    m.__getattr__ = lambda attr: _Dummy
    sys.modules[name] = m


for _n in ('pygltflib', 'chromobius'):
    try:
        __import__(_n)
    except ImportError:
        _stub(_n)
import cultiv  # noqa: E402
import gen  # noqa: E402


def both(circuit):
    det_times, postselected = {}, set()
    coords = circuit.get_detector_coordinates()
    saw = False
    L = 0
    cum = collections.defaultdict(set)
    live = {}
    act = set()
    for inst in circuit.flattened():
        n = inst.name
        if n in ['RX', 'MX', 'R', 'M', 'RY', 'MPP']:
            saw = True
            qs = [t.qubit_value for t in inst.targets_copy() if t.is_qubit_target]
            cum[L].update(qs)
            if n in ('R', 'RX', 'RY'):
                act.update(qs)
            else:
                act.difference_update(qs)
        elif n in ['CZ', 'CX', 'S', 'H', 'S_DAG']:
            if saw:
                L += 1
                saw = False
                live[L] = set(act)
            qs = [t.qubit_value for t in inst.targets_copy() if t.is_qubit_target]
            cum[L].update(qs)
            live.setdefault(L, set(act))
            live[L] |= set(qs)
        elif n in ['TICK', 'QUBIT_COORDS', 'X_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2', 'Z_ERROR', 'OBSERVABLE_INCLUDE']:
            pass
        elif n == 'DETECTOR':
            d = len(det_times)
            det_times[d] = L
            if len(coords[d]) < 4 or coords[d][-1] == -9:
                postselected.add(d)
        else:
            raise NotImplementedError(n)
    for l in sorted(cum):
        cum[l] |= cum[l - 1]
    passes = collections.defaultdict(lambda: 1)
    for inst in circuit.detector_error_model().flattened():
        if inst.type == 'error':
            lay = min((det_times[t.val] for t in inst.targets_copy()
                       if t.is_relative_detector_id() and t.val in postselected), default=None)
            if lay is not None:
                passes[lay] *= 1 - inst.args_copy()[0]
    cg = cl = 0
    s = 1
    rows = []
    for l in range(1, L + 1):
        s *= passes[l]
        cg += s * len(cum[l])
        cl += s * len(live.get(l, ()))
        rows.append((l, len(cum[l]), len(live.get(l, ())), round(s, 4)))
    return cg, cl, rows


R_END = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for d1, rg in ((3, 3), (5, 5)):   # as in tools/write_historical_data_csv.py (r_growing = d1, r_end = 1 for volume)
    c = cultiv.make_end2end_cultivation_circuit(dcolor=d1, dsurface=15, basis='Y', r_growing=rg, r_end=R_END,
                                                inject_style='unitary')
    c = gen.NoiseModel.uniform_depolarizing(1e-3).noisy_circuit_skipping_mpp_boundaries(c)
    his = cultiv.compute_expected_injection_growth_volume(c, discard_rate=0)
    cg, cl, rows = both(c)
    print(f"r_end={R_END} d1={d1}: his {his:.3f}  cumulative(rebuilt) {cg:.3f}  live {cl:.3f}  ratio live/cum {cl / cg:.5f}"
          f"  layers {len(rows)}  qubits {c.num_qubits}")
    print("   (layer, N_cum, N_live, survival):", rows)
