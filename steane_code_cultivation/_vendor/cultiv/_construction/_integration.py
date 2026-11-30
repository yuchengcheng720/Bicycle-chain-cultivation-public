# Adapted from Gidney, Shutty and Jones, Zenodo record 10.5281/zenodo.13777072
# (companion code of arXiv:2409.17595; code/src/cultiv/_construction/
# _integration.py), CC BY 4.0: keeps only make_inject_and_cultivate_circuit and its
# dependency flow_to_extra_coords; the escape/surface/end2end families and
# the direct color_code import have been removed (not used by this project;
# see PROVENANCE.md in the vendored tree).
from typing import Literal

import stim

import gen
from ._cultivation_stage import make_inject_and_cultivate_chunks_d3, \
    make_inject_and_cultivate_chunks_d5
from ._injection_stage import injection_circuit_with_rewritten_injection_rotation


def make_inject_and_cultivate_circuit(
        *,
        dcolor: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
        basis: Literal['X', 'Y'],
) -> stim.Circuit:
    if dcolor == 3:
        inject_chunks = make_inject_and_cultivate_chunks_d3(style=inject_style)
    elif dcolor == 5:
        inject_chunks = make_inject_and_cultivate_chunks_d5(style=inject_style)
    else:
        raise NotImplementedError(f'{dcolor=}')
    layer_circuit = gen.LayerCircuit.from_stim_circuit(gen.compile_chunks_into_circuit(
        inject_chunks,
        add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords,
    ))
    result = layer_circuit.with_locally_optimized_layers().to_stim_circuit()
    if basis == 'X':
        result = injection_circuit_with_rewritten_injection_rotation(result, turns=1)
    elif basis == 'Y':
        pass
    else:
        raise NotImplementedError(f'{basis=}')
    return result


BASIS_COLOR_TO_EXTRA_COORDS = {
    'Xr': (0, 0),
    'Xg': (1, 1),
    'Xb': (2, 2),
    'Zr': (3, 3),
    'Zg': (4, 4),
    'Zb': (5, 5),
    'X_': (0, 6),
    'Z_': (3, 7),
}


def flow_to_extra_coords(flow: gen.Flow) -> list[float]:
    colors = set()
    bases = set()
    for flag in flow.flags:
        if flag.startswith('color='):
            colors.add(flag[len('color='):])
        if flag.startswith('basis='):
            bases.add(flag[len('basis='):])

    assert 'postselect' not in flow.flags
    if 'stage=cultivation' in flow.flags or 'stage=injection' in flow.flags:
        return [-1, -9]
    if len(bases) != 1 or len(colors) > 1:
        raise NotImplementedError(f'{flow=}')

    basis, = bases
    color, = colors or '_'
    coords = list(BASIS_COLOR_TO_EXTRA_COORDS[basis + color])
    return coords
