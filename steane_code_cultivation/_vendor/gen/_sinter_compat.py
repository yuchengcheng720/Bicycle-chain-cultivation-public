"""sinter shim (added for this release, not an upstream file): provides only
the sinter.group_by helper, the sole sinter API that gen uses.

Upstream, gen/_chunk/_chunk.py and gen/_layers/_rotation_layer.py do a
top-level `import sinter` and only call `sinter.group_by(items, key=...)`, at
three call sites (two in _chunk.py, one in _rotation_layer.py). Semantics
follow sinter's group_by (the one in sinter/_data bundled with stim 1.x):
build dict[key -> list] in first-occurrence order. With this shim the vendored
code does not depend on sinter; the 6-circuit byte-level baselines in this
module's tests/ directory exercise it.
"""
from typing import Callable, Dict, Iterable, List, TypeVar

TKey = TypeVar("TKey")
TVal = TypeVar("TVal")


def group_by(items: Iterable[TVal], *, key: Callable[[TVal], TKey]) -> Dict[TKey, List[TVal]]:
    result: Dict[TKey, List[TVal]] = {}
    for item in items:
        result.setdefault(key(item), []).append(item)
    return result
