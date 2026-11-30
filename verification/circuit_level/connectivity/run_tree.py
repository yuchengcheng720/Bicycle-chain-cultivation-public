"""Run one of the switching/checks scripts in a process whose cat-state trees are patched by
geo_tree.apply_spec (the switching package itself is not modified).

    python -I -B run_tree.py <spec, see geo_tree.apply_spec> <script path> [script arguments ...]

spec ref = no patch (reproduces the reference md5s and gates).
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
mode, script = sys.argv[1], sys.argv[2]
import geo_tree  # noqa: E402

geo_tree.apply_spec(mode)
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
