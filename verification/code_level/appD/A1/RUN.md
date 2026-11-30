# A1 run commands

All commands are single process, run in the foreground, with the working
directory set to this directory. Requirements: Python 3 with `numpy` (all
scripts) and `stim` (`xcheck_stim.py`); the scripts report peak RSS via the
`resource` stdlib module where it exists and report 0.0 otherwise (Windows).

| Command | Captured output | Wall time / peak RSS |
| --- | --- | --- |
| `python enum_switch1.py 1 2 3 4 5 6 7 8 --examples 3` | `run_l1_8.jsonl` | 2.8 s / 63 MB |
| `python enum_switch1.py 5 --wmax 5 --examples 2` | `run_l5_w5.jsonl` | 3.7 s / 163 MB |
| `python structure.py` | `structure.log` | 2.9 s / 61 MB |
| `python xcheck_stim.py 3 150` | `xcheck_stim.log` (first part) | 7.4 s / 33 MB |
| `python xcheck_stim.py 5 150` | `xcheck_stim.log` (appended) | 29.9 s / 33 MB |
| `python xcheck_logical.py` | `xcheck_logical.log` | 0.9 s / 29 MB |
| `python enum_I2.py 5 3 4 6 --wmax 5` | `run_I2.jsonl` | 12.9 s / 313 MB |

The output files are the captured stdout of the commands:

- `run_l1_8.jsonl`, `run_l5_w5.jsonl`, `run_I2.jsonl`: one JSON record per `l`
  command-line argument, followed by a final `peak_RSS_MB` line printed by the
  script.
- `structure.log`, `xcheck_logical.log`: the script's print lines.
- `xcheck_stim.log`: the outputs of the two `xcheck_stim.py` invocations
  (`l=3` then `l=5`), each ending with its own `peak_RSS_MB` line.
