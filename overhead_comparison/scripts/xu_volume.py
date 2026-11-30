"""Xu et al. (arXiv:2510.06159) entry of Table IV: its volume formula and our input-cultivation correction.

Everything is taken from its Sec. S5 ('Code merging', last paragraph) and Table II; no code of it is used.
  N_CSBB = 648            data + ancilla qubits of the merged [[324,6,7]] code, every code cycle
  eta = eta_Z * eta_X = 0.65   per-cycle postselection pass rate of the first tau_X = 2 cycles
  t0 = (1 + eta) / eta^2       expected cycles to pass the first two (restart on any nontrivial syndrome)
  t_m = 5                      cycles on the merged code
  T = (t0 + t_m - 2) / (eta_X^s * eta_Z^s),  eta_X^s * eta_Z^s = 0.94 * 0.89 (soft-information postselection)
  W = N_CSBB * T / 6           qubit*cycles per kept |T> (6 per batch); it rounds T ~ 8 and states W ~ 860
A code cycle is one round of stabilizer extraction, and the ancillas are reset and measured each cycle, so
W is already in our qubit*rounds with live qubits. Not counted by it: the 0th cycle (before the BB code joins;
fewer qubits; left out, in its favor) and the input states, which it takes to be perfect. We charge each
consumed input our Stage-1 price V1 = 76.871 (figures/gen_route1_cost.py --report).
Usage: python -I xu_volume.py
"""
N, ETA, TM, SOFT, BATCH, V1 = 648, 0.65, 5, 0.94 * 0.89, 6, 76.871
t0 = (1 + ETA) / ETA**2
T = (t0 + TM - 2) / SOFT
W_formula, W_published = N * T / BATCH, 860
success = ETA**2 * SOFT
inputs = 1 / success
print(f"t0 = {t0:.3f}  T = {T:.3f}  W(formula) = {W_formula:.1f}  W(published, T~8) = {W_published}")
print(f"overall success = {success:.4f}  inputs per delivered state = {inputs:.3f}  add = {inputs * V1:.1f}")
print(f"V_T = {W_published} + {inputs * V1:.1f} = {W_published + inputs * V1:.1f}  (Table IV: ~1080)")
print("error rate 5e-5 = p_L^Z + p_L^X + p_TL = 1.6e-5 + 2.9e-5 + 8e-6 of its Table II (states in [[324,6,7]])")
