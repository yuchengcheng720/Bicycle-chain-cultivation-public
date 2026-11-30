"""Round structure and survival fractions of the fault-distance-5 protocol of Sahay et al. (arXiv:2509.05212),
for the gigaquop entry of Table IV.

Input: sample_circuits/fd5_base_new.stim of github.com/kaavyas99/MSC_foldedH (not vendored; pass the path).
The circuit is split at each measurement instruction (a round). For each round prints: index, number of qubits
touched, number of noise instructions, the measurement name, and the fraction of shots reaching it under hard
postselection on the postselected detectors (no 4th coordinate, or coordinate[3] == 1); then the final
hard-postselection survival. NOTE: the qubit numbers it prints are the qubits *touched* per segment,
not the live qubits, so they are not used for the volume. Table IV counts live qubits, obtained with
sahay_live_rounds.py with grouping "1|2|3|4|5|6|7+8|9+10|11|12|13" (the flag measurements M 77 end no round):
live counts 17,17,16,16,49,49,47,47,337,337,337, Vbar = 422.5, V_T = 422.5/0.10104 = 4.18e3.
Usage: python -I sahay_volume_f5.py <fd5_base_new.stim> <shots>
"""
import sys, numpy as np, stim
if len(sys.argv) < 3:
    sys.exit("usage: python -I sahay_volume_f5.py <fd5_base_new.stim> <shots>")
c=stim.Circuit(open(sys.argv[1]).read()).flattened()
seg=0;cur=set();noise=0;info=[];det_seg=[];ps=[]
for inst in c:
    n=inst.name
    if n in ('M','MX','MY','MR','MRX','MPP'):
        for t in inst.targets_copy():
            if t.is_qubit_target: cur.add(t.value)
        info.append((len(cur),noise,n)); seg+=1; cur=set(); noise=0
    elif n=='DETECTOR':
        a=inst.gate_args_copy(); det_seg.append(seg); ps.append(len(a)<4 or a[3]==1.0)
    elif n not in ('TICK','QUBIT_COORDS','SHIFT_COORDS','OBSERVABLE_INCLUDE'):
        if n.startswith(('DEPOL','X_ERROR','Z_ERROR','Y_ERROR','PAULI')): noise+=1
        for t in inst.targets_copy():
            if t.is_qubit_target: cur.add(t.value)
det_seg=np.array(det_seg); ps=np.array(ps)
shots=int(sys.argv[2])
d=c.compile_detector_sampler(seed=1).sample(shots)
alive=np.ones(shots,bool); phi=[]
for k in range(len(info)):
    phi.append(alive.mean())  # fraction reaching segment k (before its detectors are checked)
    m=ps&(det_seg==k+1)
    if m.any(): alive&=~d[:,m].any(1)
for k,(q,nz,n) in enumerate(info): print(k,q,nz,n,round(phi[k],4))
print('final alive (hard ps only)',alive.mean())
