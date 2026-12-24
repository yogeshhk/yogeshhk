"""Mid-circuit measurement and classical feed-forward (dynamic circuits).

Run with the pinned environment (book/environment.yml). Sampled runs use a fixed seed. Every number quoted in
the chapter 'The Nine Ideas in Code' (the measure-then-decide subsection) comes from this script.
"""
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=5)
SHOTS = 4000


def run(qc):
    return sim.run(transpile(qc, sim), shots=SHOTS).result().get_counts()


# ---------------------------------------------------------------- measure a qubit, then let the result steer a gate
q = QuantumRegister(2, "q")
mid = ClassicalRegister(1, "mid")        # the mid-circuit result
out = ClassicalRegister(1, "out")        # the final read-out of the second qubit
qc = QuantumCircuit(q, mid, out)
qc.h(0)
qc.cx(0, 1)                               # Bell pair: the two qubits agree when read
qc.measure(0, mid[0])                     # measure qubit 0 in the middle of the circuit
with qc.if_test((mid, 1)):                # if the result was 1 ...
    qc.x(1)                               # ... flip qubit 1
qc.measure(1, out[0])
counts = run(qc)
print("feed-forward counts (out mid):", dict(sorted(counts.items())))
print("qubit 1 reads 0 in every shot:", all(k.split()[0] == "0" for k in counts))
print("the mid-circuit result is fair:", round(sum(v for k, v in counts.items() if k.split()[1] == "1") / SHOTS, 3))

# ---------------------------------------------------------------- the same job with no classical control: deferred measurement
dq = QuantumCircuit(2, 2)
dq.h(0)
dq.cx(0, 1)
dq.cx(0, 1)                               # a CNOT does what the measured-then-controlled X did, quantumly
dq.measure(0, 0)
dq.measure(1, 1)
counts_d = run(dq)
print("deferred-measurement counts (q1 q0):", dict(sorted(counts_d.items())))
print("qubit 1 reads 0 in every shot:", all(k[0] == "0" for k in counts_d))

# ---------------------------------------------------------------- where a classical control cannot be moved to the end:
# the circuit must decide something with the classical bit that the quantum gate cannot (a branch that stops or repeats).
# Repeat-until-success: apply a gate, measure a flag, and try again if the flag says failure.
rq = QuantumRegister(2, "q")
flag = ClassicalRegister(1, "flag")
rc = QuantumCircuit(rq, flag)
# Two attempts at a probabilistic step: attempt 1 succeeds when the flag reads 0.
rc.ry(2 * np.arcsin(np.sqrt(0.75)), 1)    # flag qubit: reads 1 ("failure") with probability 0.75
rc.measure(1, flag[0])
with rc.if_test((flag, 1)):
    rc.reset(1)                           # clear the flag qubit and try once more
    rc.ry(2 * np.arcsin(np.sqrt(0.75)), 1)
    rc.measure(1, flag[0])
counts_r = sim.run(transpile(rc, sim), shots=SHOTS).result().get_counts()
p_fail_after_two = sum(v for k, v in counts_r.items() if k.split()[0] == "1") / SHOTS
print("repeat once: probability still failing =", round(p_fail_after_two, 3), " exact 0.75^2 =", 0.75 ** 2)
print("so the success probability rises from 0.25 to", round(1 - p_fail_after_two, 3), " exact", 1 - 0.75 ** 2)

# ---------------------------------------------------------------- Break: take out the conditional gate
bq = QuantumRegister(2, "q")
bmid = ClassicalRegister(1, "mid")
bout = ClassicalRegister(1, "out")
bc = QuantumCircuit(bq, bmid, bout)
bc.h(0)
bc.cx(0, 1)
bc.measure(0, bmid[0])
bc.measure(1, bout[0])
print("without the conditional X (out mid):", dict(sorted(run(bc).items())))
