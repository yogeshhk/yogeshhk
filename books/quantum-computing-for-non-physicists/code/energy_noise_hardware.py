"""Energy, Noise and Real Hardware: waiting rotates phase, a recording qubit, phase damping, 3-qubit code.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python energy_noise_hardware.py
"""
import math
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, phase_damping_error

# 1) waiting rotates the relative phase: H, wait (phase omega*t), H, read
for wt in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.p(wt, 0)          # what waiting does
    qc.h(0)
    p = Statevector(qc).probabilities_dict()
    print("wait phase %.3f -> P(0) = %.3f   formula %.3f" % (wt, p.get("0", 0.0), (1 + math.cos(wt)) / 2))

# 2) expectation value of Z from counts
qc = QuantumCircuit(1, 1)
qc.initialize([0.6, 0.8], 0)
qc.measure(0, 0)
counts = AerSimulator(seed_simulator=3).run(qc, shots=10000).result().get_counts()
ez = (counts.get("0", 0) - counts.get("1", 0)) / 10000
print("counts", counts, "<Z> est", ez, "exact", 0.36 - 0.64)

# 3) decoherence as entanglement with a record qubit
sim = AerSimulator(seed_simulator=5)
for leak in (False, True):
    c = QuantumCircuit(2, 1)
    c.h(0)
    if leak:
        c.cx(0, 1)       # environment records the qubit's state
    c.h(0)
    c.measure(0, 0)
    n = sim.run(c, shots=4000).result().get_counts()
    print("record" if leak else "isolated", n)

# 4) phase damping noise model
for lam in (0.0, 0.1, 0.3):
    nm = NoiseModel()
    if lam > 0:
        nm.add_all_qubit_quantum_error(phase_damping_error(lam), ["id"])
    sim = AerSimulator(noise_model=nm, seed_simulator=9)
    row = []
    for k in (0, 2, 4, 8, 16):
        c = QuantumCircuit(1, 1)
        c.h(0)
        for _ in range(k):
            c.id(0)
        c.h(0)
        c.measure(0, 0)
        n = sim.run(c, shots=8000, basis_gates=["h", "id", "p"]).result().get_counts()
        row.append(round(n.get("0", 0) / 8000, 3))
    print("lambda", lam, row, "theory", [round((1 + (1 - lam) ** (k / 2)) / 2, 3) for k in (0, 2, 4, 8, 16)])

# 5) three-qubit bit-flip code: syndrome without learning alpha, beta
alpha, beta = 0.6, 0.8
enc = QuantumCircuit(3)
enc.initialize([alpha, beta], 0)
enc.cx(0, 1)
enc.cx(0, 2)
logical = Statevector(enc)
print("encoded", np.round(logical.data, 3))
z01 = SparsePauliOp("IZZ")   # Z on qubits 0 and 1 (Qiskit order, qubit 0 rightmost)
z12 = SparsePauliOp("ZZI")   # Z on qubits 1 and 2
for err in (None, 0, 1, 2):
    c = enc.copy()
    if err is not None:
        c.x(err)
    sv = Statevector(c)
    s = (round(sv.expectation_value(z01).real), round(sv.expectation_value(z12).real))
    print("error on", err, "syndrome", s)
    # recovery by syndrome table
    fix = {(1, 1): None, (-1, 1): 0, (-1, -1): 1, (1, -1): 2}[s]
    if fix is not None:
        c.x(fix)
    print("   fidelity after fix", round(abs(np.vdot(logical.data, Statevector(c).data)) ** 2, 6))
