"""Many Qubits and Entanglement: memory table, Bell pair, CHSH value, no-signaling.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python many_qubits_chsh.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

# memory table for a full state vector, 16 bytes per complex amplitude
for n in (10, 20, 30, 40, 50):
    b = 2**n * 16
    # decimal units, as in the book's table: 30 qubits is about 17 GB, not 16 GiB
    print(n, "qubits:", 2**n, "amplitudes,", round(b / 1e9, 1), "GB", round(b / 1e12, 3), "TB")
print("2^300 =", 2**300, "vs atoms ~1e80:", 2**300 > 10**80)

# 1) three-qubit uniform superposition
qc = QuantumCircuit(3)
qc.h([0, 1, 2])
sv = Statevector(qc)
print(np.round(sv.data, 3))
print(sv.probabilities_dict())

# 2) X on qubit 1 prints '10' in Qiskit order
qc = QuantumCircuit(2)
qc.x(1)
print(Statevector(qc).probabilities_dict())

# 3) Bell pair
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
print(np.round(Statevector(qc).data, 3))
m = qc.copy()
m.measure_all()
print(AerSimulator(seed_simulator=7).run(m, shots=1000).result().get_counts())

# 4) CHSH on the Bell pair
import math
sim = AerSimulator(seed_simulator=11)


def corr(theta_a, theta_b, shots=20000):
    c = QuantumCircuit(2, 2)
    c.h(0)
    c.cx(0, 1)
    c.ry(-theta_a, 0)
    c.ry(-theta_b, 1)
    c.measure([0, 1], [0, 1])
    counts = sim.run(c, shots=shots).result().get_counts()
    same = counts.get("00", 0) + counts.get("11", 0)
    diff = counts.get("01", 0) + counts.get("10", 0)
    return (same - diff) / shots


a0, a1 = 0.0, math.pi / 2
b0, b1 = math.pi / 4, -math.pi / 4
S = corr(a0, b0) + corr(a0, b1) + corr(a1, b0) - corr(a1, b1)
print("CHSH S =", round(S, 3), "ideal", round(2 * math.sqrt(2), 3))

# 5) no-signaling: Alice's own statistics for several Bob angles
for tb in (0.0, math.pi / 3, math.pi / 2):
    c = QuantumCircuit(2, 1)
    c.h(0)
    c.cx(0, 1)
    c.ry(-tb, 1)
    c.measure(0, 0)
    counts = sim.run(c, shots=10000).result().get_counts()
    print("Bob angle", round(tb, 2), "Alice counts", counts)

# 6) brute force classical bound: all deterministic plans
best = 0
for A0 in (1, -1):
    for A1 in (1, -1):
        for B0 in (1, -1):
            for B1 in (1, -1):
                s = A0 * B0 + A0 * B1 + A1 * B0 - A1 * B1
                best = max(best, abs(s))
print("best deterministic plan S =", best)
