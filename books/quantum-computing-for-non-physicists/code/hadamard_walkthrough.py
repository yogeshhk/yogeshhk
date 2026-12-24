"""The Hadamard gate walkthrough: counts, the size of the wobble, the invariant checks,
the gate that does not undo itself, and the hand-built matrix that forgets the 1/sqrt(2).

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python hadamard_walkthrough.py

Result labels: "shots" for sampled counts on AerSimulator (ideal), "exact" for the state-vector
and matrix checks. Nothing here ran on a device.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=11)

# 1. one gate, then 1000 measurements (shots)
qc = QuantumCircuit(1)
qc.h(0)
qc.measure_all()
print(sim.run(qc, shots=1000).result().get_counts())

# 2. how big is the wobble? 200 seeded runs of 1000 shots each (shots)
zeros = []
for s in range(200):
    c = AerSimulator(seed_simulator=s).run(qc, shots=1000).result().get_counts()
    zeros.append(c.get("0", 0))
print("0 over 200 runs: min", min(zeros), "max", max(zeros),
      "std %.1f" % np.std(zeros), "; exactly 500 in", zeros.count(500), "runs")

# 3. the invariant, and the test that the gate is the Hadamard gate (exact)
circ = QuantumCircuit(1)
circ.h(0)
state = Statevector(circ)
assert np.isclose(np.linalg.norm(state.data), 1.0)            # the output is normalized
H = Operator(circ).data
assert np.allclose(H.conj().T @ H, np.eye(2))                 # unitary: every gate must satisfy this
assert np.allclose(H, np.array([[1, 1], [1, -1]]) / np.sqrt(2))  # and this is the Hadamard gate
assert np.allclose(H @ H, np.eye(2))                          # special to H: it undoes itself
print("all four checks pass")

# 4. H then H: back to 0 every time (shots); sqrt(X) twice is X, not the identity
for name in ("h", "sx"):
    twice = QuantumCircuit(1)
    getattr(twice, name)(0)
    getattr(twice, name)(0)
    twice.measure_all()
    print(name, "twice:", sim.run(twice, shots=1000).result().get_counts())

# 5. a hand-built "Hadamard" without the 1/sqrt(2) breaks normalization (exact)
bad = np.array([[1, 1], [1, -1]])
out = bad @ np.array([1, 0])
print("output", out, " norm %.3f" % np.linalg.norm(out),
      " squares sum to", np.sum(np.abs(out) ** 2))
