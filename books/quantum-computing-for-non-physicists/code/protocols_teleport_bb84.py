"""Protocols: teleportation with feed-forward, superdense coding, BB84 with and without Eve.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python protocols_teleport_bb84.py
"""
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, state_fidelity, partial_trace, DensityMatrix, Pauli
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=11)

# ---- teleportation with measurement and classical feed-forward
theta, phi = 1.1, 0.7
psi = Statevector(QuantumCircuit(1))
prep = QuantumCircuit(1)
prep.ry(theta, 0); prep.rz(phi, 0)
target = Statevector(prep)

q = QuantumRegister(3, "q")
c0 = ClassicalRegister(1, "m0")
c1 = ClassicalRegister(1, "m1")
qc = QuantumCircuit(q, c0, c1)
qc.ry(theta, 0); qc.rz(phi, 0)          # unknown state on qubit 0
qc.h(1); qc.cx(1, 2)                    # shared Bell pair on qubits 1,2
qc.cx(0, 1); qc.h(0)                    # Bell measurement of qubits 0,1
qc.measure(0, c0); qc.measure(1, c1)
with qc.if_test((c1, 1)):
    qc.x(2)
with qc.if_test((c0, 1)):
    qc.z(2)
qc.save_statevector()
res = sim.run(transpile(qc, sim), shots=1).result()
sv = res.get_statevector()
rho2 = partial_trace(sv, [0, 1])
print("teleport fidelity:", round(state_fidelity(rho2, target), 6))
# many shots: always one
fids = []
for s in range(20):
    r = AerSimulator(seed_simulator=s).run(transpile(qc, sim), shots=1).result()
    fids.append(state_fidelity(partial_trace(r.get_statevector(), [0, 1]), target))
print("min fidelity over 20 runs", round(min(fids), 6))

# without corrections
qc2 = QuantumCircuit(q, c0, c1)
qc2.ry(theta, 0); qc2.rz(phi, 0)
qc2.h(1); qc2.cx(1, 2)
qc2.cx(0, 1); qc2.h(0)
qc2.measure(0, c0); qc2.measure(1, c1)
qc2.save_statevector()
f2 = []
for s in range(40):
    r = AerSimulator(seed_simulator=s).run(transpile(qc2, sim), shots=1).result()
    f2.append(state_fidelity(partial_trace(r.get_statevector(), [0, 1]), target))
print("no-correction mean fidelity", round(float(np.mean(f2)), 3), "min", round(min(f2), 3))

# which of the four versions of the state Bob holds, for each pair of Alice's bits
candidates = {"psi": target,
              "Z psi": target.evolve(Pauli("Z")),
              "X psi": target.evolve(Pauli("X")),
              "XZ psi": target.evolve(Pauli("Z")).evolve(Pauli("X"))}
seen = {}
for s in range(12):
    r = AerSimulator(seed_simulator=s).run(transpile(qc2, sim), shots=1).result()
    bits = list(r.get_counts())[0]          # printed as 'm1 m0'
    bob = partial_trace(r.get_statevector(), [0, 1])
    seen[bits] = [name for name, st in candidates.items() if state_fidelity(bob, st) > 0.999]
for bits in sorted(seen):
    print("m1 m0 =", bits, " Bob holds", seen[bits])

# ---- superdense coding
for bits in ("00", "01", "10", "11"):
    c = QuantumCircuit(2, 2)
    c.h(0); c.cx(0, 1)                   # shared pair: qubit 0 is Alice's, qubit 1 is Bob's
    if bits[1] == "1": c.x(0)            # Alice applies X for low bit
    if bits[0] == "1": c.z(0)            # Z for high bit
    c.cx(0, 1); c.h(0)                   # Bob's Bell measurement
    c.measure([0, 1], [0, 1])
    out = sim.run(c, shots=100).result().get_counts()
    print("send", bits, "->", out)

# ---- BB84 in plain Python following the quantum rules
rng = np.random.default_rng(3)
def bb84(n, eve, one_basis=False):
    """eve is the fraction of qubits Eve intercepts; one_basis makes her use the standard basis only."""
    a_bits = rng.integers(0, 2, n)
    a_bases = rng.integers(0, 2, n)          # 0 = standard basis, 1 = Hadamard basis
    states_bit = a_bits.copy()
    states_basis = a_bases.copy()
    caught = rng.random(n) < eve             # which qubits Eve intercepts
    e_bases = np.zeros(n, dtype=int) if one_basis else rng.integers(0, 2, n)
    e_bits = np.where(e_bases == states_basis, states_bit, rng.integers(0, 2, n))
    states_bit = np.where(caught, e_bits, states_bit)        # Eve resends what she measured
    states_basis = np.where(caught, e_bases, states_basis)
    b_bases = rng.integers(0, 2, n)
    b_bits = np.where(b_bases == states_basis, states_bit, rng.integers(0, 2, n))
    keep = a_bases == b_bases
    errs = (a_bits[keep] != b_bits[keep]).mean()
    return keep.sum(), errs
for label, eve, one in (("no Eve", 0.0, False), ("half intercepted", 0.5, False),
                        ("full interception", 1.0, False), ("full, one basis only", 1.0, True)):
    k, e = bb84(20000, eve, one)
    print(label, "sifted", k, "error rate", round(float(e), 3))
