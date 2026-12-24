"""Tensor products: Qiskit-order kron, the factoring test, partial trace, Bell vs classical mixture.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python tensor_products_entanglement.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, DensityMatrix, partial_trace

I = np.eye(2, dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
plus = (ket0 + ket1) / np.sqrt(2)

# Qiskit order: |q1 q0> = kron(q1, q0)
print("kron(ket1, ket0) = |10> (q1=1,q0=0):", np.kron(ket1, ket0))
# H on qubit 0 = kron(I, H)
qc = QuantumCircuit(2)
qc.h(0)
print("I (x) H matches H on qubit 0:", np.allclose(Operator(qc).data, np.kron(I, H)))
qc = QuantumCircuit(2)
qc.h(1)
print("H (x) I matches H on qubit 1:", np.allclose(Operator(qc).data, np.kron(H, I)))
# CNOT control q0 target q1
CNOT01 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
qc = QuantumCircuit(2)
qc.cx(0, 1)
print("CNOT control 0 target 1 matrix ok:", np.allclose(Operator(qc).data, CNOT01))

# Bell state
bell = CNOT01 @ np.kron(I, H) @ np.kron(ket0, ket0)
print("bell", np.round(bell, 3))

# factoring test via singular values of the 2x2 amplitude table
def schmidt(v):
    return np.round(np.linalg.svd(v.reshape(2, 2), compute_uv=False), 3)

print("product |+>|0> :", schmidt(np.kron(plus, ket0)))
print("bell           :", schmidt(bell))
print("a00*a11 - a01*a10  product:", np.round(np.kron(plus, ket0)[0] * np.kron(plus, ket0)[3] - np.kron(plus, ket0)[1] * np.kron(plus, ket0)[2], 3),
      " bell:", np.round(bell[0] * bell[3] - bell[1] * bell[2], 3))

# partial trace by blocks, then by the library
rho_np = np.outer(bell, bell.conj())
blocks = rho_np.reshape(2, 2, 2, 2)       # [row of q1, row of q0, column of q1, column of q0]
print("reduced by blocks:", np.round(blocks[0, :, 0, :] + blocks[1, :, 1, :], 3).tolist())
print("three qubits:", np.kron(ket1, np.kron(ket0, ket0)).shape)
rho = DensityMatrix(bell)
print("reduced (bell) :", np.round(partial_trace(rho, [1]).data, 3).tolist(), "purity", round(partial_trace(rho, [1]).purity().real, 3))
rho_p = DensityMatrix(np.kron(plus, ket0))
print("reduced (prod) purity", round(partial_trace(rho_p, [1]).purity().real, 3))

# no-signaling: random unitary on qubit 1 leaves qubit 0's reduced state unchanged
from qiskit.quantum_info import random_unitary
Q = random_unitary(2, seed=4).data
v = np.kron(Q, I) @ bell      # unitary on qubit 1 (first factor)
r0 = partial_trace(DensityMatrix(v), [1]).data   # trace out qubit 1 -> keep qubit 0
print("qubit 0 reduced after a random unitary on qubit 1:", np.round(r0, 3).tolist())

# entangled vs classical correlation: H on both, then probabilities
HH = np.kron(H, H)
p_bell = np.abs(HH @ bell) ** 2
print("bell after HxH probs:", np.round(p_bell, 3))
mix = 0.5 * np.abs(HH @ np.kron(ket0, ket0)) ** 2 + 0.5 * np.abs(HH @ np.kron(ket1, ket1)) ** 2
print("classical 50/50 mix of 00 and 11 after HxH probs:", np.round(mix, 3))

# dimension growth
for n in (1, 2, 10, 20):
    print(n, 2**n)

# no-cloning in numbers: a "copier" with the source on qubit 1, a blank on qubit 0,
# and a CNOT with qubit 1 as the control
COPY = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
minus = (ket0 - ket1) / np.sqrt(2)
for name, s in [("0", ket0), ("1", ket1), ("+", plus), ("-", minus)]:
    out = COPY @ np.kron(s, ket0)           # what the copier produced
    want = np.kron(s, s)                    # what a true copy would be
    print("copier on", name, "squared overlap with a true copy:", round(abs(np.vdot(want, out)) ** 2, 3))
out = COPY @ np.kron(plus, ket0)
print("source qubit after the attempt on |+>:", np.round(partial_trace(DensityMatrix(out), [0]).data, 3).tolist())

# --- two-qubit gate identities (book: "Two-Qubit Gate Identities"); order is |qubit 1, qubit 0>
I2 = np.eye(2)
CNOT_0to1 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])   # control 0, target 1
CNOT_1to0 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])   # control 1, target 0
CZ = np.diag([1, 1, 1, -1])
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
HH = np.kron(H, H)
print("(HxH) CNOT01 (HxH) = CNOT10:", np.allclose(HH @ CNOT_0to1 @ HH, CNOT_1to0))
print("(HxI) CNOT01 (HxI) = CZ:", np.allclose(np.kron(H, I2) @ CNOT_0to1 @ np.kron(H, I2), CZ))
print("CNOT01 CNOT10 CNOT01 = SWAP:", np.allclose(CNOT_0to1 @ CNOT_1to0 @ CNOT_0to1, SWAP))
print("same CNOT three times = one CNOT:", np.allclose(CNOT_0to1 @ CNOT_0to1 @ CNOT_0to1, CNOT_0to1))
tof = np.eye(8); tof[[3, 7]] = tof[[7, 3]]                     # controls 0 and 1, target 2
fred = np.eye(8); fred[[5, 6]] = fred[[6, 5]]                  # control 2, swaps qubits 1 and 0
ctrl_swap = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), SWAP]])
print("Fredkin = controlled SWAP:", np.allclose(fred, ctrl_swap))
print("Toffoli with target 0 gives AND of qubits 1 and 0:", [int(np.argmax(tof[:, x])) >> 2 for x in range(4)])
# [0, 0, 0, 1]

# --- GHZ and partial entanglement (book: "More Than Two Qubits"): cut-by-cut independent rows
def ranks(vec, n):
    out = []
    for k in range(1, n):
        s = np.linalg.svd(vec.reshape(2 ** (n - k), 2 ** k), compute_uv=False)
        out.append(int(np.sum(s > 1e-9)))
    return out


ghz3 = np.zeros(8); ghz3[0] = ghz3[7] = 1 / np.sqrt(2)
partial = np.kron(plus, bell)                                  # qubit 2 in |+>, Bell pair on 1 and 0
print("GHZ3 cut ranks:", ranks(ghz3, 3), " partial cut ranks:", ranks(partial, 3))
print("nonzero amplitudes of |+> x Bell:", {format(i, "03b"): round(float(a), 2)
                                           for i, a in enumerate(partial) if abs(a) > 1e-9})
