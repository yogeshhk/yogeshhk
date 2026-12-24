"""Observables, mixed states, channels, coherent vs incoherent error, depth decay, stabilizers.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python observables_noise_error_correction.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
plus = (ket0 + ket1) / np.sqrt(2)

# 1) observables: eigenvalues and expectation
w, v = np.linalg.eigh(Z)
print("Z eigenvalues", w)
psi = 0.6 * ket0 + 0.8 * ket1
print("<Z>", np.vdot(psi, Z @ psi).real, " <X>", np.vdot(psi, X @ psi).real)

print("X plus is plus:", np.allclose(X @ plus, plus), " eigenvalues of X:", np.linalg.eigh(X)[0])
print("<Z> in |+>:", np.vdot(plus, Z @ plus).real)
nonherm = np.array([[0, 1], [0, 0]], dtype=complex)
psi_c = 0.6 * ket0 + 0.8j * ket1
print("non-Hermitian sandwich:", np.round(np.vdot(psi_c, nonherm @ psi_c), 3))
from scipy.linalg import expm
print("expm(-i t Z) diagonal:", np.round(np.diag(expm(-1j * 0.7 * Z)), 3), np.round(np.exp(-0.7j), 3))

# 2) pure vs mixed
rho_plus = np.outer(plus, plus.conj())
rho_mix = 0.5 * np.outer(ket0, ket0.conj()) + 0.5 * np.outer(ket1, ket1.conj())
print("rho_plus\n", np.round(rho_plus, 2))
print("purity plus", np.trace(rho_plus @ rho_plus).real, " mix", np.trace(rho_mix @ rho_mix).real)
print("<X> plus", np.trace(rho_plus @ X).real, " mix", np.trace(rho_mix @ X).real)

# 3) channels: dephasing, amplitude damping
def dephase(rho, p):
    return (1 - p) * rho + p * Z @ rho @ Z


def amp_damp(rho, g):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)
    return K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T


r = rho_plus.copy()
for k in range(1, 6):
    r = dephase(r, 0.2)
    print("dephase step", k, "offdiag", round(r[0, 1].real, 4), "purity", round(np.trace(r @ r).real, 4))
r = np.outer(ket1, ket1.conj())
for k in range(1, 4):
    r = amp_damp(r, 0.3)
    print("damp step", k, "P(1) =", round(r[1, 1].real, 4))

# 4) coherent vs incoherent accumulation
delta = 0.1
def Rx(t):
    return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
for n in (1, 5, 10, 20):
    coh = abs((Rx(delta * n) @ ket0)[1]) ** 2
    p = np.sin(delta / 2) ** 2
    inc = 0.5 * (1 - (1 - 2 * p) ** n)
    print("n", n, "coherent flip prob", round(coh, 4), "incoherent", round(inc, 4))

# 5) depolarizing noise vs depth
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(0.01 * 2, 1), ["h"])   # param lambda, rho -> (1-l) rho + l I/2
sim = AerSimulator(noise_model=nm, seed_simulator=2)
for m in (0, 10, 50, 100, 200):
    c = QuantumCircuit(1, 1)
    for _ in range(m):
        c.h(0)
    c.measure(0, 0)
    n = sim.run(c, shots=20000, basis_gates=["h"]).result().get_counts()
    # even number of H -> ideal answer 0
    print("depth", m, "P(0)", round(n.get("0", 0) / 20000, 3))

# 6) POVM / readout noise
eps = 0.05
A = np.array([[1 - eps, eps], [eps, 1 - eps]])
true = np.array([0.36, 0.64])
obs = A @ true
print("observed", obs, "mitigated", np.linalg.solve(A, obs))

# 7) stabilizer facts for the 3-qubit bit-flip code
S1 = Pauli("IZZ"); S2 = Pauli("ZZI")
Xbar = Pauli("XXX"); Zbar = Pauli("ZZZ")
print("S1,S2 commute", S1.commutes(S2))
print("S commute with Xbar", S1.commutes(Xbar), S2.commutes(Xbar))
print("single X errors anticommute with:", [(e, S1.commutes(Pauli(e)), S2.commutes(Pauli(e))) for e in ("IIX", "IXI", "XII")])
print("single Z error commutes with S1,S2:", S1.commutes(Pauli("IIZ")), S2.commutes(Pauli("IIZ")), " and anticommutes with Xbar:", not Xbar.commutes(Pauli("IIZ")))
