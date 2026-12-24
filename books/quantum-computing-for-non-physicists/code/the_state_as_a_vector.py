"""The State as a Vector: complex numbers, a qubit vector, the Born rule in two bases.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python the_state_as_a_vector.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

z = 3 + 4j
print(abs(z), z.conjugate(), round(np.angle(z), 4), z * z.conjugate())
print(np.exp(1j * np.pi))

ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
plus = (ket0 + ket1) / np.sqrt(2)
minus = (ket0 - ket1) / np.sqrt(2)

psi = 0.6 * ket0 + 0.8j * ket1
print("norm^2", np.vdot(psi, psi).real)


def prob(basis, state):
    return abs(np.vdot(basis, state)) ** 2


print("P0", prob(ket0, psi), "P1", prob(ket1, psi))
print("P+", prob(plus, psi), "P-", prob(minus, psi))
psi_real = 0.6 * ket0 + 0.8 * ket1
print("real-amplitude: P+", prob(plus, psi_real), "P-", prob(minus, psi_real))

g = np.exp(1j * 0.7) * psi
print("global phase: P0,P1", prob(ket0, g), prob(ket1, g), " P+,P-", prob(plus, g), prob(minus, g))

# Qiskit cross-check
sv = Statevector(psi)
print(np.round(sv.probabilities(), 4))
print(abs(np.vdot(plus, sv.data)) ** 2)

# unnormalized state refused
try:
    qc = QuantumCircuit(1)
    qc.initialize([1, 1], 0)
except Exception as e:
    print("refused:", str(e)[:100])

# degrees of freedom: Bloch angles from amplitudes
a, b = psi
# remove global phase so alpha real >= 0
ph = np.angle(a)
a2, b2 = a * np.exp(-1j * ph), b * np.exp(-1j * ph)
theta = 2 * np.arccos(abs(a2))
phi = np.angle(b2)
print("theta", round(theta, 4), "phi", round(phi, 4))
