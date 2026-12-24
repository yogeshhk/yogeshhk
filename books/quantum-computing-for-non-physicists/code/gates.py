"""Gates: matrices, HZH = X, unitarity, projection after measurement, the cloning failure.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python gates.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def is_unitary(U):
    return np.allclose(U.conj().T @ U, np.eye(U.shape[0]))


for name, U in dict(X=X, Y=Y, Z=Z, H=H, S=S, T=T).items():
    print(name, is_unitary(U))
M = np.array([[1, 1], [0, 1]], dtype=complex)
print("M", is_unitary(M))
R = np.array([[1, 1], [1, 1]], dtype=complex) / np.sqrt(2)   # Hadamard with one sign changed
print("R", is_unitary(R), " R|+> =", np.round(R @ ((np.array([1, 0]) + np.array([0, 1])) / np.sqrt(2)), 3))

print("HZH == X:", np.allclose(H @ Z @ H, X))
print("S@S == Z:", np.allclose(S @ S, Z))
print("T@T == S:", np.allclose(T @ T, S))
print("H@H == I:", np.allclose(H @ H, I))
ket0 = np.array([1, 0], dtype=complex)
print("H Z H |0> =", np.round(H @ Z @ H @ ket0, 3))

# norm preservation on random state
rng = np.random.default_rng(1)
v = rng.normal(size=2) + 1j * rng.normal(size=2)
v /= np.linalg.norm(v)
print("norms", np.linalg.norm(v), np.linalg.norm(T @ H @ v))

# rotation Ry
def Ry(t):
    return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], dtype=complex)


print("Ry(pi/2)|0> =", np.round(Ry(np.pi / 2) @ ket0, 3), "unitary", is_unitary(Ry(0.9)))

# qiskit agrees
qc = QuantumCircuit(1)
qc.h(0); qc.z(0); qc.h(0)
print("qiskit HZH:", np.round(Operator(qc).data, 3).tolist())

# measurement as projection: post-measurement state
psi = (0.6 * ket0 + 0.8j * np.array([0, 1], dtype=complex))
P0 = np.outer(ket0, ket0.conj())
amp = P0 @ psi
print("P(0) =", np.vdot(amp, amp).real, "collapsed state", amp / np.linalg.norm(amp))

# measure in the +/- basis via Hadamard then standard readout
plus = (ket0 + np.array([0, 1])) / np.sqrt(2)
print("H|+> =", np.round(H @ plus, 3))

# no-cloning: the run that scores the CNOT "copier" is in tensor_products_entanglement.py,
# where two-qubit vectors and the book's qubit order are set up

# reversible AND: Toffoli
qc = QuantumCircuit(3)
qc.x(0); qc.x(1)
qc.ccx(0, 1, 2)
print("Toffoli on 11 ->", Statevector(qc).probabilities_dict())

# --- rotations, phase gates and the Bloch coordinates (book: "Rotations, Phase Gates and the
# Bloch Coordinates")
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
I2 = np.eye(2)
S = np.diag([1, 1j])
Tg = np.diag([1, np.exp(1j * np.pi / 4)])


def P(phi):
    return np.diag([1, np.exp(1j * phi)])


def R(sigma, theta):
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * sigma


print("X^2=Y^2=Z^2=I:", all(np.allclose(M @ M, I2) for M in (X, Y, Z)))
print("XY=iZ, YZ=iX, ZX=iY:", np.allclose(X @ Y, 1j * Z) and np.allclose(Y @ Z, 1j * X)
      and np.allclose(Z @ X, 1j * Y))
print("HXH=Z, HZH=X, H^2=I:", np.allclose(H @ X @ H, Z) and np.allclose(H @ Z @ H, X)
      and np.allclose(H @ H, I2))
print("Z=P(pi), S=P(pi/2), T=P(pi/4):", np.allclose(Z, P(np.pi)) and np.allclose(S, P(np.pi / 2))
      and np.allclose(Tg, P(np.pi / 4)))
print("Rz(t) = exp(-it/2) P(t):", all(np.allclose(R(Z, t), np.exp(-1j * t / 2) * P(t)) for t in (0.3, 1.7)))
print("Rx(pi) = -iX, Rz(pi) = -iZ:", np.allclose(R(X, np.pi), -1j * X) and np.allclose(R(Z, np.pi), -1j * Z))
th, ph = 1.1, 0.7
psi = np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])
xyz = [np.vdot(psi, M @ psi).real for M in (X, Y, Z)]
print("Bloch coordinates:", np.round(xyz, 3),
      np.round([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 3))
plus_i = np.array([1, 1j]) / np.sqrt(2)
print("S|+> = |+i>:", np.allclose(S @ plus, plus_i), "  Y|+i> = |+i>:", np.allclose(Y @ plus_i, plus_i))
print("reading in the Y basis, H S^dagger |+i> = |0>:", np.allclose(H @ S.conj().T @ plus_i, [1, 0]))
rng = np.random.default_rng(1)
Q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
v = rng.normal(size=2) + 1j * rng.normal(size=2)
w = rng.normal(size=2) + 1j * rng.normal(size=2)
print("<Uv|Uw> = <v|w>:", np.isclose(np.vdot(Q @ v, Q @ w), np.vdot(v, w)))
