"""Fourier and phase estimation: QFT, phase estimation, and Shor's period finding for N = 15.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python fourier_qpe_shor_n15.py
"""
import math
from fractions import Fraction
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=7)

# 0) powers table
print([pow(7, x, 15) for x in range(9)])

# 1) QFT matrix equals scaled inverse FFT
N = 8
w = np.exp(2j * np.pi / N)
F = np.array([[w ** (j * k) for k in range(N)] for j in range(N)]) / np.sqrt(N)
v = np.random.default_rng(0).normal(size=N) + 0j
v /= np.linalg.norm(v)
print("QFT == ifft*sqrt(N):", np.allclose(F @ v, np.fft.ifft(v) * np.sqrt(N)))
qc = QuantumCircuit(3)
qc.append(QFTGate(3), range(3))
print("qiskit QFTGate matches matrix:", np.allclose(Operator(qc).data, F))

# 2) periodic state -> peaks
M = 16
state = np.zeros(M, dtype=complex)
state[[1, 5, 9, 13]] = 1
state /= np.linalg.norm(state)
w16 = np.exp(2j * np.pi / M)
F16 = np.array([[w16 ** (j * k) for k in range(M)] for j in range(M)]) / np.sqrt(M)
print("exact: period-4 comb ->", np.round(np.abs(F16 @ state) ** 2, 3))
qc4 = QuantumCircuit(4)
qc4.append(QFTGate(4), range(4))
print("exact: QFTGate(4) equals F16:", np.allclose(Operator(qc4).data, F16))
qc4.append(QFTGate(4).inverse(), range(4))
print("exact: QFTGate(4) then its inverse is the identity:", np.allclose(Operator(qc4).data, np.eye(16)))

# 3) phase estimation for a phase gate, t counting qubits
def qpe(phi, t):
    qc = QuantumCircuit(t + 1)
    qc.x(t)                                # eigenstate |1> of the phase gate
    qc.h(range(t))
    for k in range(t):
        qc.cp(2 * math.pi * phi * 2 ** k, k, t)
    qc.append(QFTGate(t).inverse(), range(t))
    qc.measure_all()
    return qc

for phi, t in ((3 / 8, 3), (0.3, 3), (0.3, 6)):
    c = sim.run(transpile(qpe(phi, t), sim), shots=4000).result().get_counts()
    top = sorted(((v, k) for k, v in c.items()), reverse=True)[:3]
    print("phi", phi, "t", t, [(k[1:] if False else k[-t:], v) for v, k in top][:3])
    # estimate from the best bitstring: strip the target bit (leftmost)
    best = max(c, key=c.get)
    y = int(best[1:], 2)
    print("   estimate", y / 2 ** t)

# 4) Shor period finding N=15, a=7 with 4 counting qubits and 4 work qubits
def mulmod_unitary(a, Nmod, nq=4):
    dim = 2 ** nq
    U = np.zeros((dim, dim))
    for x in range(dim):
        y = (a * x) % Nmod if x < Nmod else x
        U[y, x] = 1
    return U

a, Nmod, t = 7, 15, 4
qc = QuantumCircuit(t + 4)
qc.x(t)                                    # work register = |1>
qc.h(range(t))
for k in range(t):
    U = mulmod_unitary(pow(a, 2 ** k, Nmod), Nmod)
    cu = UnitaryGate(U).control(1)
    qc.append(cu, [k] + list(range(t, t + 4)))
qc.append(QFTGate(t).inverse(), range(t))
qc.measure_all()
c = sim.run(transpile(qc, sim), shots=4000).result().get_counts()
agg, work = {}, {}
for k, v in c.items():
    s = k.replace(" ", "")
    y = int(s[-t:], 2)                     # counting qubits are the low t bits of the string
    w = int(s[:-t], 2)                     # work register: the high bits
    agg[y] = agg.get(y, 0) + v
    work[w] = work.get(w, 0) + v
print("shots: counting register values:", dict(sorted(agg.items())))
print("shots: work register values:", dict(sorted(work.items())))
for y in sorted(agg):
    fr = Fraction(y, 2 ** t).limit_denominator(15)
    print(" y", y, "phase", y / 2 ** t, "fraction", fr, "denominator", fr.denominator)
r = 4
print("gcd(7^2-1,15) =", math.gcd(7 ** (r // 2) - 1, 15), " gcd(7^2+1,15) =", math.gcd(7 ** (r // 2) + 1, 15))
