"""Amplitude estimation and quantum counting: phase estimation on the Grover operator.

Run with the pinned environment (book/environment.yml). Probabilities are exact (statevector), so the
output is reproducible without a seed. Every number quoted in the chapter 'Fourier, Phase Estimation and
Shor's Algorithm' (the counting-without-finding section) comes from this script.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Statevector

np.set_printoptions(precision=4, suppress=True)


def grover_operator(A, good):
    """Q = - A S0 A^dagger S_chi, with S_chi flipping the sign of the good basis states and S0 that of |0...0>."""
    d = A.shape[0]
    s_chi = np.eye(d, dtype=complex)
    for g in good:
        s_chi[g, g] = -1
    s0 = np.eye(d, dtype=complex)
    s0[0, 0] = -1
    return -A @ s0 @ A.conj().T @ s_chi


def phase_estimation_distribution(Q, start_state, t):
    """Exact distribution of the t counting qubits after phase estimation of Q on start_state."""
    n = int(np.log2(Q.shape[0]))
    qc = QuantumCircuit(t + n)
    qc.initialize(start_state, list(range(t, t + n)))
    qc.h(range(t))
    for k in range(t):
        power = np.linalg.matrix_power(Q, 2 ** k)
        qc.append(UnitaryGate(power).control(1), [k] + list(range(t, t + n)))
    qc.append(QFTGate(t).inverse(), range(t))
    return Statevector(qc).probabilities(list(range(t)))


# ---------------------------------------------------------------- amplitude estimation on one qubit
a_true = 0.3
theta_a = np.arcsin(np.sqrt(a_true))
A = np.array([[np.cos(theta_a), -np.sin(theta_a)],
              [np.sin(theta_a), np.cos(theta_a)]], dtype=complex)       # A|0> = cos|0> + sin|1>; |1> is "good"
start = A[:, 0]
print("amplitude to estimate: P(good) =", a_true, " theta_a = asin(sqrt(a)) =", round(float(theta_a), 4))

Q = grover_operator(A, good=[1])
eig = np.linalg.eigvals(Q)
print("eigenphases of Q divided by 2 pi:", np.sort(np.round(np.angle(eig) / (2 * np.pi), 4)),
      "  +-theta_a/pi =", round(float(theta_a / np.pi), 4))

print("\n t   uses of Q   estimate of a   |error|   guarantee   plain-sampling error with the same number of runs")
for t in range(3, 9):
    p = phase_estimation_distribution(Q, start, t)
    m = int(np.argmax(p))
    m_eff = min(m, 2 ** t - m)                  # the two eigenphases +-theta give mirrored peaks m and 2^t - m
    a_est = np.sin(np.pi * m_eff / 2 ** t) ** 2
    uses = 2 ** t - 1
    classical = np.sqrt(a_true * (1 - a_true) / uses)
    M = 2 ** t
    guarantee = 2 * np.pi * np.sqrt(a_true * (1 - a_true)) / M + np.pi ** 2 / M ** 2     # Brassard, Hoyer, Mosca, Tapp 2002
    print(f"{t:2d}   {uses:9d}   {a_est:13.4f}   {abs(a_est - a_true):7.4f}   {guarantee:9.4f}   {classical:8.4f}")
# The guarantee falls like 1/(number of uses); plain sampling falls like 1/sqrt(number of uses). The observed error
# can be luckier than the guarantee, and it does not shrink at every step because the estimate is a multiple of 1/2^t
# (3/16, 6/32 and 12/64 are the same number).

# ---------------------------------------------------------------- quantum counting: how many items are marked?
def counting(N_qubits, marked, t):
    N = 2 ** N_qubits
    H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    A = np.array([[1]], dtype=complex)
    for _ in range(N_qubits):
        A = np.kron(A, H1)
    Q = grover_operator(A, marked)
    start = A[:, 0]                              # the uniform superposition
    p = phase_estimation_distribution(Q, start, t)
    return N, p


print("\nQuantum counting, N = 8 items")
for marked, t in (([3, 5], 5), ([3, 5], 7), ([6], 6)):
    N, p = counting(3, marked, t)
    order = np.argsort(p)[::-1][:4]
    shown = []
    for m in order:
        m_eff = min(int(m), 2 ** t - int(m))
        shown.append((int(m), round(float(p[m]), 3), round(float(N * np.sin(np.pi * m_eff / 2 ** t) ** 2), 3)))
    print(f"marked = {marked} (M = {len(marked)}), t = {t}: top readings (m, probability, estimate of M) = {shown}")

# ---------------------------------------------------------------- Predict, Check, Break
# Predict and check: 4 marked of 8 gives theta = pi/4, a quarter of a turn, read exactly with three counting qubits.
N, p = counting(3, [0, 1, 2, 3], 3)
top = [(int(m), round(float(p[m]), 3)) for m in np.argsort(p)[::-1][:2]]
print("\n4 marked of 8, t = 3: top readings (m, probability) =", top, " estimate of M =", round(float(N * np.sin(np.pi * 2 / 8) ** 2), 3))

# Break: too few counting qubits for 2 marked of 8.
N, p = counting(3, [3, 5], 3)
shown = [(int(m), round(float(p[m]), 3), round(float(N * np.sin(np.pi * min(int(m), 8 - int(m)) / 8) ** 2), 3)) for m in np.argsort(p)[::-1][:4]]
print("2 marked of 8, t = 3: (m, probability, estimate of M) =", shown)
