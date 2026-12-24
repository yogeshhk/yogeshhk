"""Controlled unitaries and two one-ancilla probes: the Hadamard test and the swap test.

Run with the pinned environment (book/environment.yml). Sampled runs use a fixed seed.
Every number quoted in the chapter 'Fourier, Phase Estimation and Shor's Algorithm' (section on
controlled unitaries and probes) comes from this script.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector, partial_trace
from qiskit_aer import AerSimulator

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------- controlled-U as a pattern
# Any unitary U gets a controlled version: identity when the control is 0, U when it is 1.
theta = 0.9
U = np.array([[1, 0], [0, np.exp(1j * theta)]])           # a phase gate; |1> is its eigenvector
cU = UnitaryGate(U).control(1)                              # Qiskit: control is qubit 0, target qubit 1
M = Operator(cU).data
# Qiskit orders basis states with qubit 0 as the lowest bit, so the block form is on the ket |target control>
expected = np.zeros((4, 4), dtype=complex)
expected[0, 0] = 1                                          # |t=0, c=0>
expected[2, 2] = 1                                          # |t=1, c=0>
expected[1, 1] = 1                                          # |t=0, c=1>: U|0> = |0>
expected[3, 3] = np.exp(1j * theta)                         # |t=1, c=1>: U|1> = e^{i theta}|1>
print("controlled-U matrix is identity on control 0 and U on control 1:", np.allclose(M, expected))

# Kickback: target in an eigenstate |u> of U, control in |+>. The eigenvalue lands on the control.
qc = QuantumCircuit(2)
qc.h(0)
qc.x(1)                                                     # target |1>, eigenvalue e^{i theta}
qc.append(cU, [0, 1])
sv = Statevector(qc)
rho_control = partial_trace(sv, [1]).data                   # keep the control qubit
print("kickback: control off-diagonal / 0.5 =", np.round(rho_control[0, 1] / 0.5, 4),
      " e^{-i theta} =", np.round(np.exp(-1j * theta), 4))
# Target unchanged: the product state's target part is still |1>
print("target still |1>:", np.isclose(partial_trace(sv, [0]).data[1, 1].real, 1.0))

# Control on 0 instead of 1: X on the control before and after
qc0 = QuantumCircuit(2)
qc0.x(0)
qc0.append(cU, [0, 1])
qc0.x(0)
M0 = Operator(qc0).data
exp0 = np.zeros((4, 4), dtype=complex)
exp0[0, 0] = 1
exp0[2, 2] = np.exp(1j * theta)                             # control 0 now applies U
exp0[1, 1] = 1
exp0[3, 3] = 1
print("control-on-0 version applies U when the control is 0:", np.allclose(M0, exp0))

# The controlled phase gate is symmetric: control and target are interchangeable
cp_a = QuantumCircuit(2); cp_a.cp(theta, 0, 1)
cp_b = QuantumCircuit(2); cp_b.cp(theta, 1, 0)
print("controlled-phase is symmetric:", np.allclose(Operator(cp_a).data, Operator(cp_b).data))

# ---------------------------------------------------------------- Hadamard test
def hadamard_test(Ugate, psi_prep, imaginary=False):
    """Ancilla = qubit 0, state register = qubit 1."""
    qc = QuantumCircuit(2)
    psi_prep(qc, 1)
    qc.h(0)
    if imaginary:
        qc.sdg(0)
    qc.append(UnitaryGate(Ugate).control(1), [0, 1])
    qc.h(0)
    return qc

def prep(qc, q):
    qc.ry(1.1, q)                                           # |psi> = cos(0.55)|0> + sin(0.55)|1>

qq = QuantumCircuit(1); qq.rz(0.5, 0); qq.rx(0.9, 0)
Ug = Operator(qq).data                                      # an arbitrary single-qubit unitary

pp = QuantumCircuit(1); prep(pp, 0)
psi = Statevector(pp).data
overlap = np.vdot(psi, Ug @ psi)                            # <psi|U|psi>
print("exact <psi|U|psi> =", np.round(overlap, 4))

for imag in (False, True):
    qc = hadamard_test(Ug, prep, imaginary=imag)
    p0 = Statevector(qc).probabilities([0])[0]              # probability the ancilla reads 0
    target = overlap.imag if imag else overlap.real
    print(("imaginary" if imag else "real"), "part: P(0) =", round(float(p0), 4),
          " 2*P(0)-1 =", round(float(2 * p0 - 1), 4), " exact part =", round(float(target), 4))

sim = AerSimulator(seed_simulator=7)
qc = hadamard_test(Ug, prep)
qc.measure_all()
counts = sim.run(transpile(qc, sim), shots=4000).result().get_counts()
p0_sampled = sum(v for k, v in counts.items() if k[-1] == "0") / 4000     # rightmost bit is qubit 0
print("sampled real part from 4000 shots:", round(2 * p0_sampled - 1, 3))

# ---------------------------------------------------------------- swap test
def swap_test(prep_a, prep_b):
    """Ancilla = qubit 0; the two states sit on qubits 1 and 2."""
    qc = QuantumCircuit(3)
    prep_a(qc, 1)
    prep_b(qc, 2)
    qc.h(0)
    qc.cswap(0, 1, 2)
    qc.h(0)
    return qc

def make_prep(angle):
    def f(qc, q):
        qc.ry(angle, q)
    return f

pairs = {"identical": (0.8, 0.8), "overlapping": (0.8, 1.9), "orthogonal": (0.0, np.pi)}
for name, (a, b) in pairs.items():
    qc = swap_test(make_prep(a), make_prep(b))
    p0 = float(Statevector(qc).probabilities([0])[0])
    ov2 = np.cos((a - b) / 2) ** 2
    print(f"swap test {name:11s}: P(0) = {p0:.4f}   (1 + |<a|b>|^2)/2 = {(1 + ov2) / 2:.4f}   |<a|b>|^2 = {ov2:.4f}")

# One run of the swap test gives one bit. Estimating |<a|b>|^2 to a tolerance needs many fresh copies of both states.
qc = swap_test(make_prep(0.8), make_prep(1.9))
qc.measure_all()
counts = sim.run(transpile(qc, sim), shots=4000).result().get_counts()
p0_sampled = sum(v for k, v in counts.items() if k[-1] == "0") / 4000
print("sampled overlap squared from 4000 swap tests:", round(2 * p0_sampled - 1, 3))

# ---------------------------------------------------------------- Predict, Check, Break
# Predict and check: swap test of |0> and |+>. Overlap squared is 1/2, so P(0) = 3/4.
qc = swap_test(make_prep(0.0), make_prep(np.pi / 2))
print("swap test |0> against |+>: P(0) =", round(float(Statevector(qc).probabilities([0])[0]), 4))

# Break: leave out the second Hadamard on the ancilla of the Hadamard test. The interference never happens.
bq = QuantumCircuit(2)
prep(bq, 1)
bq.h(0)
bq.append(UnitaryGate(Ug).control(1), [0, 1])
print("Hadamard test without the closing H: P(0) =", round(float(Statevector(bq).probabilities([0])[0]), 4), "whatever U and psi are")
