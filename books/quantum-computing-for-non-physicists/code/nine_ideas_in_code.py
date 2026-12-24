"""The nine ideas, each as a function that asserts its invariant.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python nine_ideas_in_code.py
"""
"""Nine ideas, nine checks. Each function returns True when the idea's invariant holds."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector, partial_trace
from qiskit.primitives import StatevectorEstimator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

sim = AerSimulator(seed_simulator=1)


def counts(circ, shots=4000, backend=sim):
    circ = circ.copy()
    circ.measure_all()
    return backend.run(transpile(circ, backend), shots=shots).result().get_counts()


def idea1_qubit():
    qc = QuantumCircuit(1)
    qc.initialize([0.6, 0.8], 0)
    return np.isclose(np.linalg.norm(Statevector(qc).data), 1.0)


def idea2_superposition():
    qc = QuantumCircuit(1)
    qc.h(0)
    amps = Statevector(qc).data
    return np.allclose(np.abs(amps) ** 2, [0.5, 0.5])


def idea3_measurement():
    qc = QuantumCircuit(1)
    qc.initialize([0.6, 0.8], 0)
    c = counts(qc, 20000)                      # shots
    p1 = c.get("1", 0) / 20000
    # changing the measurement basis changes the distribution
    qb = qc.copy()
    qb.h(0)
    c2 = counts(qb, 20000)
    p1_x = c2.get("1", 0) / 20000
    return abs(p1 - 0.64) < 0.03 and abs(p1_x - 0.02) < 0.03


def idea4_interference():
    with_z = QuantumCircuit(1)
    with_z.h(0); with_z.z(0); with_z.h(0)
    without = QuantumCircuit(1)
    without.h(0); without.h(0)
    p_with = Statevector(with_z).probabilities_dict()
    p_without = Statevector(without).probabilities_dict()
    g = QuantumCircuit(1)
    g.h(0)
    g.global_phase = 1.234
    same = np.allclose(Statevector(g).probabilities(), [0.5, 0.5])
    return np.isclose(p_with.get("1", 0), 1.0) and np.isclose(p_without.get("0", 0), 1.0) and same


def idea5_unitarity():
    qc = QuantumCircuit(2)
    qc.h(0); qc.cx(0, 1); qc.t(1)
    U = Operator(qc).data
    undo = qc.compose(qc.inverse())
    return np.allclose(U.conj().T @ U, np.eye(4)) and np.allclose(Operator(undo).data, np.eye(4))


def idea6_entanglement():
    qc = QuantumCircuit(2)
    qc.h(0); qc.cx(0, 1)
    sv = Statevector(qc)
    sing = np.linalg.svd(sv.data.reshape(2, 2), compute_uv=False)
    c = counts(qc)
    return np.sum(sing > 1e-9) == 2 and set(c) <= {"00", "11"}


def idea7_expectation():
    qc = QuantumCircuit(1)
    qc.initialize([0.6, 0.8], 0)
    est = StatevectorEstimator()                # exact mode: no shots
    exact = float(est.run([(qc, SparsePauliOp("Z"))]).result()[0].data.evs)
    c = counts(qc, 20000)                       # shots: average of the +1 and -1 outcomes
    sampled = (c.get("0", 0) - c.get("1", 0)) / 20000
    return np.isclose(exact, -0.28) and abs(sampled - exact) < 0.03


def idea8_noise():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.02, 1), ["h"])
    noisy = AerSimulator(noise_model=nm, seed_simulator=2)
    out = []
    for depth in (2, 100):
        qc = QuantumCircuit(1)
        for _ in range(depth):
            qc.h(0)
        qc.measure_all()
        c = noisy.run(transpile(qc, basis_gates=["h"], optimization_level=0), shots=4000).result().get_counts()
        out.append(c.get("0", 0) / 4000)
    return out[0] > 0.9 and out[1] < 0.65


def idea9_error_correction():
    # exact mode: this checks the logic of the code with exact values. The parities are read from
    # the state vector, which no device allows; the circuit that reads them with helper qubits and
    # measures only the helpers is built in circuit_to_chip.py.
    enc = QuantumCircuit(3)
    enc.initialize([0.6, 0.8], 0)
    enc.cx(0, 1); enc.cx(0, 2)
    logical = Statevector(enc)
    checks = [SparsePauliOp("IZZ"), SparsePauliOp("ZZI")]
    table = {(1, 1): None, (-1, 1): 0, (-1, -1): 1, (1, -1): 2}
    ok = True
    for err in (None, 0, 1, 2):
        c = enc.copy()
        if err is not None:
            c.x(err)
        sv = Statevector(c)
        syn = tuple(int(round(sv.expectation_value(s).real)) for s in checks)
        if table[syn] != err:
            ok = False
        if table[syn] is not None:
            c.x(table[syn])
        ok = ok and np.isclose(abs(np.vdot(logical.data, Statevector(c).data)) ** 2, 1.0)
    return ok


checks = [idea1_qubit, idea2_superposition, idea3_measurement, idea4_interference,
          idea5_unitarity, idea6_entanglement, idea7_expectation, idea8_noise, idea9_error_correction]
for i, f in enumerate(checks, 1):
    print(i, f.__name__, "PASS" if f() else "FAIL")

# draw
qc = QuantumCircuit(2, 2)
qc.h(0); qc.cx(0, 1); qc.measure([0, 1], [0, 1])
pass
bk = AerSimulator()
t = transpile(qc, bk, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
print(t.count_ops())


# --- more than two qubits: GHZ and the cut count (book: "More Than Two Qubits: GHZ and the Cut Count")
def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)                       # a ladder: each CNOT reaches the next qubit
    return qc


def cut_ranks(qc):
    n = qc.num_qubits
    sv = Statevector(qc).data
    ranks = []
    for k in range(1, n):                     # split qubits 0..k-1 from qubits k..n-1
        s = np.linalg.svd(sv.reshape(2 ** (n - k), 2 ** k), compute_uv=False)
        ranks.append(int(np.sum(s > 1e-9)))
    return ranks


p = Statevector(ghz(4)).probabilities_dict()
print({str(k): round(float(v), 3) for k, v in p.items()})   # {'0000': 0.5, '1111': 0.5}
print(cut_ranks(ghz(4)))                               # [2, 2, 2]: entangled across every cut

partial = QuantumCircuit(3)
partial.h(2)                                           # qubit 2 on its own, in |+>
partial.h(0); partial.cx(0, 1)                         # a Bell pair on qubits 0 and 1
print(cut_ranks(partial))                              # [2, 1]
