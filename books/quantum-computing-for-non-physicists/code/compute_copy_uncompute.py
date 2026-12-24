"""Compute, copy, uncompute: the pattern behind every reversible function evaluation, with the bill for helpers.

Run with the pinned environment (book/environment.yml). Every number quoted in the oracles chapter
(the compute-copy-uncompute subsection) comes from this script.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector, partial_trace

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------- the pattern on f(x) = x0 AND x1
# qubits: 0 = x0, 1 = x1, 2 = helper (starts 0), 3 = output y
def evaluate(uncompute):
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 2)             # compute: the helper holds f(x)
    qc.cx(2, 3)                 # copy: y becomes y XOR f(x)
    if uncompute:
        qc.ccx(0, 1, 2)         # uncompute: run the compute step backward; the helper returns to 0
    return qc

U = Operator(evaluate(True)).data
# On every basis state with the helper at 0, the output is x0, x1, helper 0, y XOR (x0 AND x1)
ok = True
for x0 in (0, 1):
    for x1 in (0, 1):
        for y in (0, 1):
            idx_in = x0 | (x1 << 1) | (0 << 2) | (y << 3)
            idx_out = x0 | (x1 << 1) | (0 << 2) | ((y ^ (x0 & x1)) << 3)
            col = U[:, idx_in]
            ok &= bool(np.isclose(abs(col[idx_out]), 1.0))
print("compute, copy, uncompute is the reversible evaluation |x>|0>|y> -> |x>|0>|y xor f(x)>:", ok)

# Without the last step the helper keeps f(x): the function value is written twice
sv = Statevector(QuantumCircuit(4))
qc = QuantumCircuit(4); qc.h(0); qc.h(1); qc.compose(evaluate(False), inplace=True)
sv = Statevector(qc)
helper_state = partial_trace(sv, [0, 1, 3]).data
print("without uncompute, the helper is left in a mixed state, diag =", np.round(np.diag(helper_state).real, 3))

# ---------------------------------------------------------------- what the leftover helper does to interference
# Use the output qubit in |-> so that the evaluation becomes a sign flip (phase kickback), as in an oracle.
def kickback_oracle(uncompute):
    qc = QuantumCircuit(4)
    qc.h(0); qc.h(1)
    qc.x(3); qc.h(3)                         # output in |->
    qc.compose(evaluate(uncompute), inplace=True)
    return qc

for flag in (True, False):
    sv = Statevector(kickback_oracle(flag))
    rho_in = partial_trace(sv, [2, 3])       # the two input qubits
    purity = float(np.trace(rho_in.data @ rho_in.data).real)
    print(f"uncompute={flag!s:5}: purity of the input register = {purity:.4f}")
# Purity 1 means a pure state: interference between inputs is intact. Below 1 means the helper is entangled
# with the inputs and the register can no longer interfere with itself.

# ---------------------------------------------------------------- the bill, for the satisfiability oracle of the chapter
clauses = [[(0, 1), (1, 1)],
           [(0, 0), (2, 1)],
           [(1, 0), (3, 0)],
           [(2, 0), (3, 1)]]
n, m = 4, len(clauses)


def clause_gate(qc, lits, helper):
    flips = [v for v, want in lits if want == 1]
    for v in flips:
        qc.x(v)
    qc.mcx([v for v, _ in lits], helper)
    qc.x(helper)
    for v in flips:
        qc.x(v)


compute = QuantumCircuit(n + m)
for j, lits in enumerate(clauses):
    clause_gate(compute, lits, n + j)

flip = QuantumCircuit(n + m)
last = n + m - 1
flip.h(last); flip.mcx(list(range(n, last)), last); flip.h(last)

basis = ["cx", "rz", "sx", "x"]


def cnots(qc):
    return transpile(qc, basis_gates=basis, optimization_level=1).count_ops().get("cx", 0)


c = cnots(compute)
f = cnots(flip)
full = QuantumCircuit(n + m)
full.compose(compute, inplace=True); full.compose(flip, inplace=True); full.compose(compute.inverse(), inplace=True)
print(f"helper qubits: {m} (one per clause)")
print(f"CNOTs: compute step {c}, sign flip {f}, uncompute step {c}")
print(f"whole oracle with uncompute: {cnots(full)} CNOTs when transpiled as one circuit (the three parts alone sum to {2 * c + f})")
