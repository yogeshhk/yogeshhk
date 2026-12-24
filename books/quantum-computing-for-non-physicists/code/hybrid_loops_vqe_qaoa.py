"""Simulating nature and hybrid loops: Trotter error, variational principle, VQE, barren plateau, QAOA.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python hybrid_loops_vqe_qaoa.py

Every number the chapter prints comes from a line here. Modes: "exact" results come from the state
vector (no shots); "shots-like" results add a stated sampling error.
"""
import itertools
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

# ---- Hamiltonian: 2-qubit transverse-field Ising  ham = Z0 Z1 + 0.5 X0 + 0.5 X1
ham = SparsePauliOp.from_list([("ZZ", 1.0), ("IX", 0.5), ("XI", 0.5)])
ham_m = ham.to_matrix()
evals, evecs = np.linalg.eigh(ham_m)
print("exact: eigenvalues", np.round(evals, 4), "ground", round(evals[0], 6))

# ---- variational principle on random states
rng = np.random.default_rng(0)
vs = [(lambda z: z / np.linalg.norm(z))(rng.normal(size=4) + 1j * rng.normal(size=4))
      for _ in range(2000)]
worst = min(np.vdot(v, ham_m @ v).real for v in vs)
print("exact: lowest <H> over 2000 random states:", round(worst, 4), ">= E0:", worst >= evals[0] - 1e-12)

# ---- Trotter
A = SparsePauliOp.from_list([("ZZ", 1.0)]).to_matrix()
B = SparsePauliOp.from_list([("IX", 0.5), ("XI", 0.5)]).to_matrix()
t = 1.0
exact = expm(-1j * ham_m * t)
for n in (1, 2, 4, 8, 16, 32):
    step = expm(-1j * A * t / n) @ expm(-1j * B * t / n)
    approx = np.linalg.matrix_power(step, n)
    print("exact: Trotter n", n, "error", round(np.linalg.norm(approx - exact, 2), 5))

# ---- VQE
theta = ParameterVector("t", 4)
ansatz = QuantumCircuit(2)
ansatz.ry(theta[0], 0); ansatz.ry(theta[1], 1)
ansatz.cx(0, 1)
ansatz.ry(theta[2], 0); ansatz.ry(theta[3], 1)


def energy(x, est):
    bound = ansatz.assign_parameters(dict(zip(theta, x)))
    return float(est.run([(bound, ham)]).result()[0].data.evs)


exact_est = StatevectorEstimator()                     # exact mode: no shots
x0 = np.random.default_rng(0).uniform(0, 2 * np.pi, 4)
result = minimize(lambda x: energy(x, exact_est), x0, method="COBYLA", options={"maxiter": 300})
print("exact: VQE energy", round(result.fun, 5), "exact ground", round(evals[0], 5),
      "evaluations", result.nfev)

for seed in range(3):                                  # shots-like: every reading uncertain by 0.05
    est = StatevectorEstimator(default_precision=0.05, seed=seed)
    r = minimize(lambda x: energy(x, est), x0, method="COBYLA", options={"maxiter": 300})
    print("shots-like: VQE seed", seed, "energy", round(r.fun, 3))


# ---- barren plateau: spread of one gradient component against qubit count
def grad_spread(n, layers=6, samples=100):
    rng = np.random.default_rng(0)
    obs = SparsePauliOp("Z" * n)                       # a global cost: all qubits at once

    def value(t):
        qc = QuantumCircuit(n)
        for l in range(layers):
            for q in range(n):
                qc.ry(t[l * n + q], q)
            for q in range(n - 1):
                qc.cz(q, q + 1)
        return Statevector(qc).expectation_value(obs).real

    grads = []
    for _ in range(samples):
        t = rng.uniform(0, 2 * np.pi, n * layers)
        up, down = t.copy(), t.copy()
        up[0] += np.pi / 2
        down[0] -= np.pi / 2                           # the parameter-shift rule
        grads.append(0.5 * (value(up) - value(down)))
    return np.var(grads)


for n in (2, 4, 6, 8):
    print("exact: barren plateau, qubits", n, "gradient variance", round(grad_spread(n), 4))

# ---- QAOA Max-Cut
edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
n = 4


def qaoa_circuit(gammas, betas):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i, j in edges:
            qc.rzz(2 * g, i, j)        # exp(-i g Z_i Z_j)
        qc.rx(2 * b, range(n))         # mixer
    return qc


terms = []
for i, j in edges:
    label = ["I"] * n
    label[n - 1 - i] = label[n - 1 - j] = "Z"
    terms.append(("".join(label), -0.5))
C = SparsePauliOp.from_list(terms + [("I" * n, 0.5 * len(edges))])


def cut(bits):
    return sum(bits[i] != bits[j] for i, j in edges)


best_cut = max(cut(b) for b in itertools.product((0, 1), repeat=n))
print("max cut", best_cut)

est = StatevectorEstimator()                           # exact mode


def expected_cut(x, p):
    qc = qaoa_circuit(x[:p], x[p:])
    return float(est.run([(qc, C)]).result()[0].data.evs)


def p_optimal(x, p):
    probs = Statevector(qaoa_circuit(x[:p], x[p:])).probabilities_dict()
    return sum(pr for s, pr in probs.items() if cut([int(c) for c in s[::-1]]) == best_cut)


print("exact: angles all zero, expected cut", round(expected_cut(np.zeros(2), 1), 3))
for p in (1, 2, 3):
    runs = [minimize(lambda x: -expected_cut(x, p),
                     np.random.default_rng(s).uniform(0, np.pi, 2 * p),
                     method="COBYLA", options={"maxiter": 400}) for s in range(8)]
    best = min(runs, key=lambda r: r.fun)
    print("exact: QAOA p", p, "expected cut", round(-best.fun, 3),
          "P(optimal cut)", round(p_optimal(best.x, p), 3))
