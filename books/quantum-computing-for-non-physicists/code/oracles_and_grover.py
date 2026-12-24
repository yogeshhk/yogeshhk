"""Oracles: phase kickback, Deutsch-Jozsa, Bernstein-Vazirani, Grover, amplitude amplification.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python oracles_and_grover.py
"""
import math
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=5)


def phase_oracle(f, n):
    """sign (-1)^f(x) on each basis state x (x is the integer q_{n-1}...q_0)."""
    return DiagonalGate([(-1) ** f(x) for x in range(2 ** n)])


def run(qc, shots=1000):
    qc = qc.copy()
    qc.measure_all()
    return sim.run(qc, shots=shots).result().get_counts()


# --- bit-flip oracle and phase kickback: f(x1,x2) = x1 AND x2 via Toffoli, target prepared in |->
qc = QuantumCircuit(3)
qc.h([0, 1])               # inputs in superposition
qc.x(2); qc.h(2)           # target = |->
qc.ccx(0, 1, 2)            # bit-flip oracle for AND
sv = Statevector(qc)
print("exact amplitudes:", np.round(sv.data.real, 3))   # + + + - then - - - +
# reduce: amplitude pattern on inputs (target stays |->)
amps = np.array([sv.data[i] for i in range(8) if (i >> 2) & 1 == 0]) * np.sqrt(2)
print("kickback signs on inputs x=00,01,10,11 (q1 q0):", np.round(amps.real * 2, 2))

# --- a real oracle for the parity function: three Z gates equal the tabulated phase oracle
from qiskit.quantum_info import Operator
by_gates = QuantumCircuit(3)
by_gates.z([0, 1, 2])
print("parity oracle by gates equals tabulated:",
      np.allclose(Operator(by_gates).data,
                  Operator(phase_oracle(lambda x: bin(x).count("1") % 2, 3)).data))

# --- Deutsch-Jozsa, n = 3
n = 3
for name, f in (("constant", lambda x: 0), ("balanced parity", lambda x: bin(x).count("1") % 2),
                ("balanced half", lambda x: 1 if x >= 4 else 0)):
    c = QuantumCircuit(n)
    c.h(range(n))
    c.append(phase_oracle(f, n), range(n))
    c.h(range(n))
    print("DJ", name, run(c, 200))

# --- Bernstein-Vazirani, s = 110
s = 0b110
c = QuantumCircuit(n)
c.h(range(n))
c.append(phase_oracle(lambda x: bin(x & s).count("1") % 2, n), range(n))
c.h(range(n))
print("BV s=110:", run(c, 200))

# --- Grover N=8, two marked items 010 and 101 (integers 2 and 5)
marked = {0b010, 0b101}
def grover(k, marked=marked):
    qc = QuantumCircuit(3)
    qc.h(range(3))
    for _ in range(k):
        qc.append(phase_oracle(lambda x: 1 if x in marked else 0, 3), range(3))
        qc.h(range(3))
        qc.append(phase_oracle(lambda x: 1 if x == 0 else 0, 3), range(3))   # flips |000>
        qc.h(range(3))
        qc.global_phase += math.pi    # diffusion = 2|s><s| - I up to a global sign
    return qc
for k in (0, 1, 2, 3):
    p = Statevector(grover(k)).probabilities_dict()
    print("exact: k", k, "P(marked, together) =",
          round(sum(p.get(format(m, "03b"), 0) for m in marked), 4))
print("shots: counts k=1", run(grover(1), 1000))

# one marked item among eight (the Bridge's case), for the sentence that compares the two
p1 = Statevector(grover(2, {0b010})).probabilities_dict()
print("exact: one marked, k=2, P(010) =", round(p1.get("010", 0), 4))
p1 = Statevector(grover(1, {0b010})).probabilities_dict()
print("exact: one marked, k=1, P(010) =", round(p1.get("010", 0), 4))

# amplitude table for N=8, two marked
amp = np.full(8, 1 / math.sqrt(8))
mk = sorted(marked)
for it in range(1, 3):
    for m in mk:
        amp[m] *= -1
    print("after oracle", it, round(amp[mk[0]], 3), round(amp[0], 3))
    amp = 2 * amp.mean() - amp
    print("after diffusion", it, round(amp[mk[0]], 3), round(amp[0], 3),
          "P(marked, together)", round(sum(amp[m] ** 2 for m in mk), 4))

# amplitude amplification
for p in (0.5, 0.1, 0.01, 0.0001):
    th = math.asin(math.sqrt(p))
    k = round(math.pi / (4 * th) - 0.5)
    print("p", p, "classical repeats ~", round(1 / p), " quantum rounds", k, "success", round(math.sin((2 * k + 1) * th) ** 2, 4))

# classical query counts for DJ
for n in (3, 10, 20):
    print("n", n, "deterministic classical worst case", 2 ** (n - 1) + 1)


# --- a formula as an oracle: satisfiability (book: "A Formula as an Oracle: Satisfiability")
from qiskit import transpile

# variables 0..3 are Ana, Ben, Chen, Dev; a literal is (variable, value that makes it true)
clauses = [[(0, 1), (1, 1)],      # Ana or Ben
           [(0, 0), (2, 1)],      # not Ana, or Chen
           [(1, 0), (3, 0)],      # not Ben, or not Dev
           [(2, 0), (3, 1)]]      # not Chen, or Dev
n, m = 4, len(clauses)            # 4 variable qubits, 4 helper qubits


def clause_gate(qc, lits, helper):
    flips = [v for v, want in lits if want == 1]
    for v in flips:
        qc.x(v)                                   # now a false literal reads 1
    qc.mcx([v for v, _ in lits], helper)          # helper = AND of the false literals
    qc.x(helper)                                  # helper = the clause is true
    for v in flips:
        qc.x(v)


def oracle(uncompute=True):
    compute = QuantumCircuit(n + m)
    for j, lits in enumerate(clauses):
        clause_gate(compute, lits, n + j)
    qc = compute.copy()
    last = n + m - 1
    qc.h(last); qc.mcx(list(range(n, last)), last); qc.h(last)   # sign flip if all helpers are 1
    if uncompute:
        qc.compose(compute.inverse(), inplace=True)              # uncompute the helpers
    return qc


def diffusion(qc):
    qc.h(range(n)); qc.x(range(n))
    qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
    qc.x(range(n)); qc.h(range(n))


def search(rounds, uncompute=True):
    qc = QuantumCircuit(n + m)
    qc.h(range(n))
    for _ in range(rounds):
        qc.compose(oracle(uncompute), inplace=True)
        diffusion(qc)
    return qc


truth = [all(any(((x >> v) & 1) == w for v, w in c) for c in clauses) for x in range(2 ** n)]
solutions = [x for x in range(2 ** n) if truth[x]]
print([format(x, "04b") for x in solutions])     # ['0010', '1101']
for k in range(4):
    p = Statevector(search(k)).probabilities(list(range(n)))     # exact, variable qubits only
    print(k, round(float(sum(p[x] for x in solutions)), 3))
# 0 0.125   1 0.781   2 0.945   3 0.33
p = Statevector(search(2, uncompute=False)).probabilities(list(range(n)))
print("without uncompute, 2 rounds:", round(float(sum(p[x] for x in solutions)), 3))   # 0.459


def anf(truth_table):                  # Moebius transform: one pass per variable
    a = np.array(truth_table, dtype=int)
    for i in range(n):
        for x in range(2 ** n):
            if x & (1 << i):
                a[x] ^= a[x ^ (1 << i)]
    return a                           # a[s] = 1: the AND of the variables in set s is a term


terms = [s for s in range(2 ** n) if anf(truth)[s]]
print(len(terms))                      # 8 product terms


def anf_oracle():
    qc = QuantumCircuit(n + 1)
    for s in terms:
        vs = [v for v in range(n) if (s >> v) & 1]
        qc.mcx(vs, n) if vs else qc.x(n)
    return qc


def search_anf(rounds):
    qc = QuantumCircuit(n + 1)
    qc.h(range(n))
    qc.x(n); qc.h(n)                   # target in |->, so the flip is a sign (kickback)
    for _ in range(rounds):
        qc.compose(anf_oracle(), inplace=True)
        diffusion(qc)
    return qc


for k in (1, 2):
    p = Statevector(search_anf(k)).probabilities(list(range(n)))
    print("ANF", k, round(float(sum(p[x] for x in solutions)), 3))          # 0.781, 0.945

basis = ["cx", "rz", "sx", "x"]
for name, circ in (("clauses", oracle()), ("ANF", anf_oracle())):
    t = transpile(circ, basis_gates=basis, optimization_level=1)
    print(name, t.num_qubits, "qubits,", t.count_ops().get("cx", 0), "CNOTs, depth", t.depth())
# clauses 8 qubits, 62 CNOTs, depth 84
# ANF 5 qubits, 73 CNOTs, depth 136

# a fifth rule, "Ana comes": one solution among sixteen, three rounds
clauses.append([(0, 1)])
m = len(clauses)
truth5 = [all(any(((x >> v) & 1) == w for v, w in c) for c in clauses) for x in range(2 ** n)]
sol5 = [x for x in range(2 ** n) if truth5[x]]
for k in (1, 2, 3):
    p = Statevector(search(k)).probabilities(list(range(n)))
    print("five rules", k, round(float(sum(p[x] for x in sol5)), 3))        # 0.473, 0.908, 0.961


# --- any function becomes a gate (book: "Any Function Becomes a Gate")
from qiskit.quantum_info import Operator


def xor_oracle(f, n):
    qc = QuantumCircuit(n + 1)                    # qubits 0..n-1 hold x, qubit n holds y
    for x in range(2 ** n):
        if f(x):
            qc.mcx(list(range(n)), n, ctrl_state=x)    # fires only when the inputs read x
    return qc


OR = lambda x: int((x & 1) or ((x >> 1) & 1))     # not reversible by itself: 3 inputs give 1
U = Operator(xor_oracle(OR, 2)).data
print(np.allclose(U @ U, np.eye(8)), np.allclose(U.conj().T @ U, np.eye(8)))   # True True
for i in (0b001, 0b100, 0b101):                   # (y, x1, x0) as one three-bit label
    print(format(i, "03b"), "->", format(int(np.argmax(U[:, i])), "03b"))
# 001 -> 101   (y = 0, OR = 1: y becomes 1)
# 100 -> 100   (y = 1, OR = 0: y stays 1)
# 101 -> 001   (y = 1, OR = 1: y becomes 0)
