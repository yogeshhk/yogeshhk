"""The Bridge: a half adder, a superposition run, and Grover on four and eight items.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python bridge_adder_and_grover.py
"""
import math
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

sim = AerSimulator(seed_simulator=3)

# half adder: a on q0, b on q1, sum overwrites q1 (b XOR a), carry on q2
def half_adder(qc):
    qc.ccx(0, 1, 2)    # carry = a AND b  (must come before b is overwritten)
    qc.cx(0, 1)        # sum = a XOR b

for a in (0, 1):
    for b in (0, 1):
        qc = QuantumCircuit(3)
        if a: qc.x(0)
        if b: qc.x(1)
        half_adder(qc)
        qc.measure_all()
        c = sim.run(qc, shots=10).result().get_counts()
        print("a", a, "b", b, "->", c)   # string is carry,sum,a

# superposition inputs
qc = QuantumCircuit(3)
qc.h([0, 1])
half_adder(qc)
sv = Statevector(qc)
print({k: round(v, 3) for k, v in sv.probabilities_dict().items()})
qc.measure_all()
print(sim.run(qc, shots=1000).result().get_counts())

# Grover N=4 marked |11>
g = QuantumCircuit(2)
g.h([0, 1])
print("start", np.round(Statevector(g).data, 3))
g.cz(0, 1)
print("after oracle", np.round(Statevector(g).data, 3))
g.h([0, 1]); g.x([0, 1]); g.cz(0, 1); g.x([0, 1]); g.h([0, 1])
print("after diffusion", np.round(Statevector(g).data, 3))

# Grover success probability vs iterations
for N in (4, 8, 16, 1024, 10**6):
    th = math.asin(1 / math.sqrt(N))
    k = int(round(math.pi / (4 * th) - 0.5))
    p = math.sin((2 * k + 1) * th) ** 2
    print("N", N, "iterations", k, "success", round(p, 4), "sqrtN", round(math.sqrt(N), 1))

# simulate N=8 with 2 iterations in numpy (reflection form)
N = 8
amp = np.full(N, 1 / math.sqrt(N))
marked = 5
for it in range(1, 5):
    amp[marked] *= -1
    amp = 2 * amp.mean() - amp
    print("N=8 iteration", it, "P(marked) =", round(amp[marked] ** 2, 4))

# run N=8 in Qiskit with 2 iterations (marked |101>)
def grover8(k):
    qc = QuantumCircuit(3)
    qc.h([0, 1, 2])
    for _ in range(k):
        # oracle: flip sign of |101> (q0=1,q1=0,q2=1): X on q1, then CCZ, then X on q1
        qc.x(1); qc.h(2); qc.ccx(0, 1, 2); qc.h(2); qc.x(1)
        # diffusion
        qc.h([0, 1, 2]); qc.x([0, 1, 2]); qc.h(2); qc.ccx(0, 1, 2); qc.h(2); qc.x([0, 1, 2]); qc.h([0, 1, 2])
    return qc
for k in (1, 2, 3):
    print("qiskit N=8 k", k, "P(101) =", round(Statevector(grover8(k)).probabilities_dict().get("101", 0), 4))
