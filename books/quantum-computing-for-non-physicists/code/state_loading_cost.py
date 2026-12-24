"""Loading classical data into amplitudes: what it costs.

Run with the pinned environment (book/environment.yml). Every number quoted in the chapter 'From Circuit
to Chip' (the data-loading subsection) comes from this script. Gate counts are for the pinned Qiskit
version and its default synthesis; read the trend, not the exact digits.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------- amplitude encoding of four numbers
data = np.array([1.0, 2.0, 3.0, 4.0])
amps = data / np.linalg.norm(data)                   # 4 numbers -> 2 qubits; amplitudes must be normalised
qc = QuantumCircuit(2)
qc.append(StatePreparation(amps), [0, 1])
sv = Statevector(qc).data
print("encoded amplitudes:", np.round(amps, 4))
print("circuit reproduces them exactly:", np.allclose(sv, amps))
print("probabilities on 00, 01, 10, 11:", np.round(np.abs(sv) ** 2, 4), " = data^2 / sum(data^2)")
# Qubit 0 is the low bit, so the amplitude order 00, 01, 10, 11 maps onto the data order: fine for this check.

# ---------------------------------------------------------------- the price: a generic vector against a structured one
basis = ["cx", "rz", "sx", "x"]
rng = np.random.default_rng(11)
print("\nqubits  numbers loaded  CNOTs for a random vector  growth per added qubit")
prev = None
for n in range(2, 9):
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    v /= np.linalg.norm(v)
    q1 = QuantumCircuit(n)
    q1.append(StatePreparation(v), range(n))
    t1 = transpile(q1, basis_gates=basis, optimization_level=1)
    c1 = t1.count_ops().get("cx", 0)
    ratio = "" if prev is None else f"x{c1 / prev:.2f}"
    print(f"{n:6d}  {2 ** n:14d}  {c1:25d}  {ratio}")
    prev = c1
# A generic vector costs about twice as many CNOTs for each added qubit, so about as many gates as numbers loaded.
# A vector with structure can be prepared with far fewer gates (a GHZ state costs n - 1 CNOTs), but the library's
# general routine does not look for structure; a hand-built circuit does.

ghz = QuantumCircuit(8)
ghz.h(0)
for q in range(7):
    ghz.cx(q, q + 1)
print("\nan 8-qubit GHZ state built by hand:", ghz.count_ops().get("cx", 0), "CNOTs for 256 amplitudes, 2 of them nonzero")

# ---------------------------------------------------------------- what the register holds afterwards
# Eight numbers in three qubits. The state is not a table: you cannot read entries back one at a time.
v = np.array([5, 1, 4, 2, 7, 3, 6, 8], dtype=float)
amps = v / np.linalg.norm(v)
q = QuantumCircuit(3)
q.append(StatePreparation(amps), range(3))
p = np.abs(Statevector(q).data) ** 2
print("\nthe eight numbers' squares, normalised:   ", np.round(v ** 2 / np.sum(v ** 2), 4))
print("probabilities in the register:            ", np.round(p, 4))
shots = 1000
draw = rng.choice(8, size=shots, p=p)
est = np.bincount(draw, minlength=8) / shots
print(f"estimates from {shots} measurements:        ", np.round(est, 4))
print("largest error in an estimated probability:", round(float(np.max(np.abs(est - p))), 4))

# Signs are invisible to a measurement in this basis: flip the sign of two entries and the probabilities do not move.
v2 = v * np.array([1, -1, 1, 1, -1, 1, 1, 1])
q2 = QuantumCircuit(3)
q2.append(StatePreparation(v2 / np.linalg.norm(v2)), range(3))
print("same probabilities after flipping two signs:", np.allclose(np.abs(Statevector(q2).data) ** 2, p))
