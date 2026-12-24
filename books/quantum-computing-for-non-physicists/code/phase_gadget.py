"""The phase gadget: how exp(-i theta Z...Z) and any Pauli-string exponential becomes gates.

Run with the pinned environment (book/environment.yml). Every number quoted in the chapter
'Simulating Nature and Hybrid Loops' (the phase gadget subsection) comes from this script.
"""
import numpy as np
from scipy.linalg import expm
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, SparsePauliOp

np.set_printoptions(precision=4, suppress=True)

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron_string(label):
    """Matrix of a Pauli string in Qiskit order: the leftmost letter acts on the highest qubit."""
    out = np.array([[1]], dtype=complex)
    for ch in label:
        out = np.kron(out, PAULI[ch])
    return out


# ---------------------------------------------------------------- the two-qubit gadget
theta = 0.37
target = expm(-1j * theta * kron_string("ZZ"))

gadget = QuantumCircuit(2)
gadget.cx(0, 1)
gadget.rz(2 * theta, 1)          # Rz(phi) = exp(-i phi Z / 2), so Rz(2 theta) = exp(-i theta Z)
gadget.cx(0, 1)
print("CNOT, Rz(2 theta), CNOT equals exp(-i theta Z (x) Z):", np.allclose(Operator(gadget).data, target))

lib = QuantumCircuit(2)
lib.rzz(2 * theta, 0, 1)          # the library gate: rzz(phi) = exp(-i phi Z(x)Z / 2)
print("library rzz(2 theta) is the same matrix:", np.allclose(Operator(lib).data, target))

# What it does to the parity: the phase depends only on whether the two bits agree
diag = np.diag(Operator(gadget).data)
print("diagonal (|00>,|01>,|10>,|11>):", np.round(diag, 4))
print("agreeing bits get e^{-i theta}, differing bits get e^{+i theta}:",
      np.allclose(diag[[0, 3]], np.exp(-1j * theta)) and np.allclose(diag[[1, 2]], np.exp(1j * theta)))


# ---------------------------------------------------------------- longer strings: the parity ladder
def z_string_gadget(n, theta):
    qc = QuantumCircuit(n)
    for q in range(n - 1):
        qc.cx(q, n - 1)           # fold the parity of all bits onto the last qubit
    qc.rz(2 * theta, n - 1)
    for q in reversed(range(n - 1)):
        qc.cx(q, n - 1)           # unfold
    return qc


for n in (2, 3, 4, 5):
    qc = z_string_gadget(n, theta)
    ok = np.allclose(Operator(qc).data, expm(-1j * theta * kron_string("Z" * n)))
    two_q = qc.count_ops().get("cx", 0)
    print(f"Z^{n}: matches the exponential = {ok}; CNOT count = {two_q} (= 2(n-1) = {2 * (n - 1)})")


# ---------------------------------------------------------------- any Pauli string: change basis, apply the gadget, change back
def pauli_exponential(label, theta):
    """exp(-i theta P) for a Pauli string P, built as V^dagger (Z-gadget) V on the qubits where P is not I."""
    n = len(label)
    qc = QuantumCircuit(n)
    # label[0] is the highest qubit in Qiskit order
    active = [(n - 1 - i, ch) for i, ch in enumerate(label) if ch != "I"]
    for q, ch in active:
        if ch == "X":
            qc.h(q)
        elif ch == "Y":
            qc.sdg(q)
            qc.h(q)               # V = H Sdg maps Y to Z under conjugation
    qs = [q for q, _ in active]
    if len(qs) == 1:
        qc.rz(2 * theta, qs[0])
    else:
        for q in qs[:-1]:
            qc.cx(q, qs[-1])
        qc.rz(2 * theta, qs[-1])
        for q in reversed(qs[:-1]):
            qc.cx(q, qs[-1])
    for q, ch in active:
        if ch == "X":
            qc.h(q)
        elif ch == "Y":
            qc.h(q)
            qc.s(q)
    return qc


for label in ("XX", "YY", "XZ", "XYZ", "IZX", "YIY"):
    qc = pauli_exponential(label, theta)
    ok = np.allclose(Operator(qc).data, expm(-1j * theta * kron_string(label)))
    print(f"exp(-i theta {label}) built from basis changes and a gadget: {ok}; CNOTs = {qc.count_ops().get('cx', 0)}")

# ---------------------------------------------------------------- Break: leave out the closing CNOT
broken = QuantumCircuit(2)
broken.cx(0, 1)
broken.rz(2 * theta, 1)
Mb = Operator(broken).data
print("without the closing CNOT the matrix is diagonal:", np.allclose(Mb, np.diag(np.diag(Mb))),
      "; it differs from the exponential:", not np.allclose(Mb, target))

# ---------------------------------------------------------------- a cost layer and a Trotter step are strings of these
H = SparsePauliOp.from_list([("ZZI", 0.5), ("IZZ", 0.5), ("ZIZ", 0.5)])      # a 3-node triangle cost term
layer = QuantumCircuit(3)
gamma = 0.8
for i, j in ((0, 1), (1, 2), (0, 2)):
    layer.rzz(2 * gamma * 0.5, i, j)
exact = expm(-1j * gamma * H.to_matrix())
print("one QAOA-style cost layer is three gadgets and equals exp(-i gamma C):", np.allclose(Operator(layer).data, exact))
t = transpile(layer, basis_gates=["cx", "rz", "sx", "x"], optimization_level=0)
print("after translation to cx, rz, sx, x:", dict(t.count_ops()))
