"""From Circuit to Chip: routing cost, OpenQASM output, repetition code against the threshold.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python circuit_to_chip.py

The repetition code measures only the ancillas in the middle of the circuit and applies the repair
as a gate chosen by the syndrome (if_test). The data qubits are read at the very end only to score
the trial.
"""
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile, qasm3
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error, depolarizing_error

# 1) routing on a line 0-1-2-3
qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 3)            # far apart on a line
qc.cx(0, 2)
qc.measure_all()
line = CouplingMap([(0, 1), (1, 2), (2, 3)])
ring = CouplingMap([(0, 1), (1, 2), (2, 3), (3, 0)])
for name, cmap in (("line", line), ("ring", ring)):
    for lvl in (0, 1, 3):
        t = transpile(qc, coupling_map=cmap, basis_gates=["rz", "sx", "x", "cx"],
                      optimization_level=lvl, seed_transpiler=1)
        ops = dict(t.count_ops())
        print(name, "opt", lvl, "depth", t.depth(), "2q gates", ops.get("cx", 0))
t = transpile(qc, coupling_map=line, basis_gates=["rz", "sx", "x", "cx"],
              optimization_level=0, seed_transpiler=3)
print("line, seed 3, opt 0: depth", t.depth(), "2q gates", dict(t.count_ops()).get("cx", 0))
print("original ops", dict(qc.count_ops()), "depth", qc.depth())

# 2) openqasm of a bell circuit
b = QuantumCircuit(2, 2)
b.h(0); b.cx(0, 1); b.measure([0, 1], [0, 1])
tb = transpile(b, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
print(qasm3.dumps(tb))


# 3) repetition code: ancillas measured, repair applied as a gate chosen by the syndrome
def trial_circuit():
    d = QuantumRegister(3, "d")                # data qubits
    a = QuantumRegister(2, "a")                # ancillas
    syn = ClassicalRegister(2, "syn")          # the syndrome
    out = ClassicalRegister(3, "out")          # read at the very end, to score the trial
    c = QuantumCircuit(d, a, syn, out)
    c.cx(d[0], d[1]); c.cx(d[0], d[2])         # encode |0> as |000>
    for q in d:
        c.id(q)                                # the noisy step: a bit flip on each data qubit
    c.cx(d[0], a[0]); c.cx(d[1], a[0])         # ancilla 0 = parity of data 0 and 1
    c.cx(d[1], a[1]); c.cx(d[2], a[1])         # ancilla 1 = parity of data 1 and 2
    c.measure(a, syn)                          # only the ancillas are measured
    with c.if_test((syn, 0b01)):               # a0 a1 = 1 0: data qubit 0 flipped
        c.x(d[0])
    with c.if_test((syn, 0b11)):               # 1 1: data qubit 1
        c.x(d[1])
    with c.if_test((syn, 0b10)):               # 0 1: data qubit 2
        c.x(d[2])
    c.measure(d, out)                          # convenience: scoring only
    return c


def logical_error_rate(p, shots=40000, seed=1, cx_noise=0.0):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["id"])
    if cx_noise:
        nm.add_all_qubit_quantum_error(depolarizing_error(cx_noise, 2), ["cx"])
    sim = AerSimulator(noise_model=nm, seed_simulator=seed)
    c = transpile(trial_circuit(), basis_gates=["id", "cx", "x"], optimization_level=0)
    counts = sim.run(c, shots=shots).result().get_counts()
    bad = sum(v for key, v in counts.items() if key.split()[0] != "000")   # data left flipped
    return bad / shots


for p in (0.01, 0.05, 0.2, 0.4, 0.6):
    print("p", p, "logical", round(logical_error_rate(p), 4), "theory", round(3 * p**2 - 2 * p**3, 4))
print("p 0.1 logical", round(logical_error_rate(0.1), 4))
print("p 0.05 with cx noise 0.05:", round(logical_error_rate(0.05, cx_noise=0.05), 4))


# --- the circuit as a graph (book: "The Circuit as a Graph: Dependencies, Depth and What the
# Optimizer Removes")
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode
from qiskit.quantum_info import Operator

prog = QuantumCircuit(3)
prog.h(0); prog.cx(0, 1); prog.cx(1, 2); prog.h(2); prog.x(0)
dag = circuit_to_dag(prog)
print("depth", dag.depth(), "gates", dag.size())            # depth 4, gates 5
for i, layer in enumerate(dag.layers()):
    print(i, sorted(node.name for node in layer["graph"].op_nodes()))
# 0 ['h']   1 ['cx']   2 ['cx', 'x']   3 ['h']
print([n.name for n in dag.longest_path() if isinstance(n, DAGOpNode)])
# ['h', 'cx', 'cx', 'h']: the critical path; the X gate is off it

c = QuantumCircuit(2)
c.rz(0.3, 0); c.cx(0, 1); c.rz(0.4, 0); c.cx(0, 1); c.rz(0.5, 0)
for level in (0, 3):
    t = transpile(c, basis_gates=["rz", "sx", "x", "cx"], optimization_level=level)
    print(level, dict(t.count_ops()), "depth", t.depth())
# 0 {'rz': 3, 'cx': 2} depth 5       3 {'rz': 1} depth 1
print(Operator(c).equiv(Operator(t)))                       # True: the same operation

# predict, check, break: depth is the longest dependent chain, not the gate count
d3 = QuantumCircuit(3)
d3.h([0, 1, 2]); d3.cx(0, 1); d3.cx(1, 2)
print("three qubits, five gates: depth", d3.depth())        # 3
d4 = QuantumCircuit(4)
d4.h([0, 1, 2, 3]); d4.cx(0, 1); d4.cx(2, 3)
print("four qubits, six gates: depth", d4.depth())          # 2
