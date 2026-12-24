"""The oracle, slowly: four one-bit functions, phase kickback and Deutsch's algorithm.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python deutsch_step_by_step.py
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

NAMES = ("always 0", "always 1", "same as x", "NOT x")


def oracle(name):
    """XOR f(x) into y. Qubit 0 holds x, qubit 1 holds y."""
    qc = QuantumCircuit(2)
    if name == "always 1":
        qc.x(1)
    elif name == "same as x":
        qc.cx(0, 1)
    elif name == "NOT x":
        qc.cx(0, 1)
        qc.x(1)
    return qc                                   # "always 0" is an empty box


def read_y(name, x, y=0):
    """Call the box once on a basis input and return the y bit that comes out."""
    qc = QuantumCircuit(2)
    if x:
        qc.x(0)
    if y:
        qc.x(1)
    qc.compose(oracle(name), inplace=True)
    label = max(Statevector(qc).probabilities_dict().items(), key=lambda kv: kv[1])[0]
    return int(label[0])                        # label is written y then x


for name in NAMES:
    print(f"{name:10s} f(0) = {read_y(name, 0)}   f(1) = {read_y(name, 1)}")


def deutsch(name):
    """One call. Returns the probability that the x qubit reads 1."""
    qc = QuantumCircuit(2)
    qc.x(1)                                     # y starts at 1
    qc.h(0)                                     # x becomes |+>
    qc.h(1)                                     # y becomes |->
    qc.compose(oracle(name), inplace=True)      # the only call
    qc.h(0)
    return float(Statevector(qc).probabilities([0])[1])


def signs(name):
    """Signs on x = 0 and x = 1 after the call, with y in |->."""
    qc = QuantumCircuit(2)
    qc.x(1); qc.h(0); qc.h(1)
    qc.compose(oracle(name), inplace=True)
    amps = Statevector(qc).data.real
    return ["+" if amps[i] > 0 else "-" for i in (0, 1)]     # the y = 0 half


for name in NAMES:
    print(f"{name:10s} signs {signs(name)}   P(read 1) = {round(deutsch(name), 3)}")

# a superposed input with y = 0: one run, one reading, one of the two answers
qc = QuantumCircuit(2)
qc.h(0)
qc.compose(oracle("NOT x"), inplace=True)
print("y = 0, x superposed:", {str(k): round(float(v), 3) for k, v in Statevector(qc).probabilities_dict().items()})
