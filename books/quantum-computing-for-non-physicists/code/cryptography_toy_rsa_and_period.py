"""Cryptography case study: a toy RSA lock, the period step as a circuit, the finishing step,
the cost of simulating the attack on the toy lock, and the scaling table.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python cryptography_toy_rsa_and_period.py

Result labels: the lock and finishing arithmetic are exact integers; the period-finding counts are
"shots" from AerSimulator (an ideal simulator). Nothing here ran on a device.
"""
import math
from math import gcd
from fractions import Fraction
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit_aer import AerSimulator

# 1. the toy lock: raising to a power on a clock of size N, with a way back on the clock of size phi
p, q = 61, 53
N = p * q                          # 3233: published
phi = (p - 1) * (q - 1)            # 3120: secret, needs p and q
e = 17                             # public exponent, coprime to phi
d = pow(e, -1, phi)                # 2753: the private key, an inverse on the clock of size phi
print(N, phi, d, (e * d) % phi)    # 3233 3120 2753 1

m = 65                             # a message, as a number below N
c = pow(m, e, N)                   # lock it with the public key
print(c, pow(c, d, N))             # 2790 65: unlocked with the private key
print(pow(m, -1, N))               # 1144: undoing a multiplication needs no secret at all


# 2. the classical finishing step: from a period r to two factors of N
def finish(a, r, N):
    x = pow(a, r // 2, N)
    return gcd(x - 1, N), gcd(x + 1, N)


# 3. the quantum step, small enough to simulate: the period of 2^x mod 15
def mulmod(a, N, nq=4):            # |x> -> |a*x mod N>, a permutation matrix on nq qubits
    U = np.zeros((2 ** nq, 2 ** nq))
    for x in range(2 ** nq):
        U[(a * x) % N if x < N else x, x] = 1
    return U


Ns, a, t = 15, 2, 4               # t counting qubits, 4 work qubits holding a number below 16
qc = QuantumCircuit(t + 4, t)
qc.x(t)                            # work register starts at 1
qc.h(range(t))
for k in range(t):
    cu = UnitaryGate(mulmod(pow(a, 2 ** k, Ns), Ns)).control(1)
    qc.append(cu, [k] + list(range(t, t + 4)))
qc.append(QFTGate(t).inverse(), range(t))
qc.measure(range(t), range(t))

sim = AerSimulator(seed_simulator=5)
counts = sim.run(transpile(qc, sim), shots=1000).result().get_counts()
reads = {int(s, 2): c for s, c in sorted(counts.items())}
print("counting register:", reads)                      # values 0, 4, 8, 12 near 250 each
candidates = sorted({Fraction(y, 2 ** t).limit_denominator(Ns).denominator for y in reads})
r = next(r for r in candidates if pow(a, r, Ns) == 1)   # smallest candidate that really is a period
print("candidate periods:", candidates, "-> r =", r, " factors:", finish(a, r, Ns))


# 4. the same finishing step on the toy lock, with the period found by brute force
def order(a, N):
    r, x = 1, a % N
    while x != 1:
        x, r = (x * a) % N, r + 1
    return r


for a in (3, 5, 7, 2):
    r = order(a, N)
    if r % 2 == 0:
        print(a, r, *finish(a, r, N))     # 3 260 61 53 / 5 780 61 53 / 7 780 53 61 / 2 780 1 3233

# 5. what the circuit of step 3 would cost at the size of the toy lock
k = N.bit_length()                 # 12 bits
qubits = k + 2 * k                 # work register plus 2k counting qubits
print(k, "bit modulus:", qubits, "qubits,", round(16 * 2 ** qubits / 1e12, 1), "terabytes of amplitudes")

# 6. scaling: relative gates (cube of key length), relative qubits (linear), and the work the best
#    classical method needs, from the number field sieve's cost formula with lower-order terms dropped
for bits in (512, 1024, 2048, 4096):
    ln_n = bits * math.log(2)
    work = (64 / 9) ** (1 / 3) * ln_n ** (1 / 3) * math.log(ln_n) ** (2 / 3) / math.log(2)
    print(bits, round((bits / 2048) ** 3, 3), bits / 2048, "classical work about 2^%d" % round(work))

# 7. Grover against a symmetric key: about half the bits remain
for kb in (128, 256):
    print(kb, "bit key: classical brute force 2^%d, Grover about 2^%d" % (kb, kb // 2))
