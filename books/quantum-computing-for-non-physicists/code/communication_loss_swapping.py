"""Communication case study: fibre loss, the repeaterless ceiling, the BB84 key fraction,
a BB84 link simulated from 50 to 250 km, and entanglement swapping.

Companion script for the book. Run with the pinned environment from the Setup appendix:
    python communication_loss_swapping.py

Result labels: the loss, ceiling and key-fraction numbers are exact formulas; the link table is
"shots" (the quantum step runs as circuits on AerSimulator, the loss and detector noise are
sampled around it); the swap fidelity is "exact" (it reads the state vector, which no device
allows).
"""
import math
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, state_fidelity, partial_trace
from qiskit_aer import AerSimulator

# 1. fibre loss
alpha = 0.2                        # decibels per kilometre, typical telecom fibre
for L in (10, 50, 100, 200, 300, 500):
    T = 10 ** (-alpha * L / 10)    # the fraction of photons that arrive
    print(L, "km:", f"{T:.1e}")

# 2. the ceiling for a link with nothing in between
for L in (50, 100, 200, 500):
    T = 10 ** (-alpha * L / 10)
    print(L, "km: at most", f"{-math.log2(1 - T):.1e}", "key bits per photon sent")


# 3. the BB84 key fraction 1 - 2 h(Q)
def h(x):
    return 0 if x in (0, 1) else -x * math.log2(x) - (1 - x) * math.log2(1 - x)


for Q in (0.01, 0.02, 0.05, 0.08, 0.11):
    print(Q, round(max(0, 1 - 2 * h(Q)), 3))

# 4. a BB84 link: loss and false clicks decide what arrives, circuits decide what is read
sim = AerSimulator(seed_simulator=1)
rng = np.random.default_rng(1)
PULSES, OPTICAL_ERROR, DARK = 10_000_000, 0.01, 1e-5   # chosen values, not a device's


def link(L):
    T = 10 ** (-alpha * L / 10)
    arrived = rng.binomial(PULSES, T)
    sifted = wrong = 0
    # one circuit for each (Alice bit, Alice basis, Bob basis); arrivals are split among the eight
    for combo, shots in enumerate(rng.multinomial(arrived, [1 / 8] * 8)):
        bit, a_basis, b_basis = combo >> 2, (combo >> 1) & 1, combo & 1
        if shots == 0 or a_basis != b_basis:
            continue                                   # bases differ: discarded when sifting
        qc = QuantumCircuit(1, 1)
        if bit:
            qc.x(0)
        if a_basis:
            qc.h(0)                                    # Alice sends in the Hadamard basis
        if b_basis:
            qc.h(0)                                    # Bob measures in the Hadamard basis
        qc.measure(0, 0)
        counts = sim.run(qc, shots=int(shots)).result().get_counts()
        read_wrong = counts.get(str(1 - bit), 0)
        read_wrong += rng.binomial(shots - read_wrong, OPTICAL_ERROR)   # misaligned optics
        sifted += shots
        wrong += read_wrong
    dark = rng.binomial(PULSES - arrived, DARK)         # false clicks: random bits, half survive sifting
    d_sift = rng.binomial(dark, 0.5)
    sifted += d_sift
    wrong += rng.binomial(d_sift, 0.5)
    Q = wrong / sifted if sifted else 0.5
    frac = max(0.0, 1 - 2 * h(Q))
    return T, sifted, Q, frac, sifted * frac / PULSES


print("km   sifted     QBER   key fraction   key/pulse   ceiling")
for L in (50, 100, 150, 200, 250):
    T, sifted, Q, frac, per_pulse = link(L)
    print(f"{L:3d}  {sifted:7d}  {Q:6.3f}  {frac:11.2f}  {per_pulse:10.1e}  {-math.log2(1 - T):.1e}")

# distance at which the expected error rate reaches 11 percent
T_cut = DARK * (0.5 - 0.11) / (0.11 - OPTICAL_ERROR)
print("cut-off about", round(-10 * math.log10(T_cut) / alpha), "km")

# 5. entanglement swapping: pairs A-B1 and B2-C, Bell measure B1,B2, then fix C
q = QuantumRegister(4)             # 0 = A, 1 = B (left half), 2 = B (right half), 3 = C
m0, m1 = ClassicalRegister(1), ClassicalRegister(1)
bq = QuantumCircuit(2)
bq.h(0)
bq.cx(0, 1)
bell = Statevector(bq)


def swap(corrected):
    qc = QuantumCircuit(q, m0, m1)
    qc.h(0); qc.cx(0, 1)                      # a Bell pair between A and B
    qc.h(2); qc.cx(2, 3)                      # a Bell pair between B and C
    qc.cx(1, 2); qc.h(1)                      # B's Bell measurement on its two halves
    qc.measure(1, m0); qc.measure(2, m1)
    if corrected:
        with qc.if_test((m1, 1)):
            qc.x(3)                           # C applies the correction B announces
        with qc.if_test((m0, 1)):
            qc.z(3)
    qc.save_statevector()
    return qc


for corrected in (True, False):
    by_outcome = {}
    for s in range(40):
        s_sim = AerSimulator(seed_simulator=s)
        r = s_sim.run(transpile(swap(corrected), s_sim), shots=1).result()
        outcome = list(r.get_counts())[0]                 # "m1 m0": B's two announced bits
        rho_AC = partial_trace(r.get_statevector(), [1, 2])
        by_outcome.setdefault(outcome, []).append(round(state_fidelity(rho_AC, bell), 3))
    print("corrections", "applied" if corrected else "removed",
          {k: min(v) for k, v in sorted(by_outcome.items())})
