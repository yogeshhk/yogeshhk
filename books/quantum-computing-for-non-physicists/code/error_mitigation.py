"""Error mitigation: readout-error inversion and zero-noise extrapolation, and what they cost.

Run with the pinned environment (book/environment.yml). Sampled runs use a fixed seed. Every number quoted in
the chapter 'From Circuit to Chip' (the error-mitigation subsection) comes from this script. Noise here is a
simple model on a simulator, chosen so the answer is known; nothing is measured on a device.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(3)

# ---------------------------------------------------------------- 1. readout errors: measure the confusion, then undo it
p01, p10 = 0.05, 0.10                   # P(read 1 | prepared 0) and P(read 0 | prepared 1)
nm = NoiseModel()
nm.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
sim = AerSimulator(noise_model=nm, seed_simulator=17)
SHOTS = 20000


def p_one(qc):
    qc = qc.copy()
    qc.measure_all()
    counts = sim.run(transpile(qc, sim), shots=SHOTS).result().get_counts()
    return counts.get("1", 0) / SHOTS


# calibration: prepare |0> and |1>, see what the device reports
c0 = p_one(QuantumCircuit(1))
q1 = QuantumCircuit(1); q1.x(0)
c1 = p_one(q1)
M = np.array([[1 - c0, 1 - c1], [c0, c1]])       # column j: what is read when state j was prepared
print("calibrated confusion matrix (rows: read 0, read 1; columns: prepared 0, prepared 1):\n", M)

theta = 1.0
q = QuantumCircuit(1); q.ry(theta, 0)
true_p1 = np.sin(theta / 2) ** 2
raw_p1 = p_one(q)
raw = np.array([1 - raw_p1, raw_p1])
mitigated = np.linalg.solve(M, raw)
print(f"true P(1) = {true_p1:.4f}; read raw = {raw_p1:.4f}; after inverting the confusion matrix = {mitigated[1]:.4f}")

# ---------------------------------------------------------------- 2. zero-noise extrapolation by gate folding
lam = 0.03                                # each ry gate replaces the state by the maximally mixed state with probability lam
nm2 = NoiseModel()
nm2.add_all_qubit_quantum_error(depolarizing_error(lam, 1), ["ry"])
dsim = AerSimulator(noise_model=nm2, method="density_matrix")


def folded(theta, scale):
    """ry(theta) followed by (scale - 1) / 2 pairs ry(-theta) ry(theta): the same ideal answer, scale times the gates."""
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    for _ in range((scale - 1) // 2):
        qc.barrier()
        qc.ry(-theta, 0)
        qc.barrier()
        qc.ry(theta, 0)
    qc.save_density_matrix()
    return qc


def expect_z(theta, scale):
    rho = dsim.run(transpile(folded(theta, scale), dsim, optimization_level=0)).result().data()["density_matrix"].data
    return float(np.real(rho[0, 0] - rho[1, 1])), float(np.real(rho[0, 0]))   # <Z> and P(read 0)


ideal = np.cos(theta)
scales = [1, 3, 5]
E = [expect_z(theta, s)[0] for s in scales]
print(f"\nideal <Z> = {ideal:.4f}")
for s, e in zip(scales, E):
    print(f"noise scale {s}: <Z> = {e:.4f}   (ideal * (1 - lambda)^{s} = {ideal * (1 - lam) ** s:.4f})")
lin = (3 * E[0] - E[1]) / 2                                       # straight line through scales 1 and 3, read at 0
expo = float(np.exp(np.polyfit([1, 3, 5], np.log(E), 1)[1]))      # log-linear fit: assumes the decay is exponential
print(f"raw error {abs(E[0] - ideal):.4f};  linear extrapolation error {abs(lin - ideal):.4f};  exponential-fit extrapolation error {abs(expo - ideal):.6f}")

# ---------------------------------------------------------------- the price: variance with a finite number of shots
shots = 2000
p0 = [expect_z(theta, s)[1] for s in scales]


def estimate(p0_exact):
    """One experiment: sample 'shots' measurements at each scale and return the Z estimate at each."""
    return np.array([2 * rng.binomial(shots, p) / shots - 1 for p in p0_exact])


runs = np.array([estimate(p0) for _ in range(2000)])
raw_est = runs[:, 0]
zne_est = (3 * runs[:, 0] - runs[:, 1]) / 2
print(f"\nover 2000 repeats of a {shots}-shot experiment:")
print(f"raw:  mean {raw_est.mean():.4f}, standard deviation {raw_est.std():.4f}")
print(f"ZNE:  mean {zne_est.mean():.4f}, standard deviation {zne_est.std():.4f}  (ratio {zne_est.std() / raw_est.std():.2f}; the shots are triple counted)")
print("mean error: raw", round(abs(raw_est.mean() - ideal), 4), " ZNE", round(abs(zne_est.mean() - ideal), 4))

# ---------------------------------------------------------------- Predict, Check, Break
# Predict and check: a noise scale of 7 (three folds) under the same rule.
print("scale 7: <Z> =", round(expect_z(theta, 7)[0], 4), "  ideal * (1 - lambda)^7 =", round(ideal * (1 - lam) ** 7, 4))

# Break: too few shots. How often is the extrapolated value actually closer to the truth than the raw one?
for shots_b in (2000, 200):
    runs = np.array([[2 * rng.binomial(shots_b, p) / shots_b - 1 for p in p0] for _ in range(4000)])
    raw_b = runs[:, 0]
    zne_b = (3 * runs[:, 0] - runs[:, 1]) / 2
    closer = np.mean(np.abs(zne_b - ideal) < np.abs(raw_b - ideal))
    print(f"{shots_b:5d} shots per circuit: ZNE closer than raw in {closer * 100:.0f}% of runs; raw sd {raw_b.std():.3f}, ZNE sd {zne_b.std():.3f}")
