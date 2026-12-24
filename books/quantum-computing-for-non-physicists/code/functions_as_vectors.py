"""A function is a vector, and an operator acts on functions.

Run with the pinned environment (book/environment.yml). Every number quoted in the sections
'From a Wave to a List' (The State as a Vector) and 'What an Operator Is' (Observables, Mixed States,
Noise and Error Correction) comes from this script. The chapters print no code; this file is the
optional check. Only numpy and scipy are used.
"""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal

np.set_printoptions(precision=4, suppress=True)


def integral(f, a=0.0, b=1.0):
    return quad(f, a, b, epsabs=1e-12, epsrel=1e-12, limit=200)[0]


# ------------------------------------------------ a wave function on [0, 1], and its length
def psi_raw(x):
    return x * (1.0 - x)


NORM2 = integral(lambda x: psi_raw(x) ** 2)
print("integral of |x(1-x)|^2 on [0,1] =", NORM2, " (1/30 =", 1 / 30, ")")
SCALE = np.sqrt(1.0 / NORM2)
print("scale factor sqrt(30) =", SCALE)


def psi(x):
    return SCALE * psi_raw(x)


print("normalized: integral of |psi|^2 =", integral(lambda x: psi(x) ** 2))
print("probability in 0 < x < 0.25 =", integral(lambda x: psi(x) ** 2, 0.0, 0.25))
print("probability in 0.25 < x < 0.75 =", integral(lambda x: psi(x) ** 2, 0.25, 0.75))

# ------------------------------------------------ the same state as a countable list
def u(n, x):
    """The n-th sine wave on [0,1], normalized: sqrt(2) sin(n pi x)."""
    return np.sqrt(2.0) * np.sin(n * np.pi * x)


N_MAX = 25
coef = np.array([integral(lambda x, n=n: u(n, x) * psi(x)) for n in range(1, N_MAX + 1)])
print("\nSine-wave coefficients c_n = <u_n|psi>, n = 1..9:")
for n in range(1, 10):
    exact = 4 * np.sqrt(60) / (n * np.pi) ** 3 if n % 2 == 1 else 0.0
    print(f"  n={n}: c_n = {coef[n - 1]: .6f}   closed form {exact: .6f}   |c_n|^2 = {coef[n - 1] ** 2:.6f}")
print("even coefficients all zero:", bool(np.allclose(coef[1::2], 0.0, atol=1e-9)))
print("sum of |c_n|^2, n <= 25 =", float(np.sum(coef ** 2)), " (the length rule: 1)")
print("probability on the first wave alone =", coef[0] ** 2)
print("probability on the first two nonzero waves (n=1, 3) =", coef[0] ** 2 + coef[2] ** 2)

xs = np.linspace(0.0, 1.0, 1001)
for terms in (1, 2, 3):
    approx = sum(coef[2 * k] * u(2 * k + 1, xs) for k in range(terms))
    print(f"  rebuilt from {terms} odd wave(s): largest gap from psi = {np.max(np.abs(approx - psi(xs))):.5f}")

# a sharp-cornered function needs far more numbers
tri = lambda x: np.sqrt(12.0) * np.minimum(x, 1 - x)  # tent, normalized
print("\ntent function, integral of |tent|^2 =", integral(lambda x: tri(x) ** 2, 0, 0.5) + integral(lambda x: tri(x) ** 2, 0.5, 1))
ct = np.array([integral(lambda x, n=n: u(n, x) * tri(x), 0, 0.5) + integral(lambda x, n=n: u(n, x) * tri(x), 0.5, 1)
               for n in range(1, 12)])
print("  probability on the first wave =", ct[0] ** 2, " on the first three nonzero waves =", ct[0] ** 2 + ct[2] ** 2 + ct[4] ** 2)

# ------------------------------------------------ the position list: values at points
print("\nValues at points: a list with a finer and finer index")
for n_pts in (4, 16, 64, 1024):
    x_mid = (np.arange(n_pts) + 0.5) / n_pts
    v = psi(x_mid)
    print(f"  {n_pts:5d} points: sum |psi_i|^2 * spacing = {np.sum(np.abs(v) ** 2) / n_pts:.6f}")

# ------------------------------------------------ complex amplitude: phase is invisible in the density
phase = lambda x: np.exp(1j * 8 * np.pi * x)
dens_a = integral(lambda x: abs(psi(x)) ** 2)
dens_b = integral(lambda x: abs(psi(x) * phase(x)) ** 2)
print("\nmultiplying psi by exp(i 8 pi x): density integral", dens_a, "->", dens_b)
print("  yet <u_1|psi e^{i8pi x}> has modulus", abs(integral(lambda x: u(1, x) * np.real(psi(x) * phase(x)))
      + 1j * integral(lambda x: u(1, x) * np.imag(psi(x) * phase(x)))), "(was", coef[0], ")")

# ------------------------------------------------ position and momentum are two lists of one state
print("\nNarrow in position, wide in momentum (Gaussian, hbar = 1):")
xg = np.linspace(-60, 60, 2 ** 14)
dx = xg[1] - xg[0]
for sigma in (0.5, 2.0):
    g = np.exp(-xg ** 2 / (4 * sigma ** 2))
    g = g / np.sqrt(np.sum(np.abs(g) ** 2) * dx)
    p = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(xg.size, d=dx))
    phi = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(g))) * dx / np.sqrt(2 * np.pi)
    dp = p[1] - p[0]
    sx = np.sqrt(np.sum(xg ** 2 * np.abs(g) ** 2) * dx)
    sp = np.sqrt(np.sum(p ** 2 * np.abs(phi) ** 2) * dp)
    print(f"  sigma_x = {sx:.4f}   sigma_p = {sp:.4f}   product = {sx * sp:.4f}   norms {np.sum(np.abs(g)**2)*dx:.4f}, {np.sum(np.abs(phi)**2)*dp:.4f}")

# ------------------------------------------------ the spin factor: a column of functions
a_up, a_down = 0.6, 0.8j
print("\nA column of two functions: (0.6 psi(x), 0.8i psi(x))")
p_up = integral(lambda x: abs(a_up * psi(x)) ** 2)
p_down = integral(lambda x: abs(a_down * psi(x)) ** 2)
print("  probability spin up =", p_up, " spin down =", p_down, " total =", p_up + p_down)

# ================================================= operators on functions
print("\n--- Operators ---")
h = 1e-5
f = lambda t: np.exp(0.7 * t)
for t in (-0.4, 0.3, 1.1):
    d = (f(t + h) - f(t - h)) / (2 * h)
    print(f"d/dx exp(0.7 x) at x={t}: {d:.6f}   0.7 * exp(0.7 x) = {0.7 * f(t):.6f}")

# order of operations: differentiate then reflect against reflect then differentiate, on f(x) = x^2
fx = lambda t: t ** 2
x0 = 0.7
diff_then_reflect = (lambda t: (fx(t + h) - fx(t - h)) / (2 * h))(-x0)           # reflect applied to f'
reflect_then_diff = (lambda t: ((fx(-(t + h))) - (fx(-(t - h)))) / (2 * h))(x0)  # derivative of f(-x)
print(f"x^2 at x={x0}: differentiate then reflect = {diff_then_reflect:.4f}, reflect then differentiate = {reflect_then_diff:.4f}")

# not linear: squaring
print("squaring is not linear: (1+1)^2 =", (1 + 1) ** 2, " but 1^2 + 1^2 =", 1 ** 2 + 1 ** 2)

# reflection: even and odd functions
ev = lambda t: np.cos(3 * t)
od = lambda t: np.sin(3 * t)
tt = np.linspace(-1, 1, 5)
print("reflect cos(3x): eigenvalue +1:", bool(np.allclose(ev(-tt), +ev(tt))),
      "  reflect sin(3x): eigenvalue -1:", bool(np.allclose(od(-tt), -od(tt))))

# d^2/dx^2 on the sine waves
print("\nd^2/dx^2 applied to sin(n pi x) divided by sin(n pi x), at x = 0.3, using a finite difference:")
for n in (1, 2, 3):
    s = lambda t, n=n: np.sin(n * np.pi * t)
    xx = 0.3
    d2 = (s(xx + 1e-3) - 2 * s(xx) + s(xx - 1e-3)) / 1e-6
    print(f"  n={n}: {d2 / s(xx):9.4f}   -(n pi)^2 = {-(n * np.pi) ** 2:9.4f}")

# the same operator as a table: second difference matrix with both ends held at zero
M = 400
hh = 1.0 / (M + 1)
diag = np.full(M, 2.0) / hh ** 2
off = np.full(M - 1, -1.0) / hh ** 2
evals, evecs = eigh_tridiagonal(diag, off)
print("\nThe table for -d^2/dx^2 on", M, "grid points; lowest eigenvalues against (n pi)^2:")
grid = np.arange(1, M + 1) * hh
for n in (1, 2, 3):
    exact = (n * np.pi) ** 2
    vec = evecs[:, n - 1]
    wave = np.sqrt(2.0 * hh) * np.sin(n * np.pi * grid)
    if np.dot(vec, wave) < 0:
        vec = -vec
    print(f"  n={n}: eigenvalue {evals[n - 1]:9.4f}   (n pi)^2 = {exact:9.4f}   largest entry gap from the sine wave = {np.max(np.abs(vec - wave)):.2e}")
print("  eigenvectors orthonormal:", bool(np.allclose(evecs.T @ evecs, np.eye(M), atol=1e-8)))

# the energy question on the state psi: eigenvalues proportional to n^2
print("\nEnergy question on psi (energies proportional to n^2): probabilities")
for n in (1, 3, 5):
    print(f"  n={n}: {coef[n - 1] ** 2:.6f}")
mean_n2 = float(np.sum((np.arange(1, N_MAX + 1) ** 2) * coef ** 2))
print("  expectation of n^2 =", mean_n2, "  directly: integral of |psi'|^2 / pi^2 =",
      integral(lambda x: (SCALE * (1 - 2 * x)) ** 2) / np.pi ** 2)

# a rule's eigenfunction outside the domain: cos(pi x) is an eigenfunction of d^2/dx^2 but does not vanish at the ends
print("\ncos(pi x) at the ends:", np.cos(0.0), np.cos(np.pi), "(a sine wave gives 0 and 0)")
