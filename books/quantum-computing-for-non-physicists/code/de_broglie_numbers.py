"""de Broglie wavelengths, photon momentum and the duality relation, from exact constants.

Reproduces the numbers worked in the Physics World section on matter waves:
the electron-through-100-volts and baseball wavelengths, the photon relations
E = h f and p = h/lambda = h f / c, the wave number, the electron-to-proton
ratio at a fixed voltage, and the two-path relation P^2 + V^2 = 1.
Constants are the exact SI values (2019 redefinition) except the particle masses.
"""
import math

h = 6.62607015e-34       # J s, exact
c = 299792458.0          # m/s, exact
e = 1.602176634e-19      # C, exact
hbar = h / (2 * math.pi)
m_e = 9.1093837015e-31   # kg
m_p = 1.67262192369e-27  # kg


def wavelength_from_momentum(p):
    return h / p


def momentum_through_volts(m, volts):
    """Non-relativistic momentum of a charge e accelerated through `volts`."""
    return math.sqrt(2 * m * e * volts)


# Electron through 100 V
p_e = momentum_through_volts(m_e, 100.0)
lam_e = wavelength_from_momentum(p_e)
print(f"electron, 100 V: p = {p_e:.3e} kg m/s, lambda = {lam_e:.3e} m")

# Baseball
p_b = 0.145 * 40.0
lam_b = wavelength_from_momentum(p_b)
print(f"baseball: p = {p_b:.2f} kg m/s, lambda = {lam_b:.3e} m")
print(f"baseball at 0.001 m/s: lambda = {wavelength_from_momentum(0.145 * 0.001):.3e} m "
      f"(factor {40.0 / 0.001:.0f} longer)")

# Proton through the same voltage
p_p = momentum_through_volts(m_p, 100.0)
lam_p = wavelength_from_momentum(p_p)
print(f"proton, 100 V: lambda = {lam_p:.3e} m, electron/proton ratio = {lam_e / lam_p:.1f}, "
      f"sqrt(mass ratio) = {math.sqrt(m_p / m_e):.1f}")

# Photon: three routes to the same momentum
wl = 650e-9  # a red photon, 650 nm
f = c / wl
E = h * f
print(f"photon 650 nm: f = {f:.3e} Hz, E = {E:.3e} J = {E / e:.2f} eV")
print(f"  p = h/lambda = {h / wl:.3e}, p = h f / c = {h * f / c:.3e}, p = E/c = {E / c:.3e} kg m/s")
assert math.isclose(h / wl, h * f / c) and math.isclose(h / wl, E / c)

# Wave number and angular frequency forms
k = 2 * math.pi / lam_e
print(f"electron 100 V: k = {k:.3e} 1/m, p/hbar = {p_e / hbar:.3e} 1/m")
assert math.isclose(k, p_e / hbar)

# Matter wavelength versus a typical crystal spacing (about 0.2 nm)
print(f"electron wavelength / 0.2 nm spacing = {lam_e / 0.2e-9:.2f}")

# A helium atom at thermal speed (non-relativistic, speed from (3/2) kT, T = 300 K)
kB = 1.380649e-23
m_he = 6.6464731e-27
v_he = math.sqrt(3 * kB * 300 / m_he)
print(f"helium atom, 300 K: v = {v_he:.0f} m/s, lambda = {h / (m_he * v_he):.3e} m")

# Two-path relation: P^2 + V^2 = 1 for a pure state with unequal path weights
for p1 in (0.5, 0.9, 1.0):
    p2 = 1 - p1
    V = 2 * math.sqrt(p1 * p2)   # fringe visibility with no which-path marker
    P = abs(p1 - p2)             # predictability
    print(f"weights {p1:.1f}/{p2:.1f}: V = {V:.2f}, P = {P:.2f}, P^2 + V^2 = {P * P + V * V:.2f}")
    assert math.isclose(P * P + V * V, 1.0)
