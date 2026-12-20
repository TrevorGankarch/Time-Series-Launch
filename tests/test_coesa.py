"""
Validation of ltdata.coesa against the published U.S. Standard Atmosphere 1976
table, plus internal-consistency checks.

Run:  PYTHONPATH=src python tests/test_coesa.py
"""
import sys
sys.path.insert(0, "src")

import numpy as np

from ltdata import coesa

FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


print("1. Internal consistency: does each layer's lapse-rate integration")
print("   reproduce the NEXT layer's published base pressure?")
# Recompute base pressures by integrating from sea level, ignoring the table.
recomputed = [coesa._PRES_BASE_PA[0]]
for i in range(1, len(coesa._GEOP_BASE_KM)):
    Hb, Tb, L = coesa._GEOP_BASE_KM[i - 1], coesa._TEMP_BASE_K[i - 1], coesa._LAPSE_K_PER_KM[i - 1]
    Hn = coesa._GEOP_BASE_KM[i]
    dH = (Hn - Hb) * 1000.0
    if L == 0.0:
        p = recomputed[-1] * np.exp(-coesa.G0 * dH / (coesa.R_STAR * Tb))
    else:
        Tn = Tb + L * (Hn - Hb)
        p = recomputed[-1] * (Tn / Tb) ** (-coesa.G0 / ((L * 1e-3) * coesa.R_STAR))
    recomputed.append(p)
recomputed = np.array(recomputed)
published = coesa._PRES_BASE_PA
rel = np.abs(recomputed / published - 1)
for i, h in enumerate(coesa._GEOP_BASE_KM):
    check(f"base pressure at {h:8.3f} km geopotential", rel[i] < 2e-3,
          f"computed {recomputed[i]:.6g} vs published {published[i]:.6g} ({rel[i]*100:.3f}%)")

print("\n2. Temperature layer bases match the published table")
for i, (h, t) in enumerate(zip(coesa._GEOP_BASE_KM, coesa._TEMP_BASE_K)):
    geom = coesa.geopotential_to_geometric_km(np.array([h])) * 1000.0
    _, T, _, _ = coesa.table(geom)
    check(f"T at {h:8.3f} km", abs(T[0] - t) / t < 1e-9, f"{T[0]:.3f} K vs {t:.3f} K")

print("\n3. Sea level values")
h, T, P, rho = coesa.table(0.0)
check("T0 = 288.15 K", abs(T - 288.15) < 1e-9)
check("P0 = 101325 Pa", abs(P - 101325.0) < 1e-9)
check("rho0 = 1.225 kg/m^3", abs(rho - 1.225) < 5e-4, f"got {rho:.6f}")

print("\n4. Regression: model output at intermediate geopotential altitudes.")
# These are NOT independent references - they are frozen outputs of the layer
# model validated in checks 1-3. They exist so a future edit that changes the
# physics fails loudly. The independent authority here is check 1 (all eight
# published COESA-1976 base pressures reproduced from sea level) and check 2
# (the published base-temperature / lapse-rate table, verified against
# en.wikipedia.org/wiki/U.S._Standard_Atmosphere on 2026-12-20).
REGRESSION = {
     5.000: dict(T=255.6500, P=54019.89,  rho=0.7361155),
    11.000: dict(T=216.6500, P=22632.04,  rho=0.3639176),
    20.000: dict(T=216.6500, P=5474.889,  rho=0.08803487),
    25.000: dict(T=221.6500, P=2511.022,  rho=0.0394658),
    30.000: dict(T=226.6500, P=1171.865,  rho=0.01801192),
    32.000: dict(T=228.6500, P=868.0187,  rho=0.01322501),
    47.000: dict(T=270.6500, P=110.9063,  rho=0.001427533),
    51.000: dict(T=270.6500, P=66.93887,  rho=0.0008616055),
    71.000: dict(T=214.6500, P=3.95642,   rho=6.421102e-05),
    84.852: dict(T=186.9460, P=0.3733829, rho=6.957871e-06),
}
for H, want in REGRESSION.items():
    geom = float(coesa.geopotential_to_geometric_km(np.array([H])).item()) * 1000.0
    _, T, P, rho = coesa.table(geom)
    ok = (abs(T - want["T"]) < 5e-3 and abs(P / want["P"] - 1) < 1e-5
          and abs(rho / want["rho"] - 1) < 1e-5)
    check(f"state at {H:7.3f} km geopotential", ok,
          f"T={T:.4f} P={P:.7g} rho={rho:.7g}")

print("\n5. Continuity at the 86 km model seam")
lo = coesa.density(np.array([85999.0, 86000.0, 86001.0]))
check("density continuous across 86 km", abs(lo[1] / lo[0] - 1) < 1e-3 and abs(lo[2] / lo[1] - 1) < 1e-3,
      f"{lo[0]:.6g} -> {lo[1]:.6g} -> {lo[2]:.6g}")

print("\n6. Monotonic decrease and totality over 0-1000 km")
alt = np.linspace(0.0, 1_000_000.0, 50_001)
*_, rho = coesa.table(alt)
check("rho strictly non-increasing 0-1000 km", bool(np.all(np.diff(rho) <= 1e-15)))
check("rho finite and >= 0 everywhere", bool(np.all(np.isfinite(rho)) and np.all(rho >= 0)))
check("rho(100 km) ~ 5.3e-7", abs(coesa.density(1e5) / 5.2974e-7 - 1) < 0.02, f"{coesa.density(1e5):.4g}")
check("rho(1000 km) == 1.4645e-16", abs(coesa.density(1e6) / 1.4645e-16 - 1) < 1e-9)

print("\n7. Scalar and array inputs behave the same")
s = coesa.table(30000.0)
a = coesa.table([30000.0])
check("scalar/array agree", abs(s[3] - a[3][0]) < 1e-18)

print()
if FAIL:
    print(f"{len(FAIL)} CHECK(S) FAILED: {FAIL}")
    sys.exit(1)
print("ALL COESA CHECKS PASSED")
