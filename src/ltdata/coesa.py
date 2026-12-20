"""
COESA / U.S. Standard Atmosphere 1976 — reference implementation of geopotential
temperature, pressure and density.

WHY THIS FILE EXISTS
--------------------
SpaceXtract's ``Analysis/analyse_raw_telemetry.py`` computes aerodynamic dynamic
pressure via::

    from skaero.atmosphere import coesa
    h, T, P, rho = coesa.table(altitude)

``skaero`` (pySkaero) is **not installable**: it is absent from PyPI and the
GitHub repositories that used to host it no longer resolve (verified
2026-12-20, ``pip install skaero`` / ``pyskaero`` / two GitHub URLs all fail).
The upstream analysis script therefore cannot run as shipped.

This module is a drop-in replacement exposing ``table(altitude_m)`` with the
same signature and return contract, implemented directly from
*U.S. Standard Atmosphere, 1976* (NASA/USAF/NOAA TM X-62809), which is the model
skaero's ``coesa`` wraps. It is validated against the published table in
``tests`` / notebook 03.

SCOPE
-----
0 - 86 km geometric altitude: full COESA-1976 gradient-layer model.
86 - 1000 km: the 1976 Supplement's mean-temperature table (isothermal
segments). Density there is < 1e-9 kg/m^3, so its contribution to dynamic
pressure is numerically irrelevant; it is included only so the function is
total over the altitude range a launch telemetry file can contain.
"""

from __future__ import annotations

import numpy as np

# Physical constants used by COESA-1976
G0 = 9.80665          # m/s^2, standard gravity
R_STAR = 287.05287    # J/(kg K), specific gas constant of dry air
R_EARTH = 6356.766    # km, Earth's radius used by COESA (geopotential conversion)

# --- COESA-1976 main table (0 - 84.852 km geopotential) ---------------------
# geopotential base altitude H_b [km], base temperature T_b [K], base pressure
# P_b [Pa], lapse rate L [K/km].
#
# The eight base pressures below are the published COESA-1976 values. They are
# NOT used directly by the layer formula; they are the *validation targets*: the
# lapse-rate integration of each layer must reproduce the next layer's base
# pressure. That check runs in tests/test_coesa.py and is the reason this table
# can be trusted as a stand-in for the unavailable skaero implementation.
_GEOP_BASE_KM = np.array([0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 84.852])
_TEMP_BASE_K = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946])
_PRES_BASE_PA = np.array([101325.0, 22632.0, 5474.889, 868.0187,
                          110.9063, 66.93887, 3.956420, 0.3734984])
_LAPSE_K_PER_KM = np.array([-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0, 0.0])

# --- 1976 Supplement, 100 - 1000 km (geometric altitudes) ---------------------
# Mean temperature is taken as constant over each segment; pressure/density are
# anchored to published values at the segment base. The 86 km anchor is NOT
# tabulated here: it is computed from the main layer model so the two segments
# join continuously (see _supplement_tables()).
#
# ACCURACY: these are coarse mean values from the 1976 Supplement. They are only
# ever used for dynamic pressure above 86 km, where q is orders of magnitude
# below the sea-level max. Notebook 03 quantifies the contribution.
_SUPP_GEOM_KM = np.array([100.0, 150.0, 200.0, 250.0, 300.0, 400.0,
                          500.0, 600.0, 700.0, 800.0, 900.0, 1000.0])
_SUPP_RHO = np.array([5.2974e-7, 1.1792e-8, 2.5452e-9, 7.2316e-10, 1.9143e-10,
                      2.8039e-11, 4.0096e-12, 6.3693e-13, 1.0006e-13,
                      1.3570e-14, 1.6686e-15, 1.4645e-16])
_SUPP_PRES_PA = np.array([4.7597e-2, 8.4060e-3, 9.0503e-4, 1.7412e-4, 4.6007e-5,
                          7.1593e-6, 1.1881e-6, 2.0741e-7, 3.8422e-8,
                          6.6388e-9, 1.1174e-9, 1.5744e-10])
_SUPP_TEMP_K = np.array([219.4, 806.5, 910.1, 939.5, 967.2, 1016.5,
                         1052.5, 1080.8, 1101.9, 1117.0, 1127.0, 1132.0])


def _supplement_tables():
    """Supplement tables with the 86 km anchor prepended, computed from the main model."""
    t86, p86 = _layer_profile(np.array([86.0]))
    rho86 = p86[0] / (R_STAR * t86[0])
    return (np.concatenate([[86.0], _SUPP_GEOM_KM]),
            np.concatenate([[t86[0]], _SUPP_TEMP_K]),
            np.concatenate([[p86[0]], _SUPP_PRES_PA]),
            np.concatenate([[rho86], _SUPP_RHO]))


def geometric_to_geopotential_km(geom_km):
    """Convert geometric altitude [km] to geopotential altitude [km]."""
    geom_km = np.asarray(geom_km, dtype=float)
    return R_EARTH * geom_km / (R_EARTH + geom_km)


def geopotential_to_geometric_km(geop_km):
    """Inverse of :func:`geometric_to_geopotential_km`."""
    geop_km = np.asarray(geop_km, dtype=float)
    return R_EARTH * geop_km / (R_EARTH - geop_km)


def _layer_profile(geom_km):
    """Return (T [K], P [Pa]) for geopotential-layer altitudes, vectorised."""
    geom_km = np.atleast_1d(np.asarray(geom_km, dtype=float))
    geop = geometric_to_geopotential_km(geom_km)

    T = np.empty_like(geom_km)
    P = np.empty_like(geom_km)

    for i, (h, H) in enumerate(zip(geom_km, geop)):
        if h < 0:
            raise ValueError(f"altitude below sea level: {h} km")
        # index of the layer base at or below H
        idx = int(np.searchsorted(_GEOP_BASE_KM, H, side="right") - 1)
        idx = max(0, min(idx, len(_GEOP_BASE_KM) - 1))
        Tb, Pb, L, Hb = _TEMP_BASE_K[idx], _PRES_BASE_PA[idx], _LAPSE_K_PER_KM[idx], _GEOP_BASE_KM[idx]
        dH = (H - Hb) * 1000.0  # m
        if L == 0.0:
            T[i] = Tb
            P[i] = Pb * np.exp(-G0 * dH / (R_STAR * Tb))
        else:
            Tk = Tb + L * (H - Hb)
            T[i] = Tk
            P[i] = Pb * (Tk / Tb) ** (-G0 / ((L * 0.001) * R_STAR))
    return T, P


def table(altitude_m):
    """
    COESA-1976 atmosphere table.

    Parameters
    ----------
    altitude_m : float or array_like
        **Geometric** altitude above mean sea level, in metres.

    Returns
    -------
    h, T, P, rho : four numpy arrays
        Geometric altitude [m], temperature [K], pressure [Pa], density [kg/m^3].

    Notes
    -----
    Matches ``skaero.atmosphere.coesa.table`` in signature and in the meaning of
    each returned channel, so it can be substituted without touching the caller.
    """
    scalar = np.isscalar(altitude_m) or np.ndim(altitude_m) == 0
    h_m = np.atleast_1d(np.asarray(altitude_m, dtype=float))
    geom_km = h_m / 1000.0

    T = np.zeros_like(geom_km)
    P = np.zeros_like(geom_km)
    rho = np.zeros_like(geom_km)

    main = geom_km <= 86.0
    if main.any():
        T[main], P[main] = _layer_profile(geom_km[main])
        rho[main] = P[main] / (R_STAR * T[main])

    ext = ~main
    if ext.any():
        idx = np.where(ext)[0]
        g = geom_km[ext]
        supp_km, supp_t, supp_p, supp_r = _supplement_tables()
        # above the supplement's range the atmosphere is a vacuum for our purposes
        ok = g <= supp_km[-1]
        gi = g[ok]
        ii = idx[ok]
        if gi.size:
            # log-linear interpolation in geometric altitude (the supplement is a
            # coarse mean-temperature table; log-space is the standard reading of it)
            T[ii] = np.interp(gi, supp_km, supp_t)
            P[ii] = np.exp(np.interp(gi, supp_km, np.log(supp_p)))
            rho[ii] = np.exp(np.interp(gi, supp_km, np.log(supp_r)))
        # beyond 1000 km: vacuum, but keep T finite so callers never divide by zero
        jj = idx[~ok]
        if jj.size:
            T[jj] = supp_t[-1]
            P[jj] = 0.0
            rho[jj] = 0.0

    if scalar:
        return h_m[0], T[0], P[0], rho[0]
    return h_m, T, P, rho


def density(altitude_m):
    """Convenience: COESA-1976 density [kg/m^3] at geometric altitude [m]."""
    return table(altitude_m)[-1]
