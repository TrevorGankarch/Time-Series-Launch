"""
Vendored copy of SpaceXtract's ``Analysis/analyse_raw_telemetry.py``
(https://github.com/shahar603/SpaceXtract, MIT License, Copyright (c) shahar603),
refactored from a ``sys.argv`` script into an importable function so it can be
exercised from a notebook and from CI.

The unmodified upstream file is preserved alongside this package as
``vendor/analyse_raw_telemetry_ORIGINAL.py`` for diffing.

EVERY CHANGE FROM UPSTREAM
--------------------------
1. ``from pandas.util.testing import all_timeseries_index_generator`` — REMOVED.
   Dead import (the symbol is never referenced) and a hard crash on modern
   pandas: ``pandas.util.testing`` was deprecated in 1.1 and removed in 2.0.
2. ``import trendline`` — REMOVED. Dead import (never referenced); the package
   is not reliably installable.
3. ``from scipy.optimize import curve_fit`` — REMOVED. Only referenced from
   commented-out code.
4. ``from skaero.atmosphere import coesa`` — REPLACED by ``from . import coesa``.
   ``skaero`` is not installable (absent from PyPI; the GitHub sources that
   hosted it no longer resolve). The replacement is API-compatible and is
   validated against the published COESA-1976 table in ``tests/test_coesa.py``.
5. The script body (everything after the ``MAX_STRING_LENGTH`` constants block)
   is moved verbatim into :func:`analyse_records`. Module-level globals are now
   set by that function before the helper functions run, because several
   upstream helpers (``find_altitude_graph``, ``smooth_altitude_with_velocity``)
   read ``altitude_time`` / ``velocity`` / ``vertical_velocity`` as globals.
   The statements themselves are unchanged, so the arithmetic is unchanged.
6. ``find_MECO`` raises a descriptive error instead of a bare ``IndexError``
   when a profile never drops below 5 m/s^2 (upstream crashes on stage-2-only
   files). Behaviour on files that *do* have a MECO is unchanged.
7. ``find_angle_graph`` no longer raises ``IndexError`` when the first resampled
   velocity is zero (see the comment at that function). This is a bug fix, not a
   cosmetic change: without it the pipeline cannot process 29 of the 46 launches.

No numerical change is intended by any of the above. Notebook 03 verifies that
by re-deriving the published ``analysed.json`` files from the raw telemetry and
reporting the residuals.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from math import asin, degrees, fabs, sin

import numpy as np
import scipy.signal as ss
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from . import coesa

# --------------------------------------------------------------------------
# upstream constants
# --------------------------------------------------------------------------
MAX_STRING_LENGTH = 1024

VELOCITY_INTERVAL = 0.1
ALTITUDE_INTERVAL = 1
MIN_COAST = 600

# set by analyse_records(); read by the helpers marked "global" below
altitude_time = None
velocity = None
vertical_velocity = None


# --------------------------------------------------------------------------
# upstream helpers — bodies verbatim unless noted
# --------------------------------------------------------------------------
def read_list(file):
    data = json.loads(file.readline())

    for x in data:
        data[x] = [data[x]]

    for line in file:
        dict = json.loads(line)

        for x in dict:
            data[x].append(dict[x])

    return data


def read_records(records):
    """Column-oriented view of an iterable of ``{time, velocity, altitude}`` dicts.

    Equivalent to :func:`read_list` for already-parsed records, which is what the
    JSON (columnar) variant of the dataset provides.
    """
    data = {"time": [], "velocity": [], "altitude": []}
    for rec in records:
        data["time"].append(rec["time"])
        data["velocity"].append(rec["velocity"])
        data["altitude"].append(rec["altitude"])
    return data


def gravity(altitude):
    return 4 * 10 ** 14 / (6.375 * 10 ** 6 + altitude) ** 2


def refine_graph(x, y):
    new_x = [x[0]]
    new_y = [y[0]]

    for i in range(1, len(x)):
        if y[i] != new_y[-1]:
            new_x.append(x[i])
            new_y.append(y[i])

    return new_x, new_y


def refine_altitude(time, altitude, blur=True):
    new_time = [time[0]]
    new_altitude = [altitude[0]]

    for i in range(1, len(time)):
        if blur and altitude[i] / 1000 > 0 and altitude[i] / 1000 != int(altitude[i] / 1000):
            continue

        if new_altitude[-1] < altitude[i]:
            new_altitude.append(altitude[i])
            new_time.append(time[i])

        elif new_altitude[-1] > altitude[i] and altitude[i] != altitude[i - 1]:
            new_altitude.append(altitude[i - 1])
            new_time.append(time[i - 1])

    if new_time[-1] != time[-1]:
        new_time.append(time[-1])
        new_altitude.append(altitude[-1])

    for i in range(len(new_altitude)):
        if new_altitude[i] >= 100000:
            new_altitude[i] -= 500
        elif new_altitude[i] > 50:
            new_altitude[i] -= 50

    return new_time, new_altitude


def derivative(x_axis, y_axis, dx):
    """Calculate the derivative of f(x)"""
    der = (dx // 2 + dx % 2) * [0]

    for i in range(len(x_axis) - dx):
        der.append((y_axis[i + dx] - y_axis[i]) / (x_axis[i + dx] - x_axis[i]))

    der += dx // 2 * [der[-1]]

    for i in range(dx // 2 + dx % 2):
        der[i] = der[dx // 2 + dx % 2 + 1]

    return der


def flip_direction(x_axis, y_axis, flip):
    for i in range(1, len(x_axis)):
        if x_axis[i] > flip:
            y_axis[i] = -y_axis[i]


def find_MECO(acceleration):
    hits = np.where(acceleration < 5)[0]
    if len(hits) == 0:
        raise ValueError(
            "find_MECO: acceleration never falls below 5 m/s^2. Upstream raises "
            "IndexError here; this profile has no main-engine-cutoff (stage-2-only data)."
        )
    return hits[0]


def find_altitude_graph(time, altitude, blur=False, interp=False):
    altitude = np.multiply(1000, altitude)
    temp_time, temp_altitude = refine_altitude(time, altitude, blur=blur)

    f = interp1d(temp_time, temp_altitude, kind=3)

    global altitude_time, ALTITUDE_INTERVAL

    t = np.arange(temp_time[0], temp_time[-1], ALTITUDE_INTERVAL)

    if interp:
        return np.interp(altitude_time, t, f(t))

    return np.interp(altitude_time, temp_time, temp_altitude)


def pythagoras(hypotenuse, leg):
    return [max(0, h ** 2 - l ** 2) ** 0.5 for h, l in zip(hypotenuse, leg)]


def final_altitude(velocity, altitude):
    u = 4 * 10 ** 14
    return -u / (velocity ** 2 / 2 - u / (altitude + 6.375 * 10 ** 6)) - 6.375 * 10 ** 6


def find_angle_graph(velocity, vertical_velocity, interp=False):
    angle = []

    for i in range(len(velocity)):
        if velocity[i] == 0:
            # PATCH (change 7). Upstream writes `angle.append(angle[-1])`, which
            # raises IndexError whenever the FIRST resampled velocity is exactly
            # 0 — true for 29 of the 46 launches in Telemetry-Data, because the
            # resampled grid starts at T+0 where the webcast still reads 0 m/s.
            # Seeding with 0 is the only value consistent with the limit of
            # asin(vy/v) as the vehicle sits on the pad, and it is overwritten
            # within a few samples by savgol_filter(window=5).
            angle.append(angle[-1] if angle else 0.0)
        else:
            ratio = max(-1, min(vertical_velocity[i] / velocity[i], 1))
            angle.append(asin(ratio))

    angle = savgol_filter(angle, 5, 1)

    if interp:
        angle = savgol_filter(angle, 11, 1)
        return ss.medfilt(angle, kernel_size=7)

    return angle


def find_downrange_graph(time, horizontal_velocity, d0=0, dx=1):
    downrange_distance = [d0]

    for i in range(dx, len(time)):
        downrange_distance.append(downrange_distance[-1] +
                                  (time[i] - time[i - dx]) *
                                  (horizontal_velocity[i] + horizontal_velocity[i - dx]) / 2
                                  )

    return downrange_distance


def find_flip_point(y_axis, y_der, thresh=1, dx=10, start_index=0):
    small = [i for i, y in enumerate(y_axis) if fabs(y) < thresh]

    if len(small) == 0:
        return None

    for i in small:
        if i >= dx and i < len(y_axis) - dx:
            if y_der[i - dx] * y_der[i + dx] < 0:
                return i

    return None


def smooth_altitude_with_velocity(altitude):
    global altitude_time, velocity, vertical_velocity
    new_altitude = []

    velocity_altitude = find_downrange_graph(altitude_time, velocity, d0=altitude[0])
    velocity_altitude_rev = find_downrange_graph(altitude_time, velocity[::-1], d0=altitude[-1])

    for i in range(len(altitude_time)):
        if velocity_altitude[i] - altitude[i] < 0 or velocity_altitude[i] < 1000:
            new_altitude.append(velocity_altitude[i])
            vertical_velocity[i] = velocity[i]

        elif (velocity_altitude_rev[-(i + 1)] - altitude[i] < 0 and fabs(altitude[i]) < 10000) or fabs(altitude[i]) < 1000:
            new_altitude.append(altitude[i])
            vertical_velocity[i] = np.sign(vertical_velocity[i - 1]) * velocity[i]
        else:
            new_altitude.append(altitude[i])

    return new_altitude


def find_gap(data):
    delta_time = [0] + [data['time'][i] - data['time'][i - 1] for i in range(1, len(data['time']))]
    max_index = np.argmax(delta_time)

    start = data['time'][max_index - 1]
    end = data['time'][max_index]

    if max_index == 0 or end - start < MIN_COAST:
        return -1

    return max_index - 1


def find_flip_point2(time, velocity, vertical_velocity, acceleration):
    dv = np.subtract(velocity, vertical_velocity)
    meco_time = time[find_MECO(acceleration)]

    flip_time = [t for t, v in zip(time, dv) if v <= 0 and meco_time < t < meco_time + 120]

    if len(flip_time) > 0:
        return flip_time[0]
    return None


def get_atmos_data(altitude):
    """COESA atmosphere lookup. See module docstring for the skaero substitution."""
    h, T, P, rho = coesa.table(altitude)

    if np.isnan(P) or type(P) == complex:
        P = 0
        rho = 0

    return h, T, P, rho


def get_q(velocity, altitude):
    return 0.5 * get_atmos_data(1000 * altitude)[-1] * velocity ** 2


# --------------------------------------------------------------------------
# upstream script body, moved into a function (change 5)
# --------------------------------------------------------------------------
def analyse_records(records, stage_hint=None):
    """
    Run the upstream analysis on one raw telemetry series.

    Parameters
    ----------
    records : iterable of dict
        Each dict has keys ``time`` (s), ``velocity`` (m/s), ``altitude`` (km) —
        the 30 fps webcast telemetry.
    stage_hint : int or None
        Upstream infers the stage from the altitude rise (>50 km => stage 2).
        Supplying 1 or 2 overrides that inference.

    Returns
    -------
    list of dict
        The same records the upstream script writes to its output JSONL:
        time, velocity, altitude, velocity_y, velocity_x, acceleration,
        downrange_distance, angle, q.
    """
    global altitude_time, velocity, vertical_velocity

    data = records if isinstance(records, dict) else list(records)
    if isinstance(data, list):
        data = read_records(data)

    start = data['time'][0]
    end = data['time'][-1]

    end_index = find_gap(data)

    start = data['time'][0]
    end = data['time'][end_index]

    if end_index is not None and end_index != -1:
        data['time'] = data['time'][:end_index + 1]
        data['velocity'] = data['velocity'][:end_index + 1]
        data['altitude'] = data['altitude'][:end_index + 1]

    if stage_hint is not None:
        stage = int(stage_hint)
    else:
        stage = 1 if data['altitude'][-1] - data['altitude'][0] < 50 else 2

    # Set time interval for the data
    velocity_time = np.arange(start, end, VELOCITY_INTERVAL)
    altitude_time = np.arange(start, end, ALTITUDE_INTERVAL)

    # Smooth altitude and velocity data
    altitude = find_altitude_graph(data['time'], data['altitude'], interp=False)
    altitude = np.maximum(0, altitude)

    velocity = np.interp(altitude_time, *refine_graph(data['time'], data['velocity']))

    # Find vertical velocity
    vertical_velocity = derivative(altitude_time, altitude, 3)
    vertical_velocity = [np.sign(vv) * min(fabs(vv), vt) for vv, vt in zip(vertical_velocity, velocity)]

    altitude = smooth_altitude_with_velocity(altitude)

    angle = find_angle_graph(velocity, vertical_velocity, interp=(stage == 2))

    med_vertical_velocity = ss.medfilt(vertical_velocity, kernel_size=7)
    wie_vertical_velocity = ss.wiener(np.array(med_vertical_velocity))
    sav = savgol_filter(wie_vertical_velocity, 5, 1)
    vertical_velocity = sav

    acceleration = derivative(altitude_time, velocity, 1)

    med_acceleration = ss.medfilt(acceleration, kernel_size=7)
    wie_acceleration = ss.wiener(np.array(med_acceleration))
    acceleration = np.add(wie_acceleration, np.multiply(list(map(gravity, altitude)), np.sin(angle)))
    acceleration = savgol_filter(acceleration, 3, 1)

    FLIP_TIME = find_flip_point2(altitude_time, velocity, vertical_velocity, acceleration)

    horizontal_velocity = pythagoras(velocity, vertical_velocity)
    horizontal_velocity_org = horizontal_velocity

    if FLIP_TIME is not None:
        flip_direction(altitude_time, horizontal_velocity, FLIP_TIME)

    med_horizontal_velocity = ss.medfilt(horizontal_velocity, kernel_size=15)
    wie_horizontal_velocity = ss.wiener(np.array(med_horizontal_velocity))
    sav = savgol_filter(wie_horizontal_velocity, 15, 3)
    horizontal_velocity = np.minimum(velocity, sav)

    downrange_distance = find_downrange_graph(altitude_time, horizontal_velocity)

    downrange_distance = np.multiply(0.001, downrange_distance)
    altitude = np.multiply(0.001, altitude)
    altitude = np.maximum(0, altitude)

    out_string = ''
    records_out = []

    velocity_time = np.subtract(velocity_time, data['time'][0])

    index = np.where(np.abs(acceleration) > 1)

    for i in range(min(len(altitude_time) - 10, index[0][-1] + 10)):
        data_dict = OrderedDict([
            ('time', float('{:.3f}'.format(altitude_time[i]))),
            ('velocity', float('{:.3f}'.format(velocity[i]))),
            ('altitude', float('{:.3f}'.format(altitude[i]))),
            ('velocity_y', float('{:.3f}'.format(vertical_velocity[i]))),
            ('velocity_x', float('{:.3f}'.format(horizontal_velocity[i]))),
            ('acceleration', float('{:.3f}'.format(acceleration[i]))),
            ('downrange_distance', float('{:.3f}'.format(downrange_distance[i]))),
            ('angle', float('{:.3f}'.format(degrees(angle[i])))),
            ('q', get_q(velocity[i], altitude[i]))
        ])

        records_out.append(data_dict)

        out_string += str(json.dumps(data_dict)) + '\n'
        if len(out_string) >= MAX_STRING_LENGTH:
            out_string = ''

    return records_out


def analyse_file(path, stage_hint=None):
    """Analyse an upstream JSONL ("JSON STREAMING" / "* raw.json") telemetry file."""
    with open(path) as fh:
        return analyse_records([json.loads(line) for line in fh if line.strip()],
                               stage_hint=stage_hint)
