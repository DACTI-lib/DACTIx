"""Fit the wave and interface velocities of a shock_bubble_gas run and compare
them with Haas & Sturtevant (1987).

    python example/shock_bubble_gas/fit_velocities.py [run ...]

Reads example/shock_bubble_gas/out/<run>_tracks.csv for each run named
(shock_bubble_gas by default, the R22 run; e.g. shock_bubble_gas
shock_bubble_gas_L10 shock_bubble_gas_nocomp), helium when the name says so. Each velocity is the
least-squares slope of one track over a time window measured from the moment
the incident shock meets the bubble.
"""

import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# velocity: (track column, window in us). R22 windows and experimental values as
# tabulated in arXiv:1812.11569 (Table 2), the experiment from Haas & Sturtevant.
R22 = {
    "V_s": ("x_shock_mm", (0.0, 172.0), 415.0),
    "V_R": ("x_front_mm", (5.0, 172.0), 240.0),
    "V_T": ("x_trans_mm", (199.0, 290.0), 540.0),  # the first jump behind the bubble
    "V_ui": ("x_up_mm", (0.0, 172.0), 73.0),
    "V_uf": ("x_up_mm", (376.0, 506.0), 90.0),
    "V_di": ("x_down_mm", (199.0, 269.0), 78.0),
}

# Helium: the experimental values below are from a secondary source and the fit
# windows are not published there -- confirm both against Quirk & Karni (1996)
# before use. A window of None is skipped.
HELIUM = {
    "V_ui": ("x_up_mm", None, 170.0),
    "V_di": ("x_down_mm", None, 145.0),
    "V_j": ("x_up_mm", None, 230.0),
}


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def slope(t_us, x_mm, window):
    t0, t1 = window
    pts = [(t, x) for t, x in zip(t_us, x_mm) if t0 <= t <= t1 and not math.isnan(x)]
    if len(pts) < 3:
        return float("nan")
    n = len(pts)
    mt = sum(t for t, _ in pts) / n
    mx = sum(x for _, x in pts) / n
    stt = sum((t - mt) ** 2 for t, _ in pts)
    stx = sum((t - mt) * (x - mx) for t, x in pts)
    return 1e3 * stx / stt  # mm/us -> m/s


def main():
    runs = sys.argv[1:] or ["shock_bubble_gas"]
    for run in runs:
        table = HELIUM if "helium" in run else R22
        data = read(HERE / "out" / f"{run}_tracks.csv")

        print(f"{run}: velocity [m/s]   computed   experiment   error")
        for name, (col, window, exp) in table.items():
            if window is None:
                print(f"  {name:5s}  window not set")
                continue
            v = slope(data["t_us"], data[col], window)
            print(
                f"  {name:5s}  {v:9.1f}   {exp:9.1f}   {100.0 * (v - exp) / exp:+6.1f} %"
            )
        print()


if __name__ == "__main__":
    main()
