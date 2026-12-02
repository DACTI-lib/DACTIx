"""Build the ONERA M6 half wing as a closed binary STL.

    python example/onera_m6/make_stl.py [--n-chord=<n>] [--n-span=<n>] [--tip=flat|round] [--plot]

The planform is that of Schmitt & Charpin (1979, AGARD AR-138): semi-span
b = 1.1963 m, mean aerodynamic chord 0.64607 m, taper 0.562, leading-edge sweep
30 deg, no twist; the root chord follows from the last three. Every section is
the ONERA D profile of onera_d.dat, scaled to the local chord, with a sharp
trailing edge. Since the tip section is the root one scaled about a common
apex, the surface is a cone, and flat facets between two spanwise stations are
exact: the spanwise stations only keep the triangles from getting too thin.

The profile is splined through its 72 points and resampled with spacing in
arc length plus turning angle, so the facets are short where the surface bends
(the leading edge) and the facet normals turn by a bounded angle.

Frame: x downstream, y along the span (the root at y = 0, to sit on a symmetry
plane), z up, the root leading edge at the origin, in metres. The root is
closed by a flat cap; the tip by a flat cap or, with --tip=round, by revolving
the tip section about its chord line. Writes onera_m6.stl next to this script,
and with --plot out/stl_preview.png.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent

B = 1.1963                   # semi-span
MAC = 0.64607                # mean aerodynamic chord
TAPER = 0.562
SWEEP_LE = np.radians(30.0)
C_ROOT = 1.5 * MAC * (1 + TAPER) / (1 + TAPER + TAPER**2)
C_TIP = TAPER * C_ROOT


def arg(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


N_CHORD = int(arg("n-chord", 256))   # points per side, leading to trailing edge
N_SPAN = int(arg("n-span", 48))      # spanwise stations, root and tip included
N_ROUND = int(arg("n-round", 24))    # points around a round tip, upper to lower
TIP = arg("tip", "flat")


# ----- the profile, resampled ------------------------------------------------
def profile(n):
    """n points (x, z) of the upper surface in chords, from (0, 0) to (1, 0)."""
    up = np.loadtxt(HERE / "onera_d.dat")
    # spline the closed curve lower TE -> LE -> upper TE, so that it stays
    # smooth through the leading edge, parametrised by chord length
    pts = np.vstack([up[:0:-1] * [1, -1], up])
    sig = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    fx, fz = CubicSpline(sig, pts[:, 0]), CubicSpline(sig, pts[:, 1])

    s = np.linspace(sig[len(up) - 1], sig[-1], 40001)
    x, z = fx(s), fz(s)
    ds = np.hypot(np.diff(x), np.diff(z))
    dth = np.abs(np.diff(np.unwrap(np.arctan2(np.diff(z), np.diff(x)))))
    dth = np.concatenate([[dth[0]], dth])
    # half of the points by arc length, half by turning
    w = np.concatenate([[0], np.cumsum(ds / ds.sum() + dth / dth.sum())])
    sk = np.interp(np.linspace(0, w[-1], n), w, s)
    xk, zk = fx(sk), fz(sk)
    xk[0], zk[0], xk[-1], zk[-1] = 0.0, 0.0, 1.0, 0.0
    return xk, zk


# ----- the surface -------------------------------------------------------------
def build():
    xk, zk = profile(N_CHORD)
    n = N_CHORD
    ring = 2 * n - 2                     # LE, upper to TE, lower back to LE

    V, F = [], []
    for y in np.linspace(0.0, B, N_SPAN):
        c, x0 = C_ROOT + (C_TIP - C_ROOT) * y / B, y * np.tan(SWEEP_LE)
        up = np.column_stack([x0 + c * xk, np.full(n, y), c * zk])
        lo = up[-2:0:-1] * [1, 1, -1]
        V.append(np.vstack([up, lo]))
    V = list(np.vstack(V))

    def at(j, k):                        # vertex k of the ring of station j
        return j * ring + k % ring

    def lower(j, k):                     # lower-surface point k, sharing LE and TE
        return at(j, 0) if k == 0 else at(j, n - 1) if k == n - 1 else at(j, ring - k)

    # ----- sides, between neighbouring stations ------------------------------
    for j in range(N_SPAN - 1):
        for k in range(ring):
            a, b, c, d = at(j, k), at(j, k + 1), at(j + 1, k + 1), at(j + 1, k)
            F += [(a, b, c), (a, c, d)]

    # ----- caps, a strip between upper and lower point k ----------------------
    def flat_cap(j, flip):
        tri = []
        for k in range(n - 1):
            u0, u1, l0, l1 = at(j, k), at(j, k + 1), lower(j, k), lower(j, k + 1)
            if k > 0:
                tri.append((u0, u1, l0))
            if k < n - 2:
                tri.append((u1, l1, l0))
        return [t[::-1] for t in tri] if flip else tri

    F += flat_cap(0, flip=True)
    if TIP == "flat":
        F += flat_cap(N_SPAN - 1, flip=False)
    else:
        # revolve the tip section about its chord line, phi from upper to lower
        j = N_SPAN - 1
        phi = np.linspace(0.0, np.pi, N_ROUND)
        idx = np.empty((n, N_ROUND), dtype=int)
        for k in range(n):
            if k in (0, n - 1):
                idx[k] = at(j, k)
                continue
            p = V[at(j, k)]
            idx[k, 0], idx[k, -1] = at(j, k), lower(j, k)
            for m in range(1, N_ROUND - 1):
                idx[k, m] = len(V)
                V.append(np.array([p[0], B + p[2] * np.sin(phi[m]), p[2] * np.cos(phi[m])]))
        for k in range(n - 1):
            for m in range(N_ROUND - 1):
                a, b, c, d = idx[k, m], idx[k + 1, m], idx[k + 1, m + 1], idx[k, m + 1]
                if k > 0:
                    F.append((a, c, d))
                if k < n - 2:
                    F.append((a, b, c))
    return np.array(V), np.array(F), (xk, zk)


# ----- checks ----------------------------------------------------------------------
def check(V, F, xk, zk):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    d = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, dcnt = np.unique(d, axis=0, return_counts=True)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0

    sec = 2.0 * np.trapezoid(zk, xk)                       # section area / chord^2
    exact = sec * B * (C_ROOT**2 + C_ROOT * C_TIP + C_TIP**2) / 3.0
    t = np.arctan2(np.diff(zk), np.diff(xk))
    print(f"root chord {C_ROOT:.5f} m, tip chord {C_TIP:.5f} m, "
          f"trailing-edge sweep {np.degrees(np.arctan((B * np.tan(SWEEP_LE) + C_TIP - C_ROOT) / B)):.2f} deg")
    print(f"{len(V)} vertices, {len(F)} triangles, smallest area {area.min():.2e} m^2")
    print(f"edges used {sorted(set(cnt))} times (2: closed), directed edges {sorted(set(dcnt))} (1: oriented)")
    print(f"volume {vol:.6e} m^3" + (f", ruled-surface exact {exact:.6e} ({100 * (vol / exact - 1):+.4f} %)"
                                      if TIP == "flat" else " (positive: outward normals)"))
    print(f"profile: spacing {np.hypot(np.diff(xk), np.diff(zk)).min() * C_ROOT * 1e3:.3f} to {np.hypot(np.diff(xk), np.diff(zk)).max() * C_ROOT * 1e3:.2f} mm "
          f"on the root, largest turn between facets {np.degrees(np.abs(np.diff(t)).max()):.2f} deg, "
          f"max t/c {2 * zk.max():.4f}")
    assert set(cnt) == {2} and set(dcnt) == {1} and vol > 0 and area.min() > 0


def write_stl(path, V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", 9), ("attr", "<u2")])
    rec["n"], rec["v"] = nrm, np.hstack([a, b, c])
    with open(path, "wb") as f:
        f.write(b"ONERA M6 half wing, make_stl.py".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


def plot(V, F, xk, zk):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    data = np.loadtxt(HERE / "onera_d.dat")
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.0], width_ratios=[1.0, 2.8])

    # ----- the wing, shaded by facet ------------------------------------------
    ax = fig.add_subplot(gs[0, :], projection="3d")
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    shade = 0.3 + 0.6 * np.clip(nrm @ np.array([-0.3, -0.5, 0.81]), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=plt.cm.gray(shade), edgecolors="none"))
    ax.set_xlim(0, 1.15), ax.set_ylim(0, 1.2), ax.set_zlim(-0.06, 0.06)
    ax.set_box_aspect((1.15, 1.2, 0.12), zoom=0.95)
    ax.view_init(elev=38, azim=-50)
    ax.set_axis_off()
    ax.set_title(f"ONERA M6 half wing: {len(F)} triangles, {TIP} tip, root on y = 0")

    # ----- the section: whole, and the leading edge -----------------------------
    for g, (xl, zl, title) in zip((gs[1, 0], gs[1, 1]), (((-0.002, 0.022), (-0.012, 0.012), "leading edge"),
                                                        ((-0.02, 1.02), (-0.06, 0.06), "section"))):
        ax2 = fig.add_subplot(g)
        for sgn in (1, -1):
            ax2.plot(xk, sgn * zk, "-", lw=0.6, color="0.3")
            ax2.plot(xk, sgn * zk, ".", ms=2.5, color="#0072B2",
                     label=f"resampled, {len(xk)} per side" if sgn > 0 else None)
            ax2.plot(data[:, 0], sgn * data[:, 1], "o", ms=4, mfc="none", color="#D55E00",
                     label="ONERA D, 72 points" if sgn > 0 else None)
        ax2.set_xlim(*xl), ax2.set_ylim(*zl)
        ax2.set_aspect("equal")
        ax2.set_xlabel("x / c")
        ax2.set_ylabel("z / c")
        ax2.set_title(title)
    ax2.legend(fontsize=8, loc="upper right", ncols=2)
    fig.tight_layout()
    out = HERE / "out" / "stl_preview.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main():
    V, F, (xk, zk) = build()
    check(V, F, xk, zk)
    write_stl(HERE / "onera_m6.stl", V, F)
    print(f"wrote {HERE / 'onera_m6.stl'}")
    if "--plot" in sys.argv:
        plot(V, F, xk, zk)


if __name__ == "__main__":
    main()
