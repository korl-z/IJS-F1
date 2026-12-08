"""NESS of the EI in the frame rotating at dmu = mu_a - mu_b (rotating condensate).

The frame shift is xi -> xi - dmu / 2, i.e. the model with gap G - dmu (EI_ness model.mf unchanged).
Orbital-diagonal baths (Chord, Cavity) use the EI_ness cpu rates on that model.
The SPP is split into its density part (nu = 0) and its dipole sidebands nu = +1 (b -> a), -1 (a -> b),
whose lab energy changes are dE + nu dmu (rotating wave: density-dipole and +/- cross terms dropped).
Product baths are leads at mu = 0 in the lab frame: each orbital part of a state sees its lab energy
E + mu_a or E + mu_b; at dmu = 0 this is exactly the Toy product rate.
Third equation per combination:
  "B":    zero net orbital transfer J_x (SPP dipole or leads are the transfer channel)
  "A":    m = m_fix, no transfer channel (FP + phonons), m_fix = equilibrium m at T2
  "lock": dmu = 0 (the static solver, for comparison)
"""
import importlib
import sys
import types
from collections import namedtuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, root
from scipy.special import expit

# sys.path.insert(0, "path/to/Koda/src")       # folder that contains EI_ness
import EI_ness
from EI_ness import model as M, baths as B

if "EI_refactor" not in sys.modules:              # cpu/rates.py imports EI_refactor.EI_ness
    pkg = types.ModuleType("EI_refactor")
    pkg.EI_ness = EI_ness
    sys.modules["EI_refactor"], sys.modules["EI_refactor.EI_ness"] = pkg, EI_ness
R = importlib.import_module("EI_ness.cpu.rates")          # module, not the function cpu.rates
SV = importlib.import_module("EI_ness.cpu.solvers")

try:
    SET1_LIST
except NameError:
    SET1_LIST = plt.get_cmap("Set1").colors

# ---------- parameters ----------
G, V = 2.0, 7.8
TA, TB = 1.0, -1.0
NS, NF = 200, 128                                         # 500 for final runs

W0F, GAM_GA, C, SC_GA = 2.47, 0.01, 3945.0, 1.0           # FP cavity (T1)
WSF, GAM_S, DIP, Z0 = 2.47, 0.01, 0.1, 20.0               # SPP (T1)
EPS_INF, EPS_0, EPS_D = 6.7, 10.0, 1.0
FR = 1.0 / (EPS_INF + EPS_D) - 1.0 / (EPS_0 + EPS_D)
M_ION, CS, GPH, TPA, TPB = 200.0, 0.026, 0.01, 1.0, -1.0  # phonons (T2)
KAP, WC, ORB = np.array(((1.0e-1, 2.0e-1), (2.0e-1, 1.0e-1))), np.inf, None
T2F = 0.2                                                 # T2 / Tc
t1n = np.geomspace(0.5, 100.0, 12)                        # T1 / Tc

md = M.Model(G, TA, TB, V)
g = M.sgrid(NS, NF)
e0 = M.solve_eq(md, g, 0.0, d=1.0)
tc = M.critical_temperature(md, g)
D0, M0 = e0.d, e0.m
MS = (G - 8.0) / V
DFL = 1.0e-6 * D0
W0, WS = W0F * D0, WSF * D0
A_GA = SC_GA * 4.0 * B.ALPHA * W0
A_S = 2.0 * np.pi * B.ALPHA * C * WS**2 * FR
A_PH = 1.0 / (2.0 * 598.0 * M_ION)
WW = np.tile(g.w, 2)
print(f"Delta_0 = {D0:.4f}, T_c = {tc:.4f}, m_0 = {M0:.4f}, m* = {MS:.4f}")

St = namedtuple("St", "e u v dmu")              # rotating-frame state and its frame frequency
Res = namedtuple("Res", "d m dmu st n ok")


def rot(dmu):
    """Model in the frame rotating at dmu: xi -> xi - dmu / 2 is gap -> gap - dmu."""
    return md._replace(gap=md.gap - dmu)


def bands(st):
    """xi and lab-frame Hartree bands eps^H_a, eps^H_b from a rotating state."""
    av, dd = 0.5 * (st.e[0] + st.e[1]), st.e[0] - st.e[1]
    xi = 0.5 * dd * (st.u**2 - st.v**2) + 0.5 * st.dmu
    return xi, av + xi, av - xi


# ---------- SPP with sidebands ----------
SPP = (B.SPP(0.0, WS, GAM_S, A_S, DIP, Z0), B.ktab(NS, g.nk, Z0, 96, 32), abs(TA - TB) * (g.s[1] - g.s[0]))


def spp_rates(st, dmu, t):
    """Density part r0 (nu = 0) and dipole sidebands rp (a^dag b, b -> a), rm (b^dag a, a -> b)."""
    b, K, dxi = SPP
    e = st.e.reshape(-1)
    qa, qb = np.concatenate((st.u, st.v)), np.concatenate((-st.v, st.u))
    k0, k2 = np.tile(K[0], (2, 2)), np.tile(K[2], (2, 2))
    nw = e.size // 2
    ek = np.tile(np.maximum(0.5 * (e[:nw] - e[nw:]), 1.0e-12), 2)
    wd = dxi * np.maximum(np.abs(qa**2 - qb**2), dxi / (8.0 * ek))    # bin energy width
    a = 0.5 * np.hypot(wd[:, None], wd[None, :])
    de = e[:, None] - e[None, :]                                      # rotating E_dest - E_src
    off = (1.0 - np.eye(2 * nw)) / np.outer(WW, WW)                    # same state: no jump
    line = lambda x: R.fbar(x, a, b.ws, b.gam) * R.therm(x, t) * off  # x: lab energy change
    rho = np.outer(qa, qa) + np.outer(qb, qb)
    r0 = b.amp * rho**2 * k0 * line(de)
    rp = b.amp * b.dip**2 * np.outer(qa, qb) ** 2 * k2 * line(de + dmu)
    rm = b.amp * b.dip**2 * np.outer(qb, qa) ** 2 * k2 * line(de - dmu)
    return r0, rp, rm


# ---------- product baths as leads ----------
def lead_rates(st, dmu, t):
    """Lead at mu = 0, temperature t: same-orbital part r0, b -> a part rp, a -> b part rm."""
    e = st.e.reshape(-1)
    qa, qb = np.concatenate((st.u, st.v)), np.concatenate((-st.v, st.u))
    nw = e.size // 2
    kb = np.repeat(np.repeat(KAP, nw, 0), nw, 1)                      # [dest band, src band]
    fa, fb = expit(-(e + 0.5 * dmu) / t), expit(-(e - 0.5 * dmu) / t)  # lab energies of a, b parts
    ia, ib = qa**2 * fa, qb**2 * fb                                   # dest filled from the lead
    oa, ob = qa**2 * (1.0 - fa), qb**2 * (1.0 - fb)                   # src emptied into the lead
    off = kb * (1.0 - np.eye(2 * nw))
    return off * (np.outer(ia, oa) + np.outer(ib, ob)), off * np.outer(ia, ob), off * np.outer(ib, oa)


def both(f, t1, t2):
    """Sum of a transfer function at the two bath temperatures."""
    return lambda st, dmu: tuple(x + y for x, y in zip(f(st, dmu, t1), f(st, dmu, t2)))


# ---------- combinations: packed orbital-diagonal baths, transfer rates (st, dmu) or None, mode ----------
combos = {
    "SPP + ph": (lambda t1, t2: [B.Chord(t2, CS, GPH, A_PH, TPA, TPB)],
                 lambda t1, t2: (lambda st, dmu: spp_rates(st, dmu, t1)), "B"),
    "FP + ph": (lambda t1, t2: [B.Cavity(t1, W0, GAM_GA, c=C, amp=A_GA),
                                B.Chord(t2, CS, GPH, A_PH, TPA, TPB)],
                lambda t1, t2: None, "A"),
    "product": (lambda t1, t2: [], lambda t1, t2: both(lead_rates, t1, t2), "B"),
}


def ness(bl, xf, mode, x0, t0, mfix=None):
    """Self-consistent (d, m, dmu) in the rotating frame; normal state (d = 0) if no ordered root.

    bl: orbital-diagonal baths to pack; xf(st, dmu) -> (r0, rp, rm) transfer rates or None.
    """
    pk = B.pack(bl, md, g) if bl else None
    st0 = M.mf(rot(x0[2]), g, max(x0[0], DFL), x0[1])
    mu = [(st0.e - M.fermi(st0, g.w, md.n, t0)[1]).reshape(-1) / t0]
    err = [0.0]                                            # last residual of the inner solve

    def inner(d, m, dmu, fresh=False):
        st = M.mf(rot(dmu), g, d, m)
        if fresh:                                                 # thermal start at t0: history free
            mu[0] = (st.e - M.fermi(st, g.w, md.n, t0)[1]).reshape(-1) / t0
        r = R.rates(rot(dmu), g, st, pk) if pk is not None else np.zeros((WW.size, WW.size))
        jx = 0.0
        if xf is not None:
            r0, rp, rm = xf(st, dmu)
            r = r + r0 + rp + rm
        mu[0], err[0] = SV.occ(r, WW, 1.0, mu[0], SV.frozen(r), nmax=300)
        n = expit(-mu[0])
        dt, mt, _ = M.targets(rot(dmu), g, st, n.reshape(2, -1))
        if xf is not None:                                    # net b -> a transfer / gross
            gp, gm = (np.sum(WW * (1.0 - n) * (x @ (WW * n))) for x in (rp, rm))
            jx = (gp - gm) / max(gp + gm, 1.0e-300)
        return st, n, dt, mt, jx

    third = lambda m, dmu, jx: {"B": jx, "A": m - (mfix or 0.0), "lock": dmu}[mode]

    def f_ord(x):
        d = np.exp(np.clip(x[0], np.log(DFL), np.log(20.0 * D0)))     # keep hybr trial steps finite
        m, dmu = np.clip(x[1], -1.0, 1.0), np.clip(x[2], -20.0, 20.0)
        _, _, dt, mt, jx = inner(d, m, dmu)
        f = np.array([dt / d - 1.0, mt - m, third(m, dmu, jx)])
        return np.where(np.isfinite(f), f, 1.0e3)

    def g_nor(y):
        """Delta = 0. Mode A: y = dmu at m = m_fix. Else y = m in the static frame (dmu is a free
        label: J_x = 0 for every dmu without a condensate). Root of m* - m_fix or m* - m."""
        m, dmu = (mfix, y) if mode == "A" else (y, 0.0)
        return inner(DFL, m, dmu, fresh=True)[3] - m

    s = root(f_ord, [np.log(max(x0[0], 0.05 * D0)), x0[1], x0[2]], method="hybr")
    d, m, dmu, ok = np.exp(s.x[0]), s.x[1], s.x[2], bool(s.success)
    if not ok or d < 1.0e-4 * D0:
        lo, hi = (-10.0, 10.0) if mode == "A" else (-0.999, 0.999)
        ya = float(np.clip(x0[2] if mode == "A" else x0[1], lo, hi))   # start: previous solution
        sg = -1.0 if mode == "A" else 1.0      # g falls with m (B, lock) and rises with dmu (A)
        ga, h = g_nor(ya), 0.02
        for _ in range(12):                    # expand a bracket towards the root
            yb = float(np.clip(ya + sg * np.sign(ga) * h, lo, hi))
            gb = g_nor(yb)
            if np.sign(gb) != np.sign(ga) or yb in (lo, hi):
                break
            ya, ga, h = yb, gb, 2.0 * h
        if np.sign(gb) != np.sign(ga):         # bracketed: robust to kinks
            y, ok = brentq(g_nor, min(ya, yb), max(ya, yb), xtol=1.0e-8), True
        else:                                  # no root in range: closest point, flagged
            y, ok = (ya if abs(ga) < abs(gb) else yb), False
        d, m, dmu = (0.0, mfix, y) if mode == "A" else (0.0, y, 0.0)
    st, n, *_ = inner(max(d, DFL), m, dmu, fresh=d == 0.0)
    ok = ok and err[0] < 1.0e-6
    if d == 0.0 and mode != "A":     # physical split of a normal state: local mu at the band edges
        xi, eah, ebh = bands(St(st.e, st.u, st.v, dmu))
        u2, v2 = st.u**2, st.v**2
        na, nb = (np.clip(x, 1.0e-12, 1.0 - 1.0e-12) for x in (u2 * n[:NS] + v2 * n[NS:], v2 * n[:NS] + u2 * n[NS:]))
        ia, ib = np.argmin(eah), np.argmax(ebh)
        dmu = (eah[ia] - t0 * np.log(1.0 / na[ia] - 1.0)) - (ebh[ib] - t0 * np.log(1.0 / nb[ib] - 1.0))
        return Res(d, m, dmu, St(st.e, st.u, st.v, 0.0), n.reshape(2, -1), ok)   # frame stays static
    return Res(d, m, dmu, St(st.e, st.u, st.v, dmu), n.reshape(2, -1), ok)


# ---------- sweeps ----------
t2 = T2F * tc
mfix = M.solve_eq(md, g, t2, d=D0, m=M0).m                    # m before the pump (mode A)

for k, (mk, xk, mode) in combos.items():                    # check: T1 = T2 is equilibrium
    r = ness(mk(t2, t2), xk(t2, t2), mode, (D0, M0, 0.0), t2, mfix)
    print(f"{k:9s} T1 = T2: d/D0 = {r.d / D0:.4f}, m = {r.m:.4f}, dmu = {r.dmu:+.2e}")

sw, res, dm = {}, {}, {}
for k, (mk, xk, mode) in combos.items():
    out, x = [], (D0, M0, 0.0)
    for i, f1 in enumerate(t1n):
        r = ness(mk(f1 * tc, t2), xk(f1 * tc, t2), mode, x, t2, mfix)
        out.append(r)
        x = (max(r.d, 0.05 * D0), r.m, r.dmu)
        print(f"{k:9s} T1/Tc = {f1:7.2f}: d/D0 = {r.d / D0:.3f}, m = {r.m:+.3f}, dmu = {r.dmu:+.3f}, ok = {r.ok}")
    sw[k] = (np.array([r.d / D0 for r in out]), np.array([r.m for r in out]))
    dm[k] = np.array([r.dmu for r in out])   # normal states (B, lock): split read off the band edges
    j = min(range(len(out))[::-1], key=lambda i: abs(out[i].m - MS))   # nearest m*, ties: largest T1
    res[k] = (t1n[j], out[j])
np.savez("ness_dmu.npz", t1n=t1n, **{f"{k}_{q}": v for k, (a, b) in sw.items() for q, v in (("d", a), ("m", b))},
         **{f"{k}_dmu": v for k, v in dm.items()})

# ---------- plots ----------
fig, ax = plt.subplots(figsize=(3.47412, 0.6 * 3.47412))
for i, (k, (x, s)) in enumerate(res.items()):
    st, n = s.st, np.asarray(s.n)
    _, eah, ebh = bands(st)
    u2, v2 = st.u**2, st.v**2
    c = SET1_LIST[i]
    ax.plot(eah, u2 * n[0] + v2 * n[1], "-", color=c, lw=0.8,
            label=rf"{k}, $T_1={x:.1f}\,T_c$, $(m-m^*)/m^*={(s.m - MS) /MS:+.3f}$")
    ax.plot(ebh, v2 * n[0] + u2 * n[1], "--", color=c, lw=0.8)
ax.plot([], [], "k-", lw=0.6)
ax.plot([], [], "k--", lw=0.6)
ax.axvline(0.0, color="0.6", lw=0.6)
ax.set_xlim(-4.0, 4.0)
ax.set_xlabel(r"$\varepsilon^{\mathrm{H}}_{a,b} / t_a$")
ax.set_ylabel(r"$n_{a},\ n_{b}$")
ax.grid(alpha=0.3)
ax.tick_params(which="both", direction="in")
ax.legend(bbox_to_anchor=(0, 1.02, 1, 0.2), loc="lower left", mode="expand",
          borderaxespad=0, ncol=1, fontsize=6)
plt.tight_layout()
plt.savefig("dmu_n_ab.png", dpi=200, bbox_inches="tight")
plt.show()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.47412, 1.1 * 3.47412), sharex=True)
for i, (k, (dd, mm)) in enumerate(sw.items()):
    ax1.plot(t1n, dd, "-", ms=2, lw=1.0, color=SET1_LIST[i], label=k)
    ax2.plot(t1n, mm, "-", ms=2, lw=1.0, color=SET1_LIST[i])
    if k in res:                                              # T1 picked for the n_a,b plot
        ax2.axvline(res[k][0], color=SET1_LIST[i], ls=":", lw=0.6)
ax2.axhline(MS, color="k", ls="--", lw=0.6, label=r"$m^*$")
ax1.set_ylabel(r"$\Delta/\Delta_0$")
ax2.set_ylabel(r"$m=n_a-n_b$")
ax2.set_xlabel(r"$T_1/T_c$")
ax2.set_xscale("log")
ax2.set_xlim(t1n[0], t1n[-1])
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.tick_params(which="both", direction="in")
ax1.legend(fontsize=7)
ax2.legend(fontsize=7)
plt.tight_layout()
plt.savefig("dmu_Delta_m.png", dpi=200, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(3.47412, 0.6 * 3.47412))   # the new unknown
for i, (k, v) in enumerate(dm.items()):
    ax.plot(t1n, v, "-", lw=1.0, color=SET1_LIST[i], label=k)
ax.set_xscale("log")
ax.set_xlim(t1n[0], t1n[-1])
ax.set_xlabel(r"$T_1/T_c$")
ax.set_ylabel(r"$\delta\mu=\mu_a-\mu_b$")
ax.grid(alpha=0.3)
ax.tick_params(which="both", direction="in")
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("dmu_dmu.png", dpi=200, bbox_inches="tight")
plt.show()
