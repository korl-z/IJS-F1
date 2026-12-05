"""Band bottom (constant DOS) model of the BEC excitonic insulator, photons at T1, phonons at T2.

Phonons thermalize the quasiparticles at T2 around a common level mu*, photons (Fabry-Perot,
q -> 0, interband pairs only) fix mu*. Near Gamma: xi = xi_b + eps, eps = kk (2 - s), constant
DOS rho = 1 / (2 pi kk). Two solutions of the same equations:
    full  self consistent in Delta, xi_b, mu*, n_qp
    lin   first order in n_qp around the T = 0 state (frozen bands)
Equation numbers refer to EI_cavity.pdf, section 2.5.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipkm1, expit


def kern(om, w0, gam):
    """Photon line bracket J(Om) of the q -> 0 Fabry-Perot rate (eq. 216)."""
    z4 = (om**2 + gam**2) ** 2
    a = np.arctan((om - w0) / gam) + np.arctan((om + w0) / gam)
    l = np.log(((om - w0) ** 2 + gam**2) * ((om + w0) ** 2 + gam**2) / w0**4)
    return (1.0 + w0**2 * (om**2 - gam**2) / z4) * a + gam * om * w0**2 / z4 * l


def e_bind(v, ta, tb):
    """Exciton binding energy E_B of the lattice two body problem (eqs. 209, 210)."""
    w = 2.0 * (ta - tb)

    def f(lx):
        y = np.exp(lx) / w
        z = 2.0 + y
        return 2.0 / (np.pi * z) * ellipkm1(y * (z + 2.0) / z**2) - w / v

    return np.exp(brentq(f, np.log(1e-300 * w), np.log(1e6 * w)))


def setup(gap, ta, tb, v, w0, gam, uh=None):
    """Constants of the model as a dict."""
    kk = ta - tb                              # d xi / d s
    h = v if uh is None else uh               # Hartree coupling
    p = dict(gap=gap, ta=ta, tb=tb, v=v, h=h, kk=kk, w0=w0, gam=gam,
             rho=1.0 / (2.0 * np.pi * kk),    # DOS per unit xi at the band bottom (eq. 199)
             eb=e_bind(v, ta, tb),            # E_B
             xb0=0.5 * (gap + h) - 2.0 * kk)  # xi_b at m = -1 (eq. 200)
    p.update(zero(p))
    return p


def zero(p):
    """T = 0 state (eqs. 205 to 208): Delta_0, xi_b, E_0 and m_0."""
    b = (p["eb"] - 2.0 * p["xb0"]) / (1.0 - p["rho"] * p["h"])   # B = E_0 - xi_b
    if b <= 0.0:
        raise ValueError("E_B < 2 xi_b0: no order at T = 0")
    d = np.sqrt(p["eb"] * b)                                    # Delta^2 = E_B B
    xb = 0.5 * (p["eb"] - b)
    return dict(d0=d, x0=xb, e0=np.hypot(xb, d), m0=-1.0 + p["rho"] * b)


def eps(p, t1, t2):
    """Energy grid eps = xi - xi_b, up to the band top or well above the temperatures."""
    e = np.linspace(0.0, min(4.0 * p["kk"], 0.5 + 40.0 * max(t1, t2)), 4000)
    return e, e[1] - e[0]


def mustar(p, e, d, ep, t1, t2):
    """mu* from the photon pair balance (eq. 214):
    sum_eps J [N(2E, T1) (1 - f)^2 - (1 + N(2E, T1)) f^2] = 0, f = Fermi((E - mu) / T2)."""
    hv = 2.0 - 0.5 * (2.0 - ep / p["kk"]) ** 2              # photon vertex h(s), s = 2 - eps / kk
    jj = hv * (d / (2.0 * e)) ** 2 * kern(2.0 * e, p["w0"], p["gam"])
    n1 = 1.0 / np.expm1(np.minimum(2.0 * e / t1, 700.0))

    def bal(mu):
        lf, lh = -np.logaddexp(0, (e - mu) / t2), -np.logaddexp(0, -(e - mu) / t2)
        return np.sum(jj * (n1 * np.exp(2 * lh) - (1 + n1) * np.exp(2 * lf)))

    lo, hi = e.min() - 100.0 * max(t1, t2), e.min() + 30.0 * t2
    if not bal(lo) > 0:
        return 0.0
    while bal(hi) > 0:
        hi += 30.0 * t2
    return brentq(bal, lo, hi)


def full(p, t1, t2, eq=False, nit=3000, tol=1e-12):
    """Self consistent solution. eq = True: equilibrium at T2 (mu* = 0).

    Loop: E(eps) = sqrt((xi_b + eps)^2 + Delta^2), mu* (eq. 214), f = Fermi((E - mu*) / T2),
          I0 = int f / E deps,  I1 = rho int xi / E f deps,
          A = E_B exp(-2 I0)                    (gap equation, subtracted with E_B)
          B = (A - 2 xi_b0 + 2 h I1) / (1 - rho h)   (Hartree shift with m = -1 + rho B + 2 I1)
          Delta = sqrt(A B), xi_b = (A - B) / 2.
    """
    ep, de = eps(p, t1, t2)
    d, xb, mu = p["d0"], p["x0"], 0.0
    for _ in range(nit):
        xi = xb + ep
        e = np.hypot(xi, d)
        if not eq:
            mu = mustar(p, e, d, ep, t1, t2)
        f = expit(-(e - mu) / t2)
        i0, i1 = np.sum(f / e) * de, p["rho"] * np.sum(xi / e * f) * de
        a = p["eb"] * np.exp(-2.0 * i0)
        b = (a - 2.0 * p["xb0"] + 2.0 * p["h"] * i1) / (1.0 - p["rho"] * p["h"])
        nq = p["rho"] * np.sum(f) * de
        if b <= 0.0:
            return dict(d=0.0, xb=np.nan, m=np.nan, mu=mu, nqp=nq, ok=False)
        dn, xn = np.sqrt(a * b), 0.5 * (a - b)
        if abs(dn - d) + abs(xn - xb) < tol:
            break
        d, xb = d + 0.5 * (dn - d), xb + 0.5 * (xn - xb)
    return dict(d=dn, xb=xn, m=-1.0 + p["rho"] * b + 2.0 * i1, mu=mu, nqp=nq, ok=True)


def lin(p, t1, t2, eq=False):
    """First order in n_qp around the T = 0 state (eq. 212).

    Bands frozen at (Delta_0, xi_b0*, E_0); mu* and n_qp = rho int f deps on these bands.
    All quasiparticles at the band bottom: I0 = n_qp / (rho E_0), I1 = n_qp xi_b / E_0.
    dA = -2 E_B I0, dB = (dA + 2 h I1) / (1 - rho h),
    dDelta / Delta_0 = (dA / A + dB / B) / 2, d xi_b = (dA - dB) / 2, dm = rho dB + 2 I1.
    """
    ep, de = eps(p, t1, t2)
    d, xb, e0 = p["d0"], p["x0"], p["e0"]
    e = np.hypot(xb + ep, d)
    mu = 0.0 if eq else mustar(p, e, d, ep, t1, t2)
    nq = p["rho"] * np.sum(expit(-(e - mu) / t2)) * de
    i0, i1 = nq / (p["rho"] * e0), nq * xb / e0
    a0, b0 = e0 + xb, e0 - xb
    da = -2.0 * p["eb"] * i0
    db = (da + 2.0 * p["h"] * i1) / (1.0 - p["rho"] * p["h"])
    dd = 0.5 * d * (da / a0 + db / b0)
    return dict(d=max(d + dd, 0.0), xb=xb + 0.5 * (da - db), m=p["m0"] + p["rho"] * db + 2.0 * i1,
                mu=mu, nqp=nq, ok=d + dd > 0.0)
