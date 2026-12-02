"""
Wisdom-Holman integrator (Wisdom & Holman 1991) in democratic heliocentric coordinates
(Duncan, Levison & Lee 1998), for systems with one dominant mass such as a star with planets.

Coordinates: heliocentric positions Q_i = q_i - q_0 and barycentric momenta P_i = p_i - m_i V_cm of
every body except the central one (index 0 = heaviest body). The Hamiltonian splits into
- Kepler part:      sum_i P_i^2 / (2 m_i) - G m_0 m_i / |Q_i|  (each body on its own Kepler orbit)
- interaction part: - sum_{i<j} G m_i m_j / |Q_i - Q_j|         (planet-planet, small)
- jump part:        |sum_i P_i|^2 / (2 m_0)                     (reflex motion of the star)
One step: jump dt/2, interaction kick dt/2, Kepler drift dt, kick dt/2, jump dt/2. Each piece is solved
exactly, so the method is symplectic and 2nd order, but its error is proportional to the planet / star
mass ratio (about 1e-3) times dt^2, much smaller than velocity Verlet with the same dt.
The Kepler drift uses universal variables (any orbit shape) with the Laguerre-Conway iteration.
_advance_tangent also carries a tangent vector through the linearised map (derivatives of every substep
by hand), for the Lyapunov exponent in analytics/stability.py. The substeps work on complex states too:
with x + i h dx the imaginary part follows the same linearised map (complex-step differentiation), which
the tests use to check the hand-written derivatives.
Optional general relativity (gr = 3 (G m_0)^2 / c^2, 0 = off): the potential -gr / |Q_i|^2 per unit mass of
every body around the central one (Nobili & Roxburgh 1986; Saha & Tremaine 1994). It depends on positions
only, so it goes into the kick and the map stays symplectic; averaged over an orbit it gives the
relativistic perihelion advance 6 pi G m_0 / (c^2 a (1 - e^2)) per orbit.
Not suited for close encounters between planets or a moon around a planet (the interaction is then
not small); the tests and the stability study use the Earth-Moon barycentre.
"""
import numpy as np
from numba import njit
from tqdm import tqdm


@njit(cache=True)
def _stumpff(z):
    """Stumpff functions c2(z), c3(z); series for small |z| avoids cancellation. z may be complex."""
    if abs(z) < 0.1:
        c2 = 1 / 2 - z / 24 + z**2 / 720 - z**3 / 40320 + z**4 / 3628800 - z**5 / 479001600
        c3 = 1 / 6 - z / 120 + z**2 / 5040 - z**3 / 362880 + z**4 / 39916800 - z**5 / 6227020800
    elif z.real > 0:
        s = np.sqrt(z)
        c2 = (1 - np.cos(s)) / z
        c3 = (s - np.sin(s)) / (s * z)
    else:
        s = np.sqrt(-z)
        c2 = (np.cosh(s) - 1) / -z
        c3 = (np.sinh(s) - s) / (s * -z)
    return c2, c3


@njit(cache=True)
def _universal_x(r, v, mu, dt):
    """
    Universal variable x of a Kepler drift by dt, solving
    r0 vr0 / sqrt(mu) x^2 c2 + (1 - alpha r0) x^3 c3 + r0 x = sqrt(mu) dt.
    Returns x and the scalars of the initial state it uses.
    """
    r0 = np.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    rv = r[0] * v[0] + r[1] * v[1] + r[2] * v[2]
    smu = np.sqrt(mu)
    alpha = 2 / r0 - v2 / mu                 # 1 / semi-major axis (negative for hyperbolic orbits)
    sigma = rv / smu
    if abs(smu * dt / r0**1.5) < 0.5:
        # short step: x = sqrt(mu) * integral of dt / r, Taylor series of 1 / r to third order in dt
        rd = rv / r0                          # dr/dt
        rdd = (v2 - rd * rd) / r0 - mu / (r0 * r0)
        x = smu * (dt / r0 - rd * dt * dt / (2 * r0 * r0) + (2 * rd * rd / r0**3 - rdd / (r0 * r0)) * dt**3 / 6)
    elif alpha.real > 0:
        x = smu * alpha * dt                  # long drift on an ellipse: mean motion
    else:
        x = smu * dt / r0
    for _ in range(50):
        z = alpha * x * x
        c2, c3 = _stumpff(z)
        f = sigma * x * x * c2 + (1 - alpha * r0) * x**3 * c3 + r0 * x - smu * dt
        fp = sigma * x * (1 - z * c3) + (1 - alpha * r0) * x * x * c2 + r0   # = |r| at the new point
        fpp = sigma * (1 - z * c2) + (1 - alpha * r0) * x * (1 - z * c3)
        n = 5.0                                # Laguerre-Conway, converges from poor guesses too
        root = np.sqrt(abs((n - 1) ** 2 * fp * fp - n * (n - 1) * f * fpp))
        dx = n * f / (fp + root if fp.real >= 0 else fp - root)
        x -= dx
        if abs(dx) <= 1e-15 * max(abs(x), 1e-300):
            break
    for _ in range(1):
        # Newton polish; also converges the imaginary part of complex states (linear, so one step is
        # enough), which the test above ignores
        z = alpha * x * x
        c2, c3 = _stumpff(z)
        f = sigma * x * x * c2 + (1 - alpha * r0) * x**3 * c3 + r0 * x - smu * dt
        x -= f / (sigma * x * (1 - z * c3) + (1 - alpha * r0) * x * x * c2 + r0)
    return x, r0, smu, alpha, sigma


@njit(cache=True)
def kepler_drift(r, v, mu, dt):
    """Move r, v (3,) along the Kepler orbit around a fixed mass with G M = mu for time dt, in place."""
    x, r0, smu, alpha, sigma = _universal_x(r, v, mu, dt)
    z = alpha * x * x
    c2, c3 = _stumpff(z)
    rn = sigma * x * (1 - z * c3) + (1 - alpha * r0) * x * x * c2 + r0
    f = 1 - x * x * c2 / r0
    g = dt - x**3 * c3 / smu
    fd = smu / (rn * r0) * x * (z * c3 - 1)
    gd = 1 - x * x * c2 / rn
    for k in range(3):
        rk = r[k]
        r[k] = f * rk + g * v[k]
        v[k] = fd * rk + gd * v[k]


@njit(cache=True)
def _stumpff_derivatives(z, c2, c3):
    """dc2/dz and dc3/dz; series for small |z| (the closed forms divide by z)."""
    if abs(z) < 0.1:
        d2 = -1 / 24 + z / 360 - z**2 / 13440 + z**3 / 907200 - z**4 / 95800320
        d3 = -1 / 120 + z / 2520 - z**2 / 120960 + z**3 / 9979200 - z**4 / 1245404160
    else:
        d2 = (1 - z * c3 - 2 * c2) / (2 * z)
        d3 = (c2 - 3 * c3) / (2 * z)
    return d2, d3


@njit(cache=True)
def kepler_drift_tangent(r, v, dr, dv, mu, dt):
    """
    kepler_drift of r, v and its linearisation applied to the tangent vector dr, dv, all in place.
    Forward-mode derivative of every scalar in kepler_drift; x is differentiated implicitly through
    F(x; r0, sigma, alpha) = 0, so dx = -(F_r0 dr0 + F_sigma dsigma + F_alpha dalpha) / F_x with F_x = r.
    """
    x, r0, smu, alpha, sigma = _universal_x(r, v, mu, dt)
    z = alpha * x * x
    c2, c3 = _stumpff(z)
    d2, d3 = _stumpff_derivatives(z, c2, c3)
    beta = 1 - alpha * r0
    rn = sigma * x * (1 - z * c3) + beta * x * x * c2 + r0
    f = 1 - x * x * c2 / r0
    g = dt - x**3 * c3 / smu
    fd = smu / (rn * r0) * x * (z * c3 - 1)
    gd = 1 - x * x * c2 / rn

    # derivatives of the initial-state scalars
    dr0 = (r[0] * dr[0] + r[1] * dr[1] + r[2] * dr[2]) / r0
    dv2 = 2 * (v[0] * dv[0] + v[1] * dv[1] + v[2] * dv[2])
    drv = dr[0] * v[0] + dr[1] * v[1] + dr[2] * v[2] + r[0] * dv[0] + r[1] * dv[1] + r[2] * dv[2]
    dalpha = -2 * dr0 / (r0 * r0) - dv2 / mu
    dsigma = drv / smu

    x2 = x * x
    x3 = x2 * x
    F_sigma = x2 * c2
    F_r0 = x - alpha * x3 * c3
    F_alpha = (sigma * x2 * d2 + beta * x3 * d3) * x2 - r0 * x3 * c3
    dx = -(F_sigma * dsigma + F_r0 * dr0 + F_alpha * dalpha) / rn

    dz = dalpha * x2 + 2 * alpha * x * dx
    dc2 = d2 * dz
    dc3 = d3 * dz
    dbeta = -(dalpha * r0 + alpha * dr0)

    df = -(2 * x * dx * c2 + x2 * dc2) / r0 + x2 * c2 * dr0 / (r0 * r0)
    dg = -(3 * x2 * dx * c3 + x3 * dc3) / smu
    drn = (dsigma * x * (1 - z * c3) + sigma * dx * (1 - z * c3) - sigma * x * (dz * c3 + z * dc3)
           + dbeta * x2 * c2 + beta * (2 * x * dx * c2 + x2 * dc2) + dr0)
    num = x * (z * c3 - 1)
    dnum = dx * (z * c3 - 1) + x * (dz * c3 + z * dc3)
    dfd = smu * (dnum / (rn * r0) - num * (drn * r0 + rn * dr0) / (rn * r0) ** 2)
    dgd = -(2 * x * dx * c2 + x2 * dc2) / rn + x2 * c2 * drn / (rn * rn)

    for k in range(3):
        rk, vk, drk, dvk = r[k], v[k], dr[k], dv[k]
        r[k] = f * rk + g * vk
        v[k] = fd * rk + gd * vk
        dr[k] = df * rk + f * drk + dg * vk + g * dvk
        dv[k] = dfd * rk + fd * drk + dgd * vk + gd * dvk


@njit(cache=True)
def _kick(Q, P, m, G, tolerance, dt, gr=0.0):
    """Planet-planet interaction for time dt (central body excluded), plus the relativistic term if gr > 0."""
    n = Q.shape[0]
    if gr != 0.0:
        for i in range(n):
            r2 = Q[i, 0] * Q[i, 0] + Q[i, 1] * Q[i, 1] + Q[i, 2] * Q[i, 2]
            # force -grad(-gr m / r^2) = -2 gr m Q / r^4
            s = -2.0 * gr * m[i] * dt / (r2 * r2)
            P[i, 0] += s * Q[i, 0]
            P[i, 1] += s * Q[i, 1]
            P[i, 2] += s * Q[i, 2]
    for i in range(n):
        for j in range(i + 1, n):
            dx = Q[j, 0] - Q[i, 0]
            dy = Q[j, 1] - Q[i, 1]
            dz = Q[j, 2] - Q[i, 2]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            if r.real < tolerance:
                r = tolerance + 0 * r
            s = G * m[i] * m[j] * dt / r**3
            P[i, 0] += s * dx
            P[i, 1] += s * dy
            P[i, 2] += s * dz
            P[j, 0] -= s * dx
            P[j, 1] -= s * dy
            P[j, 2] -= s * dz


@njit(cache=True)
def _jump(Q, P, m0, dt):
    """Reflex motion of the central body: every heliocentric position shifts by dt sum(P) / m0."""
    sx = P[:, 0].sum() * dt / m0
    sy = P[:, 1].sum() * dt / m0
    sz = P[:, 2].sum() * dt / m0
    for i in range(Q.shape[0]):
        Q[i, 0] += sx
        Q[i, 1] += sy
        Q[i, 2] += sz


@njit(cache=True)
def _advance(Q, P, m, m0, G, tolerance, dt, steps, gr=0.0):
    v = np.empty_like(Q[0])
    for _ in range(steps):
        _jump(Q, P, m0, dt / 2)
        _kick(Q, P, m, G, tolerance, dt / 2, gr)
        for i in range(Q.shape[0]):
            for k in range(3):
                v[k] = P[i, k] / m[i]
            kepler_drift(Q[i], v, G * m0, dt)
            for k in range(3):
                P[i, k] = v[k] * m[i]
        _kick(Q, P, m, G, tolerance, dt / 2, gr)
        _jump(Q, P, m0, dt / 2)


@njit(cache=True)
def _kick_tangent(Q, dQ, dP, m, G, dt, gr=0.0):
    """Linearised planet-planet kick on the tangent vector (uses Q before the kick; Q does not change)."""
    n = Q.shape[0]
    if gr != 0.0:
        for i in range(n):
            r2 = Q[i, 0] * Q[i, 0] + Q[i, 1] * Q[i, 1] + Q[i, 2] * Q[i, 2]
            # d(Q / r^4) = dQ / r^4 - 4 (Q . dQ) Q / r^6
            s = -2.0 * gr * m[i] * dt / (r2 * r2)
            t = 4.0 * (Q[i, 0] * dQ[i, 0] + Q[i, 1] * dQ[i, 1] + Q[i, 2] * dQ[i, 2]) / r2
            dP[i, 0] += s * (dQ[i, 0] - t * Q[i, 0])
            dP[i, 1] += s * (dQ[i, 1] - t * Q[i, 1])
            dP[i, 2] += s * (dQ[i, 2] - t * Q[i, 2])
    for i in range(n):
        for j in range(i + 1, n):
            d0 = Q[j, 0] - Q[i, 0]
            d1 = Q[j, 1] - Q[i, 1]
            d2 = Q[j, 2] - Q[i, 2]
            e0 = dQ[j, 0] - dQ[i, 0]
            e1 = dQ[j, 1] - dQ[i, 1]
            e2 = dQ[j, 2] - dQ[i, 2]
            r2 = d0 * d0 + d1 * d1 + d2 * d2
            r = np.sqrt(r2)
            s = G * m[i] * m[j] * dt / (r2 * r)
            # d(s d)/dd . e = s (e - 3 (d . e) d / r^2)
            t = 3 * (d0 * e0 + d1 * e1 + d2 * e2) / r2
            g0 = s * (e0 - t * d0)
            g1 = s * (e1 - t * d1)
            g2 = s * (e2 - t * d2)
            dP[i, 0] += g0
            dP[i, 1] += g1
            dP[i, 2] += g2
            dP[j, 0] -= g0
            dP[j, 1] -= g1
            dP[j, 2] -= g2


@njit(cache=True)
def _advance_tangent(Q, P, dQ, dP, m, m0, G, tolerance, dt, steps, gr=0.0):
    """_advance for real states, together with the tangent vector (dQ, dP) of the same map."""
    v = np.empty(3)
    dv = np.empty(3)
    for _ in range(steps):
        _jump(dQ, dP, m0, dt / 2)                 # linear in (Q, P), so the same function
        _jump(Q, P, m0, dt / 2)
        _kick_tangent(Q, dQ, dP, m, G, dt / 2, gr)
        _kick(Q, P, m, G, tolerance, dt / 2, gr)
        for i in range(Q.shape[0]):
            for k in range(3):
                v[k] = P[i, k] / m[i]
                dv[k] = dP[i, k] / m[i]
            kepler_drift_tangent(Q[i], v, dQ[i], dv, G * m0, dt)
            for k in range(3):
                P[i, k] = v[k] * m[i]
                dP[i, k] = dv[k] * m[i]
        _kick_tangent(Q, dQ, dP, m, G, dt / 2, gr)
        _kick(Q, P, m, G, tolerance, dt / 2, gr)
        _jump(dQ, dP, m0, dt / 2)
        _jump(Q, P, m0, dt / 2)


def relativity(G, m0, light_speed):
    """gr = 3 (G m0)^2 / c^2 of the relativistic potential; 0 without a speed of light."""
    return 0.0 if light_speed is None else 3.0 * (G * m0) ** 2 / float(light_speed) ** 2


def to_democratic(q, p, m, central):
    """Heliocentric positions and barycentric momenta of all bodies except `central`."""
    others = np.arange(len(m)) != central
    v_cm = p.sum(0) / m.sum()
    return q[others] - q[central], p[others] - m[others, None] * v_cm


def from_democratic(Q, P, m, central, x_cm, v_cm):
    """Inverse of to_democratic, given the centre of mass position and velocity."""
    others = np.arange(len(m)) != central
    q = np.empty((len(m), 3))
    p = np.empty((len(m), 3))
    q[central] = x_cm - m[others] @ Q / m.sum()
    q[others] = Q + q[central]
    p[others] = P + m[others, None] * v_cm
    p[central] = m[central] * v_cm - P.sum(0)
    return q, p


def wisdom_holman_integrator(n_vars, n_mass, time_steps, dt, G=1.0, tolerance=1e-12, show_progress=False,
                             force_calculator=None, softening=0.0, frozen_bodies=None, save_every=1, light_speed=None):
    """
    Same interface as the other integrators; force_calculator is ignored (direct sum over planet pairs).
    The heaviest body is the central one; it should dominate (at least 10 times any other body).
    light_speed: speed of light in the model's units to add general relativity around the central body.
    """
    if softening:
        raise ValueError("wisdom-holman does not support softening")
    if frozen_bodies:
        raise ValueError("wisdom-holman does not support frozen bodies")
    m = np.asarray(n_mass, dtype=float).ravel()
    central = int(np.argmax(m))
    if len(m) > 1 and m[central] < 10 * np.delete(m, central).max():
        raise ValueError("wisdom-holman needs one dominant mass (at least 10 times any other body)")
    q, p = n_vars[:, 0, :, 0], n_vars[:, 1, :, 0]
    Q, P = (np.ascontiguousarray(a) for a in to_democratic(q, p, m, central))
    m_others = np.ascontiguousarray(np.delete(m, central))
    x_cm, v_cm = m @ q / m.sum(), p.sum(0) / m.sum()
    gr = relativity(G, m[central], light_speed)

    bar = tqdm(total=time_steps - 1, desc="Wisdom-Holman") if show_progress else None
    for col in range(1, time_steps):
        _advance(Q, P, m_others, m[central], float(G), float(tolerance), float(dt), save_every, gr)
        t = col * save_every * dt
        n_vars[:, 0, :, col], n_vars[:, 1, :, col] = from_democratic(Q, P, m, central, x_cm + v_cm * t, v_cm)
        if bar:
            bar.update(1)
    if bar:
        bar.close()
    return n_vars
