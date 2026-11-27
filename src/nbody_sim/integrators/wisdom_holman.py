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
All steps also work on complex states: with x + i h dx (h tiny) the imaginary part follows the
linearised flow (tangent map) without cancellation errors (complex-step differentiation), which the
Lyapunov exponent in analytics/stability.py uses.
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
def kepler_drift(r, v, mu, dt):
    """
    Move r, v (3,) along the Kepler orbit around a fixed mass with G M = mu for time dt, in place.
    Universal variable x solves  r0 vr0 / sqrt(mu) x^2 c2 + (1 - alpha r0) x^3 c3 + r0 x = sqrt(mu) dt.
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
def _kick(Q, P, m, G, tolerance, dt):
    """Planet-planet interaction for time dt (central body excluded)."""
    n = Q.shape[0]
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
def _advance(Q, P, m, m0, G, tolerance, dt, steps):
    v = np.empty_like(Q[0])
    for _ in range(steps):
        _jump(Q, P, m0, dt / 2)
        _kick(Q, P, m, G, tolerance, dt / 2)
        for i in range(Q.shape[0]):
            for k in range(3):
                v[k] = P[i, k] / m[i]
            kepler_drift(Q[i], v, G * m0, dt)
            for k in range(3):
                P[i, k] = v[k] * m[i]
        _kick(Q, P, m, G, tolerance, dt / 2)
        _jump(Q, P, m0, dt / 2)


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
                             force_calculator=None, softening=0.0, frozen_bodies=None, save_every=1):
    """
    Same interface as the other integrators; force_calculator is ignored (direct sum over planet pairs).
    The heaviest body is the central one; it should dominate (at least 10 times any other body).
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

    bar = tqdm(total=time_steps - 1, desc="Wisdom-Holman") if show_progress else None
    for col in range(1, time_steps):
        _advance(Q, P, m_others, m[central], float(G), float(tolerance), float(dt), save_every)
        t = col * save_every * dt
        n_vars[:, 0, :, col], n_vars[:, 1, :, col] = from_democratic(Q, P, m, central, x_cm + v_cm * t, v_cm)
        if bar:
            bar.update(1)
    if bar:
        bar.close()
    return n_vars
