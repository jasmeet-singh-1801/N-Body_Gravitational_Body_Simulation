"""
Tools for the stability study of the solar system: combine bodies, perturb initial data, osculating
orbital elements, the largest Lyapunov exponent and MEGNO.

States are (N, 2, 3) arrays [body, position / momentum, xyz] like one column of n_vars.
"""
import os

import numpy as np

from nbody_sim.integrators.compiled import verlet_direct
from nbody_sim.integrators.wisdom_holman import (
    _advance_tangent,
    from_democratic,
    to_democratic,
    wisdom_holman_integrator,
)
from nbody_sim.utils import to_com_frame


def merge_bodies(masses, state, i, j):
    """
    Replace bodies i and j by one body at their centre of mass with their total momentum
    (e.g. Earth and Moon by the Earth-Moon barycentre). Returns new masses and state.
    """
    m = np.asarray(masses, dtype=float).ravel()
    mass = m[i] + m[j]
    pos = (m[i] * state[i, 0] + m[j] * state[j, 0]) / mass
    mom = state[i, 1] + state[j, 1]
    keep = [k for k in range(len(m)) if k not in (i, j)]
    new_m = np.insert(m[keep], min(i, j), mass)
    new_state = np.insert(state[keep], min(i, j), np.stack([pos, mom]), axis=0)
    return new_m, new_state


def perturb(masses, state, size, rng, bodies=None):
    """
    Move each body in `bodies` (default: all but the first) by `size` in a random direction,
    then shift back to the centre-of-mass frame. Momenta are left unchanged.
    """
    out = state.copy()
    bodies = range(1, len(state)) if bodies is None else bodies
    for b in bodies:
        direction = rng.standard_normal(3)
        out[b, 0] += size * direction / np.linalg.norm(direction)
    q, p = to_com_frame(masses, out[:, 0], out[:, 1])
    out[:, 0], out[:, 1] = q, p
    return out


def orbital_elements(r, v, mu):
    """
    Osculating semi-major axis a and eccentricity e of relative orbits.
    r, v: (..., 3) relative position and velocity, mu = G (m_central + m_body).
    """
    r_abs = np.linalg.norm(r, axis=-1)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), r_abs.shape)  # one mu per orbit, also for the xyz division
    with np.errstate(divide="ignore", invalid="ignore"):  # the central body itself has r = 0
        energy = 0.5 * np.sum(v * v, axis=-1) - mu / r_abs
        a = -mu / (2 * energy)
        h = np.cross(r, v)
        e_vec = np.cross(v, h) / mu[..., None] - r / r_abs[..., None]
    return a, np.linalg.norm(e_vec, axis=-1)


def heliocentric_elements(n_vars, masses, G=1.0, central=0):
    """a and e of every body relative to the central body, shape (N, T); the central body gives nan."""
    m = np.asarray(masses, dtype=float).ravel()
    r = n_vars[:, 0] - n_vars[central, 0]                       # (N, 3, T)
    v = n_vars[:, 1] / m[:, None, None] - n_vars[central, 1] / m[central]
    mu = G * (m[central] + m)
    a, e = orbital_elements(np.moveaxis(r, 1, -1), np.moveaxis(v, 1, -1), mu[:, None])
    a[central] = np.nan
    e[central] = np.nan
    return a, e


def phase_distance(a, b, masses):
    """Distance in phase space between two states, positions and velocities together."""
    m = np.asarray(masses, dtype=float).ravel()[:, None]
    dq = a[:, 0] - b[:, 0]
    dv = a[:, 1] / m - b[:, 1] / m
    return np.sqrt(np.sum(dq * dq) + np.sum(dv * dv))


def _advance(state, masses, steps, dt, tolerance, integrator="wisdom-holman"):
    n_vars = np.zeros(state.shape + (2,))
    n_vars[..., 0] = state
    if integrator == "wisdom-holman":
        wisdom_holman_integrator(n_vars, masses, 2, dt, 1.0, tolerance, save_every=steps)
    elif integrator == "velocity-verlet":
        verlet_direct(n_vars, masses, 2, dt, 1.0, tolerance, save_every=steps)
    else:
        raise ValueError(f"unknown integrator {integrator}")
    return n_vars[..., 1]


def lyapunov_benettin(masses, state, deviation, n_intervals, steps_per_interval, dt, tolerance=1e-12,
                      integrator="wisdom-holman"):
    """
    Finite-time largest Lyapunov exponent by renormalisation (Benettin et al. 1980).
    A reference and a copy (state + deviation) run side by side; after every interval the phase-space
    distance d is measured, log(d / d0) is added up and the copy is scaled back to distance d0 along the
    same direction, so the separation never grows large. Regular motion: lambda(t) keeps falling (about
    ln(t) / t); chaos: lambda(t) levels off at the Lyapunov exponent.
    Returns lambda after each interval (per time unit) and the reference states (n_intervals + 1, N, 2, 3).
    """
    m = np.asarray(masses, dtype=float).ravel()
    ref = state.copy()
    copy = state + deviation
    d0 = phase_distance(copy, ref, m)
    lam = np.empty(n_intervals)
    refs = np.empty((n_intervals + 1,) + state.shape)
    refs[0] = ref
    log_sum = 0.0
    for k in range(n_intervals):
        ref = _advance(ref, m, steps_per_interval, dt, tolerance, integrator)
        copy = _advance(copy, m, steps_per_interval, dt, tolerance, integrator)
        d = phase_distance(copy, ref, m)
        log_sum += np.log(d / d0)
        copy = ref + (copy - ref) * (d0 / d)
        lam[k] = log_sum / ((k + 1) * steps_per_interval * dt)
        refs[k + 1] = ref
    return lam, refs


def secular_deviation(Q, P, dQ, dP, m_planets, m_central):
    """
    Size of a tangent vector (dQ, dP) in the eccentricity vector e and orbit normal h / |h| of each planet,
    shape (planets,). Democratic coordinates as in wisdom_holman (heliocentric Q, barycentric P), osculating
    heliocentric orbits with mu = G (m_central + m). Moving along a Kepler orbit changes neither, so the
    linear orbital shear that dominates the full tangent vector is not counted here.
    """
    mi = m_planets[:, None]
    r, v = Q, P / mi + P.sum(0) / m_central
    dr, dv = dQ, dP / mi + dP.sum(0) / m_central
    h, dh = np.cross(r, v), np.cross(dr, v) + np.cross(r, dv)
    rn = np.linalg.norm(r, axis=1)[:, None]
    de = (np.cross(dv, h) + np.cross(v, dh)) / (m_central + mi) - dr / rn + r * np.sum(r * dr, 1)[:, None] / rn**3
    hn = np.linalg.norm(h, axis=1)[:, None]
    dn = dh / hn - h * np.sum(h * dh, 1)[:, None] / hn**3
    return np.sqrt(np.sum(de * de, 1) + np.sum(dn * dn, 1))


def megno(t, log_growth):
    """
    MEGNO of Cincotta & Simo, A&AS 147, 205 (2000), from the log of the size of a tangent vector:
    Y(t) = (2 / t) int_0^t s dL/ds ds and its running mean <Y>(t) = (1 / t) int_0^t Y ds, with L = ln|delta|.
    Limits: |delta| bounded -> <Y> -> 0, |delta| ~ t (shear) -> 2, |delta| ~ exp(lambda t)
    -> lambda t / 2, so 2 + lambda t / 2 when both are present. Only differences of L enter, so the series can
    start at any value. The integrals start at t[0] (0 for a tangent vector started at size 1; a later start
    leaves out a part that decays like t[0] / t). Trapezoidal rule, so L must change little between samples.
    Returns Y and <Y>, shape of t, both 0 at t[0].
    """
    t = np.asarray(t, dtype=float)
    log_growth = np.asarray(log_growth, dtype=float)
    weighted = np.concatenate([[0.0], np.cumsum(0.5 * (t[1:] + t[:-1]) * np.diff(log_growth))])
    y = np.zeros_like(t)
    y[1:] = 2 * weighted[1:] / t[1:]
    area = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    mean = np.zeros_like(t)
    mean[1:] = area[1:] / t[1:]
    return y, mean


def lyapunov_variational(masses, state, deviation, n_intervals, steps_per_interval, dt, tolerance=1e-12,
                         checkpoint=None, checkpoint_every=1000, progress=None, gr=0.0):
    """
    Largest Lyapunov exponent from the tangent vector of the Wisdom-Holman map (Benettin renormalisation,
    but no second orbit): the linearised map is applied to the tangent vector alongside the orbit
    (wisdom_holman._advance_tangent), which is renormalised after every interval. Two nearby orbits
    (lyapunov_benettin) fail for fast planets like Mercury: their round-off differences in the semi-major
    axis add up like a random walk and the orbital shear stretches them, which looks like exponential
    growth even for a single planet. The tangent vector has round-off only relative to itself.
    Distance: heliocentric positions and velocities of the planets. Returns lam and refs as lyapunov_benettin,
    and secular (n_intervals, planets): ln of the size of the unnormalised tangent vector in e and h / |h|
    of each planet (secular_deviation). The full vector grows like t from the shear alone, ln(t / period)
    is about 21 for Mercury at 50 Myr, which hides a Lyapunov time of 5 Myr until about 100 Myr.
    The secular part has no orbital shear, but regular motion still grows it like ln t (the secular frequencies
    depend on the initial data), far slower than the full vector; chaos adds t / tau.
    checkpoint: file for the full state every checkpoint_every intervals; if it exists (same run parameters)
    the run continues from it, with the same result as without the interruption.
    progress(intervals_done, lam): called after every checkpoint.
    gr: relativistic term of wisdom_holman (3 (G m_sun)^2 / c^2 in model units, 0 = Newtonian).
    """
    m = np.asarray(masses, dtype=float).ravel()
    c = int(np.argmax(m))
    others = np.ascontiguousarray(np.delete(m, c))
    x_cm, v_cm = m @ state[:, 0] / m.sum(), state[:, 1].sum(0) / m.sum()
    Q, P, dQ, dP = (np.ascontiguousarray(a) for a in (*to_democratic(state[:, 0], state[:, 1], m, c),
                                                       *to_democratic(deviation[:, 0], deviation[:, 1], m, c)))

    def norm(dq, dp):
        dv = dp / others[:, None]
        return np.sqrt(np.sum(dq * dq) + np.sum(dv * dv))

    d0 = norm(dQ, dP)
    dQ /= d0
    dP /= d0
    lam = np.empty(n_intervals)
    refs = np.empty((n_intervals + 1,) + state.shape)
    refs[0] = state
    secular = np.empty((n_intervals, len(others)))
    log_sum = 0.0
    start = 0
    params = np.array([n_intervals, steps_per_interval, dt, tolerance, *m, *state.ravel(), *deviation.ravel()]
                      + ([gr] if gr else []))  # Newtonian runs keep the parameters of their old checkpoints
    if checkpoint is not None and os.path.exists(checkpoint):
        with np.load(checkpoint) as ck:
            if ck["params"].shape != params.shape or not np.array_equal(ck["params"], params):
                raise ValueError(f"{checkpoint} belongs to a run with other parameters")
            Q, P, dQ, dP = (np.ascontiguousarray(ck[k]) for k in ("Q", "P", "dQ", "dP"))
            log_sum, start = float(ck["log_sum"]), int(ck["done"])
            lam[:start], refs[:start + 1] = ck["lam"], ck["refs"]
            secular[:start] = ck["secular"] if "secular" in ck else np.nan  # checkpoint written before secular

    def save(done):
        tmp = f"{checkpoint}.tmp.npz"
        np.savez(tmp, params=params, Q=Q, P=P, dQ=dQ, dP=dP, log_sum=log_sum, done=done,
                 lam=lam[:done], refs=refs[:done + 1], secular=secular[:done])
        os.replace(tmp, checkpoint)  # a crash during the write leaves the previous checkpoint intact

    for k in range(start, n_intervals):
        _advance_tangent(Q, P, dQ, dP, others, m[c], 1.0, float(tolerance), float(dt), steps_per_interval, float(gr))
        growth = norm(dQ, dP)
        log_sum += np.log(growth)
        dQ /= growth
        dP /= growth
        lam[k] = log_sum / ((k + 1) * steps_per_interval * dt)
        secular[k] = log_sum + np.log(secular_deviation(Q, P, dQ, dP, others, m[c]))
        t = (k + 1) * steps_per_interval * dt
        q, p = from_democratic(Q, P, m, c, x_cm + v_cm * t, v_cm)
        refs[k + 1, :, 0], refs[k + 1, :, 1] = q, p
        if (k + 1) % checkpoint_every == 0 and k + 1 < n_intervals:
            if checkpoint is not None:
                save(k + 1)
            if progress is not None:
                progress(k + 1, lam[k])
    return lam, refs, secular
