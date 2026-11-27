"""
Tools for the stability study of the solar system: combine bodies, perturb initial data, osculating
orbital elements and the largest Lyapunov exponent.

States are (N, 2, 3) arrays [body, position / momentum, xyz] like one column of n_vars.
"""
import numpy as np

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
    from nbody_sim.integrators.compiled import verlet_direct
    from nbody_sim.integrators.wisdom_holman import wisdom_holman_integrator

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


def lyapunov_variational(masses, state, deviation, n_intervals, steps_per_interval, dt, tolerance=1e-12):
    """
    Largest Lyapunov exponent from the tangent vector of the Wisdom-Holman map (Benettin renormalisation,
    but no second orbit). The integration runs on complex states x + i h dx, so the imaginary part
    follows the linearised flow (complex-step differentiation). Two nearby orbits (lyapunov_benettin)
    fail for fast planets like Mercury: their round-off differences in the semi-major axis add up like a
    random walk and the orbital shear stretches them, which looks like exponential growth even for a
    single planet. The tangent vector has round-off only relative to itself.
    Distance: heliocentric positions and velocities of the planets. Same returns as lyapunov_benettin.
    """
    from nbody_sim.integrators.wisdom_holman import _advance as wh_advance
    from nbody_sim.integrators.wisdom_holman import from_democratic, to_democratic

    m = np.asarray(masses, dtype=float).ravel()
    c = int(np.argmax(m))
    others = np.delete(m, c)
    x_cm, v_cm = m @ state[:, 0] / m.sum(), state[:, 1].sum(0) / m.sum()
    Q, P = to_democratic(state[:, 0], state[:, 1], m, c)
    dQ, dP = to_democratic(deviation[:, 0], deviation[:, 1], m, c)

    def norm(dq, dp):
        dv = dp / others[:, None]
        return np.sqrt(np.sum(dq * dq) + np.sum(dv * dv))

    h = 1e-100 / norm(dQ, dP)  # tiny, so terms of order h^2 vanish next to the real part
    Qc = np.ascontiguousarray(Q + 1j * h * dQ)
    Pc = np.ascontiguousarray(P + 1j * h * dP)
    lam = np.empty(n_intervals)
    refs = np.empty((n_intervals + 1,) + state.shape)
    refs[0] = state
    log_sum = 0.0
    for k in range(n_intervals):
        wh_advance(Qc, Pc, others, m[c], 1.0, float(tolerance), float(dt), steps_per_interval)
        growth = norm(Qc.imag, Pc.imag) / 1e-100
        log_sum += np.log(growth)
        Qc.imag /= growth
        Pc.imag /= growth
        lam[k] = log_sum / ((k + 1) * steps_per_interval * dt)
        t = (k + 1) * steps_per_interval * dt
        q, p = from_democratic(Qc.real, Pc.real, m, c, x_cm + v_cm * t, v_cm)
        refs[k + 1, :, 0], refs[k + 1, :, 1] = q, p
    return lam, refs
