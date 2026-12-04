import numpy as np


class TwoBodySolution:
    def find_anomaly(self, M_n, e):
        """Eccentric anomaly E (e < 1) or hyperbolic anomaly H (e > 1) from the mean anomaly M_n, by Newton."""
        if e < 1:
            E_n = M_n + e * np.sin(M_n) if e < 0.8 else np.pi
            for _ in range(100):
                f = E_n - e * np.sin(E_n) - M_n
                fp = 1 - e * np.cos(E_n)
                E_new = E_n - f / fp
                if np.abs(E_new - E_n) < 1e-8:  # Newton: the returned value is accurate to ~1e-16
                    return E_new
                E_n = E_new

        elif e > 1:
            H_n = np.arcsinh(M_n / e)
            for _ in range(100):
                f = e * np.sinh(H_n) - H_n - M_n
                fp = e * np.cosh(H_n) - 1
                H_new = H_n - f / fp
                if np.abs(H_new - H_n) < 1e-8:
                    return H_new
                H_n = H_new

        else:
            raise ValueError("parabolic orbit (e = 1) has no Kepler anomaly")
        raise RuntimeError(f"Kepler equation did not converge for M = {M_n}, e = {e}")

    def generate_analytical_trajectory(self, time_steps, dt=None, vars_=None, mass=None, **kwargs):
        """
        Exact two-body motion (Kepler) from the initial state in column 0 of vars_ (N=2, 2, 3, T), G = 1,
        for elliptic, hyperbolic and parabolic orbits. Columns 1 ... time_steps - 1 (t = k dt) are filled in
        place and vars_ is returned.
        """
        if dt is None:
            raise TypeError("dt must be provided.")

        m1 = mass[0]
        m2 = mass[1]

        r1_0 = vars_[0, 0, :, 0]
        r2_0 = vars_[1, 0, :, 0]

        v1_0 = vars_[0, 1, :, 0] / m1
        v2_0 = vars_[1, 1, :, 0] / m2

        G = 1
        M = m1 + m2
        mu = G * M

        # the centre of mass moves uniformly; the relative vector r = r2 - r1 is a Kepler orbit
        R_CM_0 = (m1 / M) * r1_0 + (m2 / M) * r2_0
        V_CM_0 = (m1 / M) * v1_0 + (m2 / M) * v2_0

        r = r2_0 - r1_0
        r_mag = np.linalg.norm(r)

        v = v2_0 - v1_0
        v_mag = np.linalg.norm(v)

        # orbital plane: angular momentum h is its normal, the eccentricity vector points to the pericentre
        h = np.cross(r, v)
        h_mag = np.linalg.norm(h)
        normed_h = h / h_mag

        vxh = np.cross(v, h)
        e = (vxh / mu) - (r / np.linalg.norm(r))
        e_mag = np.linalg.norm(e)
        normed_e = e / e_mag

        k = np.cross(normed_h, normed_e)
        normed_k = k / np.linalg.norm(k)

        epsilon = (v_mag ** 2) / 2 - mu / r_mag  # specific orbital energy
        a = -1 * mu / (2 * epsilon)  # semi-major axis

        t_set = np.arange(time_steps) * dt

        def store_pos_and_mom(xdash, ydash, v_xdash, v_ydash, time_index):
            """Relative position and velocity in the orbital plane (along e, k) -> both bodies in vars_."""
            r_new = xdash * normed_e + ydash * normed_k
            v_new = v_xdash * normed_e + v_ydash * normed_k
            R_CM_new = R_CM_0 + V_CM_0 * t_set[time_index]

            vars_[0, 0, :, time_index] = R_CM_new - (m2 / M) * r_new
            vars_[1, 0, :, time_index] = R_CM_new + (m1 / M) * r_new
            vars_[0, 1, :, time_index] = (V_CM_0 - (m2 / M) * v_new) * m1
            vars_[1, 1, :, time_index] = (V_CM_0 + (m1 / M) * v_new) * m2

        if e_mag < 1:
            # eccentric anomaly E of the initial state; the mean anomaly M = E - e sin E grows uniformly
            cos_E_0 = (1 - (r_mag / a)) / e_mag
            sin_E_0 = np.dot(r, v) / (e_mag * np.sqrt(mu * a))

            E_0 = np.arctan2(sin_E_0, cos_E_0)
            M_0 = E_0 - e_mag * np.sin(E_0)
            n = np.sqrt(mu / (a ** 3))  # mean motion

            for index in range(1, len(t_set)):
                M_new = (M_0 + n * t_set[index]) % (2 * np.pi)
                E_new = self.find_anomaly(M_new, e_mag)

                x_dash = a * (np.cos(E_new) - e_mag)
                y_dash = a * np.sin(E_new) * np.sqrt(1 - e_mag ** 2)

                v_x_dash = -1 * np.sqrt(mu * a) * np.sin(E_new) / (a * (1 - e_mag * np.cos(E_new)))
                v_y_dash = np.sqrt(mu * a * (1 - e_mag ** 2)) * np.cos(E_new) / (a * (1 - e_mag * np.cos(E_new)))

                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)

        elif e_mag > 1:
            # hyperbolic anomaly H; here M = e sinh H - H grows uniformly
            cosh_H_0 = (1 + (r_mag / np.abs(a))) / e_mag
            sinh_H_0 = np.dot(r, v) / (e_mag * np.sqrt(mu * np.abs(a)))

            H_0 = np.log(sinh_H_0 + cosh_H_0)
            M_0 = e_mag * np.sinh(H_0) - H_0
            n = np.sqrt(mu / (np.abs(a) ** 3))

            for index in range(1, len(t_set)):
                M_new = (M_0 + n * t_set[index])
                H_new = self.find_anomaly(M_new, e_mag)

                x_dash = np.abs(a) * (e_mag - np.cosh(H_new))
                y_dash = np.abs(a) * np.sinh(H_new) * np.sqrt(max(0, (e_mag ** 2) - 1))

                v_x_dash = -1 * np.sqrt(mu * np.abs(a)) * np.sinh(H_new) / (
                            np.abs(a) * (e_mag * np.cosh(H_new) - 1))
                v_y_dash = np.sqrt(mu * np.abs(a) * (e_mag ** 2 - 1)) * np.cosh(H_new) / (
                            np.abs(a) * (e_mag * np.cosh(H_new) - 1))

                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)

        else:
            # parabola: semi-latus rectum p, pericentre distance q, Barker's equation for the true anomaly
            p = (np.linalg.norm(h) ** 2) / mu
            q = p / 2

            theta_0 = np.arccos((p / r_mag) - 1)
            B_0 = np.tan(theta_0) + (1 / 3) * (np.tan(theta_0) ** 3)
            t_p = -1 * B_0 * np.sqrt(2 * (q ** 3) / mu)  # time of pericentre passage

            for index in range(1, len(t_set)):
                B_new = np.sqrt(mu / (2 * q ** 3)) * (t_set[index] - t_p)

                # closed-form solution of Barker's cubic
                s = (3 / 2) * B_new
                w = (s + np.sqrt(1 + s ** 2)) ** (1 / 3)
                x = w - (1 / w)

                theta_new = 2 * np.arctan(x)

                r_mag_new = p / (1 + np.cos(theta_new))
                x_dash = r_mag_new * np.cos(theta_new)
                y_dash = r_mag_new * np.sin(theta_new)

                v_x_dash = -1 * np.sqrt(mu / p) * np.sin(theta_new)
                v_y_dash = np.sqrt(mu / p) * (1 + np.cos(theta_new))

                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)

        return vars_
