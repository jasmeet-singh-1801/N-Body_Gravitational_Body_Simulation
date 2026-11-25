import numpy as np

class TwoBodySolution():

    def find_anomaly(self, M_n, e):
        """Calculating the geometric anomaly E_new for elliptical orbits and H_new for hyperbolic orbits.

        INPUTS:
        M_n: float
            Mean anomaly value used for calculating the geometric anomaly at the new time point.
        e: float
            Eccentricity value (for e<1, orbit is elliptic; else, orbit is hyperbolic).

        OUTPUTS:
        E_new (or H_new): float
            Geometric anomaly value at the new time point.
        """

        # Elliptical Case
        if e < 1:
            E_n = M_n + e * np.sin(M_n) if e < 0.8 else np.pi
            for _ in range(100):
                f = E_n - e * np.sin(E_n) - M_n
                fp = 1 - e * np.cos(E_n)
                E_new = E_n - f / fp
                if np.abs(E_new - E_n) < 1e-8: return E_new
                E_n = E_new

        # Hyperbolic Case
        elif e > 1:
            # Initial guess for H
            H_n = np.arcsinh(M_n / e)
            for _ in range(100):
                f = e * np.sinh(H_n) - H_n - M_n
                fp = e * np.cosh(H_n) - 1
                H_new = H_n - f / fp
                if np.abs(H_new - H_n) < 1e-8: return H_new
                H_n = H_new

        # Parabolic Case
        else:
            return 0

    def generate_analytical_trajectory(self, time_steps, dt=None, vars_=None, mass=None, **kwargs):
        """Returns the trajectories of the 2 bodies in a 2-body gravitational system with initial position vectors r1_0, r2_0 and velocity vectors v1_0, v2_0 for a time period of t.

        INPUTS:
        time_steps: float
            The number of time steps for which the calculation is done.
        delta_t: float
            Time interval to be used in the calculation.
        vars_: NumPy array
            Array with index [body_index, variable_index (0 - position, 1 - momentum), coordinate_index (0 - x, 1 - y, 2 - z), list of variable values with time].
        mass: NumPy array
            Array with masses of bodies.

        OUTPUTS:
        r1: NumPy array
            Positions for body 1 propagated over time (each i'th column lists the 3D position vector of body 1 at time t = i*delta_t).
        r2: NumPy array
            Positions for body 1 propagated over time (each i'th column lists the 3D position vector of body 2 at time t = i*delta_t).
        t_set: NumPy array
            Array of time points for which the calculation was done.
        """
        if dt is None:
            raise TypeError("dt must be provided.")


        # ----- 1. SETUP -----

        # Initializing required base variables
        m1 = mass[0]
        m2 = mass[1]

        r1_0 = vars_[0, 0, :, 0]
        r2_0 = vars_[1, 0, :, 0]

        v1_0 = vars_[0, 1, :, 0] / m1
        v2_0 = vars_[1, 1, :, 0] / m2

        G = 1
        M = m1 + m2
        miu_gp = G * M

        # Initial center of mass position and velocity vectors
        R_CM_0 = (m1 / M) * r1_0 + (m2 / M) * r2_0  # initial center of mass position vector
        V_CM_0 = (m1 / M) * v1_0 + (m2 / M) * v2_0  # initial center of mass velocity vector

        # Calculating the relative position and velocity vectors of m2 with respect to m1
        r = r2_0 - r1_0  # r is the vector extending from m1 in the direction of m2
        r_mag = np.linalg.norm(r)

        v = v2_0 - v1_0  # relative velocity of m2 with respect to m1
        v_mag = np.linalg.norm(v)

        # ----- 2. DEFINING THE 3D ORBITAL GEOMETRY -----

        # Calculating the specific angular momentum vector (this vector is perpendicular to the orbital plane and remains constant in time)
        h = np.cross(r, v)
        h_mag = np.linalg.norm(h)
        normed_h = h / h_mag

        # Calculating the eccentricity vector (this is the same as the periapsis vector and remains constant in time)
        vxh = np.cross(v, h)
        e = (vxh / miu_gp) - (r / np.linalg.norm(r))
        e_mag = np.linalg.norm(e)
        normed_e = e / e_mag
        print(f"Value of e = {e_mag}")

        # Calculating a vector perpendicular to both h and e
        k = np.cross(normed_h, normed_e)
        normed_k = k / np.linalg.norm(k)

        # Calculating the specific orbital energy (epsilon) and the semi-major axis (a)
        epsilon = (v_mag ** 2) / 2 - miu_gp / r_mag  # specific orbital energy
        a = -1 * miu_gp / (2 * epsilon)  # semi-major axis

        # ----- 3. PROPAGATING THE POSITION VECTOR THROUGH TIME -----

        # Creating an array of time points
        t_set = np.linspace(0, time_steps * dt, time_steps + 1)

        # Define a function for calculating and storing propagated position and velocity vectors

        def store_pos_and_mom(xdash, ydash, v_xdash, v_ydash, time_index):

            """ A helper function to store the positions and momenta calculated at each new time point in the vars_ array."""

            # Calculating the new relative position vector placement (r_new) in 3D space
            r_new = xdash * normed_e + ydash * normed_k

            # Calculating the new relative velocity vector (v_new) in 3D space
            v_new = v_xdash * normed_e + v_ydash * normed_k

            # Calculating the new centre of mass (R_CM_new)
            R_CM_new = R_CM_0 + V_CM_0 * t_set[time_index]

            # Calculating the new actual position vectors of body 1 and body 2
            r1_new = R_CM_new - (m2 / M) * r_new  # body 1
            r2_new = R_CM_new + (m1 / M) * r_new  # body 2

            # Calculating the new actual velocity vectors of body 1 and body 2
            v1_new = V_CM_0 - (m2 / M) * v_new  # body 1
            v2_new = V_CM_0 + (m1 / M) * v_new  # body 2

            # Modifying the 'vars_' array with the time propagated position coordinates and momenta
            vars_[0, 0, 0, time_index] = r1_new[0]
            vars_[0, 0, 1, time_index] = r1_new[1]
            vars_[0, 0, 2, time_index] = r1_new[2]
            vars_[1, 0, 0, time_index] = r2_new[0]
            vars_[1, 0, 1, time_index] = r2_new[1]
            vars_[1, 0, 2, time_index] = r2_new[2]

            vars_[0, 1, 0, time_index] = v1_new[0] * m1
            vars_[0, 1, 1, time_index] = v1_new[1] * m1
            vars_[0, 1, 2, time_index] = v1_new[2] * m1
            vars_[1, 1, 0, time_index] = v2_new[0] * m2
            vars_[1, 1, 1, time_index] = v2_new[1] * m2
            vars_[1, 1, 2, time_index] = v2_new[2] * m2

        if e_mag < 1:  # for elliptic orbit (e < 1)

            # Calculating the initial eccentric anomaly (geometry-based angle) which is used in the Kepler's solution to the two body problem
            cos_E_0 = (1 - (r_mag / a)) / e_mag
            sin_E_0 = np.dot(r, v) / (e_mag * np.sqrt(miu_gp * a))

            E_0 = np.arctan2(sin_E_0, cos_E_0)

            # Calculating the initial time angle (M_0) which is the only angle that grows at a constant rate
            M_0 = E_0 - e_mag * np.sin(E_0)

            # Calculating mean motion (n) which is the same as the angular speed
            n = np.sqrt(miu_gp / (a ** 3))

            # Calculating position vectors over time for the time points in array 't_set'
            for index in range(1, len(t_set)):
                # Calculating the new time angle (M_new)
                M_new = (M_0 + n * t_set[index]) % (
                            2 * np.pi)  # ensures that the time-based angle remains between 0 and 2*pi radians

                # Calculating the new eccentricity angle (E_new)
                E_new = self.find_anomaly(M_new, e_mag)

                # Calculating the prefactors for the calculation of the new relative position vector placement (r_new) in 3D space
                x_dash = a * (np.cos(E_new) - e_mag)
                y_dash = a * np.sin(E_new) * np.sqrt(1 - e_mag ** 2)

                # Calculating the prefactors for the calculation of the new relative velocity vector (v_new) in 3D space
                v_x_dash = -1 * np.sqrt(miu_gp * a) * np.sin(E_new) / (a * (1 - e_mag * np.cos(E_new)))
                v_y_dash = np.sqrt(miu_gp * a * (1 - e_mag ** 2)) * np.cos(E_new) / (a * (1 - e_mag * np.cos(E_new)))

                # Adding the time propagated position and momenta vectors to vars_
                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)


        elif e_mag > 1:  # for hyperbolic orbit (e > 1)

            # Calculating the initial hyperbolic anomaly (H_0)
            cosh_H_0 = (1 + (r_mag / np.abs(a))) / e_mag
            sinh_H_0 = np.dot(r, v) / (e_mag * np.sqrt(miu_gp * np.abs(a)))

            H_0 = np.log(sinh_H_0 + cosh_H_0)

            # Calculating the initial time angle (M_0)
            M_0 = e_mag * np.sinh(H_0) - H_0

            # Calculating mean motion (n)
            n = np.sqrt(miu_gp / (np.abs(a) ** 3))

            # Calculating position vectors over time for the time points in array 't_set'
            for index in range(1, len(t_set)):
                # Calculating the new time angle (M_new)
                M_new = (M_0 + n * t_set[index])

                # Calculating the new hyperbolic angle (H_new)
                H_new = self.find_anomaly(M_new, e_mag)

                # Calculating the new relative position vector placement (r_new) in 3D space
                x_dash = np.abs(a) * (e_mag - np.cosh(H_new))
                y_dash = np.abs(a) * np.sinh(H_new) * np.sqrt(max(0, (e_mag ** 2) - 1))

                # Calculating the new relative velocity vector (v_new) in 3D space
                v_x_dash = -1 * np.sqrt(miu_gp * np.abs(a)) * np.sinh(H_new) / (
                            np.abs(a) * (e_mag * np.cosh(H_new) - 1))
                v_y_dash = np.sqrt(miu_gp * np.abs(a) * (e_mag ** 2 - 1)) * np.cosh(H_new) / (
                            np.abs(a) * (e_mag * np.cosh(H_new) - 1))

                # Adding the time propagated position and momenta vectors to vars_
                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)


        else:

            # Calculating parameter (p) and periapsis distance (q)
            p = (np.linalg.norm(h) ** 2) / miu_gp
            q = p / 2

            # Calculating the initial true anomaly (theta_0)
            theta_0 = np.arccos((p / r_mag) - 1)

            # Calculating the initial parabolic mean motion (B_0) using the Barker's equation
            B_0 = np.tan(theta_0) + (1 / 3) * (np.tan(theta_0) ** 3)

            # Calculating the time of periapsis (t_p)
            t_p = -1 * B_0 * np.sqrt(2 * (q ** 3) / miu_gp)

            for index in range(1, len(t_set)):
                # Calculating the parabolic mean motion for the new time point (B_new)
                B_new = np.sqrt(miu_gp / (2 * q ** 3)) * (t_set[index] - t_p)

                # Calculating the new true anomaly (theta_new) by solving the Barker's equation
                s = (3 / 2) * B_new
                w = (s + np.sqrt(1 + s ** 2)) ** (1 / 3)
                x = w - (1 / w)

                theta_new = 2 * np.arctan(x)

                # Calculating the new relative position vector placement (r_new) in 3D space
                r_mag_new = p / (1 + np.cos(theta_new))  # Instantaneous radius
                x_dash = r_mag_new * np.cos(theta_new)
                y_dash = r_mag_new * np.sin(theta_new)

                # Calculating the new relative velocity vector (v_new) in 3D space
                v_x_dash = -1 * np.sqrt(miu_gp / p) * np.sin(theta_new)
                v_y_dash = np.sqrt(miu_gp / p) * (1 + np.cos(theta_new))

                # Adding the time propagated position and momenta vectors to vars_
                store_pos_and_mom(x_dash, y_dash, v_x_dash, v_y_dash, index)

        return vars_