import numpy as np
import scipy.optimize as opt


class EulerCollinearSolution:
    """
    Euler's collinear solution: the three bodies stay on a rotating line and turn rigidly with angular
    velocity omega. Body 1 is at distance R from body 0 and body 2 at chi R beyond body 1.
    """

    def solve_euler_quintic(self, m):
        """Ratio chi of the two distances, the positive root of Euler's quintic equation."""
        def quintic_equation(x, m):
            A = m[0] + m[1]
            B = 3 * m[0] + 2 * m[1]
            C = 3 * m[0] + m[1]
            D = -(m[1] + 3 * m[2])
            E = -(2 * m[1] + 3 * m[2])
            F = -(m[1] + m[2])
            return A*x**5 + B*x**4 + C*x**3 + D*x**2 + E*x + F

        chi = opt.brentq(lambda x: quintic_equation(x, m), 1e-5, 100.0)
        return chi

    def generate_analytical_trajectory(self, m, R, G, time_steps, dt, print_info=False):
        chi = self.solve_euler_quintic(m)

        # positions in the centre-of-mass frame
        x_1 = -(m[1] + m[2] * (1 + chi)) / np.sum(m) * R
        x_2 = x_1 + R
        x_3 = x_2 + chi * R

        initial_radii = np.array([x_1, x_2, x_3])

        # from the force balance on body 2
        omega = np.sqrt((G / np.abs(x_3)) * ((m[0]/(x_3 - x_1)**2) + (m[1]/(x_3 - x_2)**2)))

        if print_info:
            print(f"Euler Solution | Chi: {chi:.4f} | Omega: {omega:.4f}")

        n_vars = np.zeros((3, 2, 3, time_steps))
        t_array = np.arange(time_steps) * dt

        for i, t in enumerate(t_array):
            theta = omega * t

            for b_idx in range(3):
                r = initial_radii[b_idx]

                pos_x = r * np.cos(theta)
                pos_y = r * np.sin(theta)
                pos_z = 0.0

                vel_x = -omega * pos_y
                vel_y = omega * pos_x
                vel_z = 0.0

                n_vars[b_idx, 0, :, i] = [pos_x, pos_y, pos_z]
                n_vars[b_idx, 1, :, i] = m[b_idx] * np.array([vel_x, vel_y, vel_z])

        return n_vars


class EquilateralTriangleSolution:
    """
    Lagrange's solution: the bodies sit on an equilateral triangle of side d that rotates rigidly about the
    centre of mass with omega^2 = G M / d^3.
    """

    def generate_analytical_trajectory(self, m, d, G, time_steps, dt, print_info=False):
        M_tot = np.sum(m)
        omega = np.sqrt((G * M_tot) / (d**3))

        pos_raw = np.array([
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [d/2, d * np.sqrt(3)/2, 0.0]
        ])

        center_of_mass = np.sum(m[:, np.newaxis] * pos_raw, axis=0) / M_tot
        initial_positions = pos_raw - center_of_mass

        if print_info:
            print(f"Lagrange Solution | Omega: {omega:.4f}")

        n_vars = np.zeros((3, 2, 3, time_steps))
        t_array = np.arange(time_steps) * dt

        for i, t in enumerate(t_array):
            theta = omega * t

            for b_idx in range(3):
                x0, y0 = initial_positions[b_idx, 0], initial_positions[b_idx, 1]

                pos_x = x0 * np.cos(theta) - y0 * np.sin(theta)
                pos_y = x0 * np.sin(theta) + y0 * np.cos(theta)

                n_vars[b_idx, 0, :, i] = [pos_x, pos_y, 0.0]

                # circular motion: velocity omega x r
                n_vars[b_idx, 1, :, i] = m[b_idx] * np.array([-omega * pos_y, omega * pos_x, 0.0])

        return n_vars


class TwoFixedCentersSolution:
    def calculate_euler_integral(self, n_vars, m, c, G, step):
        """
        Euler's integral of the problem of two fixed centres at (-c, 0, 0) and (c, 0, 0) for body 2,
        L1 . L2 + 2 c G (m0 (x + c) / r1 - m1 (x - c) / r2) with L_k the angular momentum about centre k
        (per unit mass). Conserved besides the energy, so the motion is integrable.
        """
        pos = n_vars[2, 0, :, step]
        vel = n_vars[2, 1, :, step] / m[2]

        c1 = np.array([-c, 0, 0])
        c2 = np.array([c, 0, 0])

        r1_vec = pos - c1
        r2_vec = pos - c2
        r1 = np.linalg.norm(r1_vec)
        r2 = np.linalg.norm(r2_vec)

        L1 = np.cross(r1_vec, vel)
        L2 = np.cross(r2_vec, vel)

        return np.dot(L1, L2) + 2 * c * G * ( (m[0] * (pos[0] + c) / r1) - (m[1] * (pos[0] - c) / r2) )


EquilaterTriangleSolution = EquilateralTriangleSolution  # earlier misspelled name
