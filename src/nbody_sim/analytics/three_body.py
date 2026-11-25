import numpy as np
import scipy.optimize as opt

class EulerCollinearSolution:
    """
    Generates the analytical solution for the Euler Collinear Three-Body Problem.
    """
    def solve_euler_quintic(self, m):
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

        # Calculate positions relative to Center of Mass
        x_1 = -(m[1] + m[2] * (1 + chi)) / np.sum(m) * R
        x_2 = x_1 + R
        x_3 = x_2 + chi * R
        
        initial_radii = np.array([x_1, x_2, x_3])
        
        # Calculate Angular Velocity
        omega = np.sqrt((G / np.abs(x_3)) * ((m[0]/(x_3 - x_1)**2) + (m[1]/(x_3 - x_2)**2)))
        
        if print_info:
            print(f"Euler Solution | Chi: {chi:.4f} | Omega: {omega:.4f}")

        n_vars = np.zeros((3, 2, 3, time_steps))
        t_array = np.linspace(0, dt * time_steps, time_steps)
        
        for i, t in enumerate(t_array):
            theta = omega * t
            
            for b_idx in range(3):
                r = initial_radii[b_idx]
                
                # Position Rotation
                pos_x = r * np.cos(theta)
                pos_y = r * np.sin(theta)
                pos_z = 0.0
                
                # Velocity/Momentum Rotation
                vel_x = -omega * pos_y
                vel_y = omega * pos_x
                vel_z = 0.0
                
                n_vars[b_idx, 0, :, i] = [pos_x, pos_y, pos_z]
                n_vars[b_idx, 1, :, i] = m[b_idx] * np.array([vel_x, vel_y, vel_z])
                
        return n_vars


class EquilaterTriangleSolution:
    """
    Generates the analytical solution for the Lagrange Equilateral Triangle.
    """
    def generate_analytical_trajectory(self, m, d, G, time_steps, dt, print_info=False):
        M_tot = np.sum(m)
        omega = np.sqrt((G * M_tot) / (d**3))

        # Initial Triangle Setup
        pos_raw = np.array([
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [d/2, d * np.sqrt(3)/2, 0.0]
        ])

        # Shift to Center of Mass
        center_of_mass = np.sum(m[:, np.newaxis] * pos_raw, axis=0) / M_tot
        initial_positions = pos_raw - center_of_mass

        if print_info:
            print(f"Lagrange Solution | Omega: {omega:.4f}")

        n_vars = np.zeros((3, 2, 3, time_steps))
        t_array = np.linspace(0, dt * time_steps, time_steps)
        
        for i, t in enumerate(t_array):
            theta = omega * t
            
            for b_idx in range(3):
                x0, y0 = initial_positions[b_idx, 0], initial_positions[b_idx, 1]

                # Rotate position                
                pos_x = x0 * np.cos(theta) - y0 * np.sin(theta)
                pos_y = x0 * np.sin(theta) + y0 * np.cos(theta)
                
                n_vars[b_idx, 0, :, i] = [pos_x, pos_y, 0.0]
                
                # Momentum is perpendicular to radius for circular orbits
                n_vars[b_idx, 1, :, i] = m[b_idx] * np.array([-omega * pos_y, omega * pos_x, 0.0])
                
        return n_vars


class TwoFixedCentersSolution:
    """
    Helper for the Two Fixed Centers problem (Euler Integral check).
    """
    def setup_fixed_centers(self, m, c, initial_pos_m3, initial_vel_m3, time_steps, print_info=False):
        n_vars = np.zeros((3, 2, 3, time_steps))
        
        pos_m1 = np.array([-c, 0.0, 0.0])
        pos_m2 = np.array([c, 0.0, 0.0])
        
        for t in range(time_steps):
            n_vars[0, 0, :, t] = pos_m1
            n_vars[1, 0, :, t] = pos_m2
            n_vars[0, 1, :, t] = 0.0
            n_vars[1, 1, :, t] = 0.0

        # Set initial state for m3
        n_vars[2, 0, :, 0] = initial_pos_m3
        n_vars[2, 1, :, 0] = initial_vel_m3 * m[2]

        if print_info:
            print("Two Fixed Centers Setup Complete")

        return n_vars

    def calculate_euler_integral(self, n_vars, m, c, G, step):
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