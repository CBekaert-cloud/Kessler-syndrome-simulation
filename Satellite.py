import numpy as np
from scipy.integrate import ode


Earth_radius = 6371000  # meters
Earth_mass = 5.972e24  # kilograms
drag_coeff = 1.5
mu = Earth_mass * 6.67430e-11


class Satellite:
    def __init__(self, init_position, init_velocity, dt, tspan, cross_sectional_area, mass):
        self.position = np.asarray(init_position, dtype=float)
        self.velocity = np.asarray(init_velocity, dtype=float)
        self.dt = dt
        self.tspan = tspan
        self.cross_sectional_area = cross_sectional_area
        self.mass = mass

    def __repr__(self):
        return f"Satellite(position={self.position}, velocity={self.velocity})"

    def update_position(self, filename):
        self.ys = np.empty((self.tspan, 6), dtype=float)
        self.ts = np.empty(self.tspan, dtype=float)

        self.ys[0] = np.concatenate([self.position, self.velocity])
        self.ts[0] = 0.0
        altitude = (np.linalg.norm(self.position) - Earth_radius) / 1000

        solver = ode(self.two_body_equations).set_integrator("dopri5")
        solver.set_initial_value(self.ys[0], 0)

        lines = [f"T: {self.ts[0] / 3600:.2f}h, A: {self.cross_sectional_area} P: {self.ys[0]}\n"]
        step = 1

        while solver.successful() and step < self.tspan and altitude > 0:
            self.ts[step] = self.ts[step - 1] + self.dt
            solver.integrate(self.ts[step])
            self.ys[step] = solver.y

            self.position = solver.y[:3]
            self.velocity = solver.y[3:]
            altitude = (np.linalg.norm(self.position) - Earth_radius) / 1000

            lines.append(f"T: {self.ts[step] / 3600:.2f}h, P: {solver.y}\n")
            step += 1

        self.ts = self.ts[:step]
        self.ys = self.ys[:step]
        filename.writelines(lines)
        return self.ys

    def atmospheric_drag(self, r=None, v=None):
        r = self.position if r is None else r
        v = self.velocity if v is None else v

        altitude = (np.linalg.norm(r) - Earth_radius) / 1000
        rho = altitude**(-7.2) * 10**7.6

        vmag = np.linalg.norm(v)
        if vmag == 0:
            return np.zeros(3)

        drag_force = 0.5 * rho * vmag**2 * drag_coeff * self.cross_sectional_area
        return -drag_force * v / (vmag * self.mass)

    def two_body_equations(self, t, y):
        del t

        r = y[:3]
        v = y[3:]
        distance = np.linalg.norm(r)

        acceleration = -r * (mu / distance**3)
        acceleration += self.atmospheric_drag(r, v)

        return np.concatenate([v, acceleration])
