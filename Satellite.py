#importing libraries needed
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import ode

#start out by creating an orbital environment with the Earth as the center piece
Earth_radius = 6371000 # in meters
Earth_mass = 5.972 * (10**24) # in kilograms

drag_coeff = 1.5 # Drag coefficient for a typical satellite (dimensionless), this is an average

mu = Earth_mass * 6.67430e-11 # standard gravitational parameter for Earth

class Satellite:
    def __init__(self, init_position, init_velocity, dt, tspan, cross_sectional_area, mass):
        self.position = init_position
        self.velocity = init_velocity
        self.dt = dt
        self.tspan = tspan
        self.cross_sectional_area = cross_sectional_area
        self.mass = mass


    def __repr__(self):
        return f"Satellite(position={self.position}, velocity={self.velocity})"


    def update_position(self, filename):
        self.ys = np.zeros((self.tspan, 6))
        self.ts = np.zeros(self.tspan)

        self.ys[0] = np.concatenate([self.position, self.velocity])  # Initial state vector
        self.altitude = (np.linalg.norm(self.position) - Earth_radius)/1000 # in kilometers 

        self.solver = ode(self.two_body_equations).set_integrator('dopri5')
        self.solver.set_initial_value(self.ys[0], 0)
        self.step = 1

        filename.write(f"T: {self.ts[0]/3600:.2f}h, A: {self.cross_sectional_area} P: {self.ys[0]}\n")

        while self.solver.successful() and self.step < self.tspan and self.altitude > 0:
            self.ts[self.step] = self.ts[self.step-1] + self.dt
            self.solver.integrate(self.ts[self.step])
            self.ys[self.step] = self.solver.y
            self.step += 1
            self.altitude = (np.linalg.norm(self.position) - Earth_radius)/1000 # in kilometers

        
            filename.write(f"T: {self.ts[self.step-1]/3600:.2f}h, P: {self.solver.y}\n")

        return self.ys

    def atmospheric_drag(self):
        self.altitude = (np.linalg.norm(self.position) - Earth_radius)/1000 # in kilometers 

        # Simplified atmospheric density model (valid for low Earth orbit)
        self.rho = self.altitude**(-7.2) * 10**7.6  # in kg/m^3, this is a rough approximation

        self.vmag = np.linalg.norm(self.velocity)
        self.drag_force = 0.5 * self.rho * self.vmag**2 * drag_coeff * self.cross_sectional_area  # in Newtons

        self.drag_acceleration_vector = -self.drag_force * self.velocity / (self.vmag * self.mass)  # in m/s^2
        
        return self.drag_acceleration_vector


    def two_body_equations(self, t, y):
        self.r = y[:3]  # position vector
        self.v = y[3:]  # velocity vector

        self.t = t

        distance = np.linalg.norm(self.r)
        self.a = -self.r * (mu / (distance ** 3))  # two body acceleration

        #now take into accoutn atmospheric drag
        drag_acceleration = self.atmospheric_drag()

        #print(f"Time: {self.t/3600:.2f} hours, Altitude: {(distance - Earth_radius)/1000:.2f} km, Drag Acceleration: {np.linalg.norm(drag_acceleration):.6e} m/s^2")

        self.a += drag_acceleration  # add drag acceleration to the two-body acceleration

        return np.concatenate([self.v, self.a])  # return velocity and acceleration