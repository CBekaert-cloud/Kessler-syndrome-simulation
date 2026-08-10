import datetime

import numpy as np
from scipy.integrate import ode
import random
from pathlib import Path

"""Satellite orbital dynamics and debris collision modeling.

This module simulates the motion of satellites using a two-body integrator
with drag, tracks a simple altitude-binned debris population, and detects
collisions between large satellites and small debris or large object events.
"""

# Satellite and debris simulation configuration constants.
CHECK_NEW_FILES = False

Earth_radius = 6371000  # meters
Earth_mass = 5.972e24  # kilograms
drag_coeff = 1.5
mu = Earth_mass * 6.67430e-11

# Volume bins used for atmospheric debris object categories.
vol = np.array([(10**11)*1.435,(10**11)*1.544,(10**11)*1.656,(10**11)*1.772,(10**11)*1.892,(10**11)*2.017,(10**11)*2.145])


# Atmospheric objects values
try:
    obj_N = np.load("small_objects.npz")["num_objs"]

except FileNotFoundError:
    obj_N = np.array([1951,22880,36159,16547,7365,10623,6680])
    dens = obj_N/vol
    np.savez("small_objects.npz", num_objs=obj_N, dens=dens)


collisions = 0


COLLISION_LOG_FILE = Path(__file__).with_name("collision_log.txt")



class small_obj:
    """Simple debris population model for small objects in altitude bins."""

    def __init__(self, num_objs, dt):
        self.dt = dt

        self.num_objs = np.array(num_objs)
        self.vol = np.array([(10**11)*1.435,(10**11)*1.544,(10**11)*1.656,(10**11)*1.772,(10**11)*1.892,(10**11)*2.017,(10**11)*2.145])
        
        self.dens = self.num_objs/self.vol
        self.coll_rate = 0.5*7*(9*(10**(-8))**2)*np.pi*self.dens**2
        self.P = 1-np.exp(self.coll_rate*self.dt)





    def update_vals(self, altitude, large_obj):
        # Update the stored debris count after a collision event.
        # This helps model debris growth in the altitude band where the collision occurs.
        dens, count = Satellite.get_dens(altitude)

        if large_obj == False:
            self.num_objs[count] += 50
        else:
            self.num_objs[count] += 1000

        self.dens[count] = self.num_objs[count]/self.vol[count]

        self.coll_rate[count] = 0.5*7*(9*(10**(-8))**2)*np.pi*self.dens[count]**2
        self.P[count] = 1-np.exp(self.coll_rate[count]*self.dt)

        # Persist updated debris counts for later runs or analysis.
        np.savez("small_objects.npz", num_objs=self.num_objs, dens=self.dens)
        

        
    def check_collide(self):
        # Check whether a pairwise small-object collision occurs in any altitude bin.
        # Returns True for the first detected collision and otherwise False.
        count = -1

        for Prob in self.P:
            count += 1
            if random.random() <Prob:
                collisions += 1
                print(f"SL Collision detected with small object at altitude {count*250000 + 250000}m")
                self.update_vals(count, large_obj = False)
                return True
            else:
                return False


Small_objs = small_obj(obj_N,36)



class Satellite:
    """Satellite dynamics class used for orbital integration and collision checking."""

    def __init__(self, init_position, init_velocity, dt, tspan, cross_sectional_area, mass, sat_id):
        self.position = np.asarray(init_position, dtype=float)
        self.velocity = np.asarray(init_velocity, dtype=float)
        self.dt = dt
        self.tspan = tspan
        self.cross_sectional_area = cross_sectional_area
        self.mass = mass
        self.sat_id = sat_id

        

    def __repr__(self):
        return f"Satellite(position={self.position}, velocity={self.velocity})"

    def update_position(self, filename):
        """Integrate satellite trajectory in time and check for collisions.

        The method writes each time step to the provided file handle and stops
        if a collision is detected, or when the requested time span is complete.
        """
        collide = False

        self.ys = np.empty((self.tspan, 6), dtype=float)
        self.ts = np.empty(self.tspan, dtype=float)

        self.ys[0] = np.concatenate([self.position, self.velocity])
        self.ts[0] = 0.0
        self.altitude = (np.linalg.norm(self.position) - Earth_radius) / 1000

        solver = ode(self.two_body_equations).set_integrator("vode", method = 'adams')
        solver.set_initial_value(self.ys[0], 0)

        lines = [f"T: {self.ts[0] / 3600:.2f}h, A: {self.cross_sectional_area} P: {self.ys[0]}\n"]
        step = 1

        if self.altitude > 200:
            while solver.successful() and step < self.tspan:
                # Check for collisions with small debris and large objects before
                # advancing the trajectory for this time step.
                collide = Small_objs.check_collide()
                sl_collide = self.small_large_coll()

                if sl_collide == True:
                    lines.append(f"Collision detected at T: {self.ts[step - 1] / 3600:.2f}h, A: {self.cross_sectional_area} P: {self.ys[step - 1]}\n")
                    break

                self.ts[step] = self.ts[step - 1] + self.dt
                solver.integrate(self.ts[step])
                self.ys[step] = solver.y

                self.position = solver.y[:3]
                self.velocity = solver.y[3:]
                self.altitude = (np.linalg.norm(self.position) - Earth_radius) / 1000

                lines.append(f"T: {self.ts[step] / 3600:.2f}h, P: {solver.y}\n")
                step += 1

        else:
            print(f"Satellite {self.sat_id} is below 200 km altitude. Skipping simulation.")
            lines.append(f"Satellite {self.sat_id} is below 200 km altitude. Skipping simulation.\n")
            step = 1

        self.ts = self.ts[:step]
        self.ys = self.ys[:step]
        filename.writelines(lines)
        return self.ys

    def atmospheric_drag(self, r=None, v=None):
        """Compute a simplified atmospheric drag acceleration for the satellite."""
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
        """Right-hand side for the orbital ODE solver."""
        del t

        r = y[:3]
        v = y[3:]
        distance = np.linalg.norm(r)

        acceleration = -r * (mu / distance**3)
        acceleration += self.atmospheric_drag(r, v)

        return np.concatenate([v, acceleration])
        

    def get_dens(self,altitude):
        """Return debris density and band index for a given altitude."""
        altitude = altitude * 1000
        if altitude < 500000:
            return Small_objs.dens[0], 0

        elif altitude < 750000:
            return Small_objs.dens[1], 1

        elif altitude < 1000000:
            return Small_objs.dens[2], 2

        elif altitude < 1250000:
            return Small_objs.dens[3], 3
        
        elif altitude < 1500000:
            return Small_objs.dens[4], 4

        elif altitude < 1750000:
            return Small_objs.dens[5], 5

        else:
            return Small_objs.dens[6], 6


    def small_large_coll(self):
        """Estimate a large-object collision probability using a Poisson model."""
        altitude = self.altitude
        dens, count = self.get_dens(float(altitude))

        I = dens*(self.cross_sectional_area/(10**6))*7 #in km, velocity assumed to be 7km/s

        # now using Poisson process formula, get a collision probability
        P = (I*self.dt*np.exp(-I*self.dt))
        
        if random.random() < P:
            print(f"SL Collision detected with large object at altitude {count*250000 + 250000}m")

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            message = (
            f"[{timestamp}] Collision detected with large object  {self.sat_id}"
            )
            with COLLISION_LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")

            Small_objs.update_vals(self.altitude, large_obj = True)

            collisions += 1
            print(f"Collision detected with large object at altitude {count*250000 + 250000}m")
            return True




            
            





