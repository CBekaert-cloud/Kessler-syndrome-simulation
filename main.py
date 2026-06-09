import Satellite
import Plotter
import numpy as np
import matplotlib.pyplot as plt
import random



# ISS parmeters
ISS_pos0 = np.array([Satellite.Earth_radius + 422000.0, 0.0, 0.0])  # Initial position (1,000 km above Earth's surface)
ISS_vel0 = np.array([0.0, 7653.0, 0.0])  # Initial velocity (7.653 km/s tangential to Earth)

ISS = Satellite.Satellite(init_position=ISS_pos0, init_velocity=ISS_vel0, dt=500, tspan=100, mass = 450000, cross_sectional_area = 2200)  # Time step of 60 seconds for 52560 steps (1 year)


ISS_info = open("ISS_info.txt", 'w')

ys_1 = ISS.update_position(ISS_info)  # Update position with a time step of 10 seconds for 5000 steps
rs_1 = ys_1[:, :3]  # Extract positions for plotting

print("finished calculating positions")




def gen_satellite(num_satellites):
    objects = np.array([ISS])  # Initialize the list of objects with ISS and Hubble
    
 
    for i in range(1,num_satellites):
        satellite_info = open(f"info_files\satellite_info_{i}.txt", "w")  # Open a text file to write satellite information
        # Generate random initial position and velocity for the new satellite
        altitude = random.uniform(200000, 2000000)  # Random altitude between 200 km and 2000 km
        velocity = np.sqrt(Satellite.mu/(Satellite.Earth_radius + altitude))  # Calculate velocity for a circular orbit at the given altitude
        
        x = random.uniform(Satellite.Earth_radius + altitude - 100000, Satellite.Earth_radius + altitude + 100000)  # Random x position offset

        if random.uniform(0, 1) < 0.5:
            z = np.sqrt(abs((Satellite.Earth_radius + altitude)**2 - x**2))

        else:
            z = -np.sqrt(abs((Satellite.Earth_radius + altitude)**2 - x**2))


        pos0 = np.array([x, 0.0, z])  # Initial position
        vel0 = np.array([0.0, velocity, 0.0])  # Initial velocity for a circular orbit

        new_satellite = Satellite.Satellite(init_position=pos0, init_velocity=vel0, dt=360, tspan=87600, mass = random.uniform(100, 10000), cross_sectional_area = random.uniform(1, 100))  # Create a new satellite with random parameters
        objects = np.append(objects, new_satellite)  # Add the new satellite to the list of objects

        ys_1 = new_satellite.update_position(satellite_info)  # Update position for the new satellite

            
        Plotter.plot(ys_1)

    print(f"Generated {num_satellites} random satellites.")

    





# Create a loop making many satellites which will be randomly generated with different initial positions and velocities, and check if they collide with the ISS or Hubble
num_satellites = 2

objects = np.array([ISS])  # Initialize the list of objects with ISS and Hubble


gen_satellite(num_satellites)



print(f"Generated {num_satellites} random satellites.")

