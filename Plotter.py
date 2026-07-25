import Satellite
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
plt.style.use('dark_background')

def plot(rs):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(rs[:,0], rs[:,1], rs[:,2]   , color='w', label='Satellite Trajectory')
    ax.plot([rs[0,0]], [rs[0,1]], [rs[0,2]], 'wo', label='Initial Position')  # Initial position marker

    #plot Earth
    _u, _v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    _x = Satellite.Earth_radius * np.cos(_u) * np.sin(_v)
    _y = Satellite.Earth_radius * np.sin(_u) * np.sin(_v)
    _z = Satellite.Earth_radius * np.cos(_v)

    ax.plot_surface(_x, _y, _z, color='b', alpha=0.5)

    #plot the x,y,z vectors
    l = Satellite.Earth_radius * 1.5
    ax.quiver(0, 0, 0, l, 0, 0, color='r', label='X-axis')

    max_val = np.max(np.abs(rs))
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    ax.set_zlim(-max_val, max_val)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')  

    ax.set_title('Satellite Trajectory around Earth')
    plt.legend()


with np.load("info_files/satellite_info_2.npz") as data:
    pos_vel = data['pos_vel']
    plot(pos_vel[:, :3])
    plt.show()