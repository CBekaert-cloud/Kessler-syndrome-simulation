import Satellite
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

plt.style.use("dark_background")


def plot(trajs):
    if isinstance(trajs, np.ndarray):
        trajs = [trajs]

    trajs = [np.asarray(rs, dtype=float) for rs in trajs]
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    colors = ["w", "c", "m", "y"]
    for i, rs in enumerate(trajs):
        color = colors[i % len(colors)]
        ax.plot(rs[:, 0], rs[:, 1], rs[:, 2], color=color, linewidth=1.2, label=f"Trajectory {i + 1}")
        ax.scatter([rs[0, 0]], [rs[0, 1]], [rs[0, 2]], color=color, s=40, marker="o")

    # plot Earth
    _u, _v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
    _x = Satellite.Earth_radius * np.cos(_u) * np.sin(_v)
    _y = Satellite.Earth_radius * np.sin(_u) * np.sin(_v)
    _z = Satellite.Earth_radius * np.cos(_v)

    ax.plot_surface(_x, _y, _z, color="b", alpha=0.5)

    # plot the x, y, z vectors
    l = Satellite.Earth_radius * 1.5
    ax.quiver(0, 0, 0, l, 0, 0, color="r", label="X-axis")

    max_val = max(np.max(np.abs(rs)) for rs in trajs)
    max_val = max(max_val, Satellite.Earth_radius * 1.5)
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    ax.set_zlim(-max_val, max_val)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_title("Satellite Trajectories around Earth")
    ax.legend()


with np.load("info_files/satellite_info_84.npz") as data:
    traj_a = data["pos_vel"][:, :3]

with np.load("info_files/satellite_info_276.npz") as data:
    traj_b = data["pos_vel"][:, :3]

plot([traj_a, traj_b])
plt.show()