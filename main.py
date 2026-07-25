import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import Satellite


NUM_SATELLITES = 1000
INFO_DIR = Path("info_files")
BATCH_DIR = INFO_DIR / "batches"
BATCH_SIZE = 500
ALTITUDE_MIN = 200000.0
ALTITUDE_MAX = 1000000.0
RANDOMIZE_ORBIT_PHASE = True

# Keep these on for the current small/debug workflow. For very large runs, set
# WRITE_TEXT_OUTPUT and WRITE_INDIVIDUAL_CACHE to False and use the batch files.
WRITE_TEXT_OUTPUT = True
WRITE_INDIVIDUAL_CACHE = True
WRITE_BATCH_CACHE = True




class ProgressBar:
    def __init__(self, total, label, width=32, min_interval=0.5):
        self.display_total = int(total)
        self.total = max(self.display_total, 1)
        self.label = label
        self.width = width
        self.min_interval = min_interval
        self.start = time.perf_counter()
        self.last_render = self.start
        self.current = 0

    def update(self, current):
        if self.display_total == 0:
            return
        self.current = min(int(current), self.total)
        now = time.perf_counter()
        if now - self.last_render >= self.min_interval:
            self._render(now)

    def _render(self, now):
        fraction = self.current / self.total
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = now - self.start
        rate = self.current / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - self.current) / rate if rate > 0 else 0.0
        sys.stdout.write(
            f"\r{self.label}: [{bar}] {self.current}/{self.total} "
            f"({fraction:6.2%}) elapsed {format_seconds(elapsed)} "
            f"eta {format_seconds(remaining)}"
        )
        sys.stdout.flush()
        self.last_render = now

    def finish(self):
        if self.display_total == 0:
            sys.stdout.write(f"{self.label}: 0/0 elapsed 0s\n")
            sys.stdout.flush()
            return
        self.current = self.total
        self._render(time.perf_counter())
        sys.stdout.write("\n")
        sys.stdout.flush()


def format_seconds(seconds):
    seconds = int(max(seconds, 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"




def write_iss():
    iss_position = np.array([Satellite.Earth_radius + 422000.0, 0.0, 0.0])
    iss_velocity = np.array([0.0, 7653.0, 0.0])
    iss = Satellite.Satellite(
        init_position=iss_position,
        init_velocity=iss_velocity,
        dt=500,
        tspan=100,
        mass=450000,
        cross_sectional_area=2200,
        sat_id = -1
    )

    with open("ISS_info.txt", "w", encoding="utf-8") as iss_info:
        iss.update_position(iss_info)
    save_trajectory_cache(Path("ISS_info.npz"), iss)


def save_trajectory_cache(path, satellite):
    positions = satellite.ys[:, :3]
    radii = np.linalg.norm(positions, axis=1)
    np.savez_compressed(
        path,
        pos_vel=satellite.ys,
        time_hours=satellite.ts / 3600,
        area=satellite.cross_sectional_area,
        min_radius=np.min(radii),
        max_radius=np.max(radii),
        min_bounds=np.min(positions, axis=0),
        max_bounds=np.max(positions, axis=0),
        id = satellite.sat_id)
    


def save_batch_cache(path, results):
    if not results:
        return

    results = sorted(results, key=lambda item: item["index"])
    lengths = np.array([len(item["pos_vel"]) for item in results], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    trajectories = np.concatenate([item["pos_vel"] for item in results])
    times = np.concatenate([item["time_hours"] for item in results])

    np.savez_compressed(
        path,
        indices=np.array([item["index"] for item in results], dtype=np.int64),
        offsets=offsets,
        lengths=lengths,
        pos_vel=trajectories,
        time_hours=times,
        areas=np.array([item["area"] for item in results], dtype=float),
        min_radius=np.array([item["min_radius"] for item in results], dtype=float),
        max_radius=np.array([item["max_radius"] for item in results], dtype=float),
        min_bounds=np.vstack([item["min_bounds"] for item in results]),
        max_bounds=np.vstack([item["max_bounds"] for item in results]),
    )


def create_random_satellite_params(index):
    altitude = random.uniform(ALTITUDE_MIN, ALTITUDE_MAX)
    orbital_radius = Satellite.Earth_radius + altitude
    velocity = np.sqrt(Satellite.mu / orbital_radius)

    if RANDOMIZE_ORBIT_PHASE:
        phase = random.uniform(0.0, 2.0 * np.pi)
        x = orbital_radius * np.cos(phase)
        z = orbital_radius * np.sin(phase)
    else:
        x = random.uniform(orbital_radius - 5, orbital_radius + 5)
        z = np.sqrt(abs(orbital_radius**2 - x**2))

    return {
        "init_position": [x, 0.0, z],
        "init_velocity": [0.0, velocity, 0.0],
        "dt": 36,
        "tspan": 8760,
        "mass": random.uniform(100, 10000),
        "cross_sectional_area": random.uniform(100, 1000),
        "sat_id": index,
    }


def write_satellite(args):
    index, params = args
    satellite = Satellite.Satellite(**params)
    text_path = INFO_DIR / f"satellite_info_{index}.txt"
    cache_path = INFO_DIR / f"satellite_info_{index}.npz"

    if WRITE_TEXT_OUTPUT:
        with text_path.open("w", encoding="utf-8") as satellite_info:
            satellite.update_position(satellite_info)
    else:
        satellite.update_position(NullWriter())

    if WRITE_INDIVIDUAL_CACHE:
        save_trajectory_cache(cache_path, satellite)

    positions = satellite.ys[:, :3]
    radii = np.linalg.norm(positions, axis=1)
    return {
        "index": index,
        "pos_vel": satellite.ys,
        "time_hours": satellite.ts / 3600,
        "area": satellite.cross_sectional_area,
        "min_radius": float(np.min(radii)),
        "max_radius": float(np.max(radii)),
        "min_bounds": np.min(positions, axis=0),
        "max_bounds": np.max(positions, axis=0),
        "sat_id": satellite.sat_id,
    }


class NullWriter:
    def writelines(self, lines):
        pass


def gen_satellite(num_satellites):
    INFO_DIR.mkdir(exist_ok=True)
    if WRITE_BATCH_CACHE:
        BATCH_DIR.mkdir(exist_ok=True)

    satellites = [(index, create_random_satellite_params(index)) for index in range(num_satellites)]
    with ProcessPoolExecutor() as executor:
        for batch_start in range(0, num_satellites, BATCH_SIZE):
            batch = satellites[batch_start:batch_start + BATCH_SIZE]
            progress = ProgressBar(
                total=len(batch),
                label=f"Generating batch {batch_start // BATCH_SIZE + 1}",
            )
            futures = [executor.submit(write_satellite, item) for item in batch]
            results = []
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                progress.update(completed)
            progress.finish()

            if WRITE_BATCH_CACHE:
                batch_id = batch_start // BATCH_SIZE
                save_batch_cache(BATCH_DIR / f"trajectory_batch_{batch_id:04d}.npz", results)
            print(f"Generated {min(batch_start + BATCH_SIZE, num_satellites)}/{num_satellites} satellites.")

    print(f"Generated {num_satellites} random satellites.")


def simulate():
    index = 0
    if not INFO_DIR.exists():
        print("No satellite info files found. Please generate satellites first.")
        return

    batch_files = sorted(BATCH_DIR.glob("trajectory_batch_*.npz"))
    if not batch_files:
        print("No batch files found. Please generate satellites first.")
        return
    
    satellite_files = sorted(INFO_DIR.glob("satellite_info_*.npz"))
    satellites = np.array(len(satellite_files) * [None])
    for satellite_file in satellite_files:
        with np.load(satellite_file, allow_pickle=True) as satellite_data:
            pos_vel = satellite_data["pos_vel"]
            time_hours = satellite_data["time_hours"]
            area = float(satellite_data["area"])
            min_radius = float(satellite_data["min_radius"])
            max_radius = float(satellite_data["max_radius"])
            min_bounds = satellite_data["min_bounds"]
            max_bounds = satellite_data["max_bounds"]
            sat_id = int(satellite_data["id"])

        satellites[index] = [pos_vel, time_hours, area, min_radius, max_radius, min_bounds, max_bounds, sat_id]
        index += 1

    with ProcessPoolExecutor() as executor:
        for batch_start in range(0, len(satellites), BATCH_SIZE):
            batch = satellites[batch_start:batch_start + BATCH_SIZE]
            progress = ProgressBar(
                    total=len(batch),
                    label=f"Generating batch {batch_start // BATCH_SIZE + 1}",
                )
            futures = [executor.submit(write_satellite, item) for item in batch]
            results = []
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                progress.update(completed)
            progress.finish()

            if WRITE_BATCH_CACHE:
                batch_id = batch_start // BATCH_SIZE
                save_batch_cache(BATCH_DIR / f"trajectory_batch_{batch_id:04d}.npz", results)

    


    



if __name__ == "__main__":
    
    gen_satellite(NUM_SATELLITES)
    print("Satellite generation complete. Starting simulation...")
