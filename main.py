import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import ceil
from pathlib import Path

import numpy as np
import Satellite


NUM_SATELLITES = 10
N_DAYS = 7
EXTEND_DAYS = 10
DT_SECONDS = 36
DEFAULT_EXTENSION_MASS = 1000.0
RUN_MODE = "extend"  # "generate", "extend", or "rebuild_batches"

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

SATELLITE_FILE_PATTERN = re.compile(r"satellite_info_(\d+)\.(?:txt|npz)$")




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


def days_to_steps(days, dt_seconds=DT_SECONDS):
    if days <= 0:
        return 1
    return int(ceil(days * 24 * 60 * 60 / dt_seconds)) + 1


def build_trajectory_result(index, pos_vel, time_hours, area, mass, sat_id=None):
    pos_vel = np.asarray(pos_vel, dtype=float)
    time_hours = np.asarray(time_hours, dtype=float)
    if len(pos_vel) == 0:
        empty_bounds = np.full(3, np.inf)
        return {
            "index": int(index),
            "pos_vel": pos_vel,
            "time_hours": time_hours,
            "area": float(area),
            "mass": float(mass),
            "min_radius": np.inf,
            "max_radius": -np.inf,
            "min_bounds": empty_bounds,
            "max_bounds": -empty_bounds,
            "sat_id": int(index if sat_id is None else sat_id),
        }

    positions = pos_vel[:, :3]
    radii = np.linalg.norm(positions, axis=1)

    return {
        "index": int(index),
        "pos_vel": pos_vel,
        "time_hours": time_hours,
        "area": float(area),
        "mass": float(mass),
        "min_radius": float(np.min(radii)),
        "max_radius": float(np.max(radii)),
        "min_bounds": np.min(positions, axis=0),
        "max_bounds": np.max(positions, axis=0),
        "sat_id": int(index if sat_id is None else sat_id),
    }


def build_result_from_satellite(index, satellite):
    return build_trajectory_result(
        index=index,
        pos_vel=satellite.ys,
        time_hours=satellite.ts / 3600,
        area=satellite.cross_sectional_area,
        mass=satellite.mass,
        sat_id=satellite.sat_id,
    )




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


def save_result_cache(path, result):
    np.savez_compressed(
        path,
        pos_vel=result["pos_vel"],
        time_hours=result["time_hours"],
        area=result["area"],
        mass=result["mass"],
        min_radius=result["min_radius"],
        max_radius=result["max_radius"],
        min_bounds=result["min_bounds"],
        max_bounds=result["max_bounds"],
        id=result["sat_id"],
    )


def save_trajectory_cache(path, satellite):
    save_result_cache(path, build_result_from_satellite(satellite.sat_id, satellite))
    

def load_batch_cache(path):
    results = []
    if not path.exists():
        return results

    with np.load(path) as data:
        indices = data["indices"]
        offsets = data["offsets"]
        lengths = data["lengths"]
        pos_vel = data["pos_vel"]
        time_hours = data["time_hours"]
        masses = data["masses"] if "masses" in data.files else None

        for row, index in enumerate(indices):
            start = int(offsets[row])
            stop = start + int(lengths[row])
            mass = float(masses[row]) if masses is not None else DEFAULT_EXTENSION_MASS
            results.append(
                build_trajectory_result(
                    index=int(index),
                    pos_vel=pos_vel[start:stop],
                    time_hours=time_hours[start:stop],
                    area=float(data["areas"][row]),
                    mass=mass,
                    sat_id=int(index),
                )
            )

    return results


def load_satellite_cache(path):
    with np.load(path, allow_pickle=True) as satellite_data:
        mass = (
            float(satellite_data["mass"])
            if "mass" in satellite_data.files
            else DEFAULT_EXTENSION_MASS
        )
        sat_id = int(satellite_data["id"])
        return build_trajectory_result(
            index=sat_id,
            pos_vel=satellite_data["pos_vel"],
            time_hours=satellite_data["time_hours"],
            area=float(satellite_data["area"]),
            mass=mass,
            sat_id=sat_id,
        )


def existing_satellite_indices():
    indices = set()

    if INFO_DIR.exists():
        for path in INFO_DIR.glob("satellite_info_*.*"):
            match = SATELLITE_FILE_PATTERN.fullmatch(path.name)
            if match:
                indices.add(int(match.group(1)))

    if BATCH_DIR.exists():
        for path in BATCH_DIR.glob("trajectory_batch_*.npz"):
            with np.load(path) as data:
                indices.update(int(index) for index in data["indices"])

    return indices


def next_satellite_index():
    indices = existing_satellite_indices()
    if not indices:
        return 0
    return max(indices) + 1


def save_batch_cache(path, results, append_existing=False):
    if not results:
        return

    if append_existing:
        merged = {item["index"]: item for item in load_batch_cache(path)}
        merged.update({item["index"]: item for item in results})
        results = list(merged.values())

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
        masses=np.array([item.get("mass", DEFAULT_EXTENSION_MASS) for item in results], dtype=float),
        min_radius=np.array([item["min_radius"] for item in results], dtype=float),
        max_radius=np.array([item["max_radius"] for item in results], dtype=float),
        min_bounds=np.vstack([item["min_bounds"] for item in results]),
        max_bounds=np.vstack([item["max_bounds"] for item in results]),
    )


def create_random_satellite_params(index, days=N_DAYS):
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
        "dt": DT_SECONDS,
        "tspan": days_to_steps(days),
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

    return build_result_from_satellite(index, satellite)


class NullWriter:
    def writelines(self, lines):
        pass


def infer_dt_seconds(time_hours):
    if len(time_hours) < 2:
        return DT_SECONDS

    deltas = np.diff(time_hours) * 3600
    positive_deltas = deltas[deltas > 0]
    if len(positive_deltas) == 0:
        return DT_SECONDS
    return float(np.median(positive_deltas))


def write_text_records(path, result, start_index=0, append=False):
    if start_index >= len(result["pos_vel"]):
        return

    mode = "a" if append and path.exists() else "w"
    first_row = start_index if mode == "a" else 0
    lines = []
    for row in range(first_row, len(result["pos_vel"])):
        time_hours = result["time_hours"][row]
        state = result["pos_vel"][row]
        if row == 0:
            lines.append(f"T: {time_hours:.2f}h, A: {result['area']} P: {state}\n")
        else:
            lines.append(f"T: {time_hours:.2f}h, P: {state}\n")

    with path.open(mode, encoding="utf-8") as satellite_info:
        satellite_info.writelines(lines)


def extend_satellite(args):
    path, days = args
    existing = load_satellite_cache(path)
    old_length = len(existing["pos_vel"])
    if old_length == 0:
        return existing

    dt_seconds = infer_dt_seconds(existing["time_hours"])
    last_state = existing["pos_vel"][-1]
    satellite = Satellite.Satellite(
        init_position=last_state[:3],
        init_velocity=last_state[3:],
        dt=dt_seconds,
        tspan=days_to_steps(days, dt_seconds),
        mass=existing["mass"],
        cross_sectional_area=existing["area"],
        sat_id=existing["sat_id"],
    )
    satellite.update_position(NullWriter())

    if len(satellite.ys) > 1:
        extension_time_hours = existing["time_hours"][-1] + satellite.ts[1:] / 3600
        pos_vel = np.vstack([existing["pos_vel"], satellite.ys[1:]])
        time_hours = np.concatenate([existing["time_hours"], extension_time_hours])
    else:
        pos_vel = existing["pos_vel"]
        time_hours = existing["time_hours"]

    result = build_trajectory_result(
        index=existing["index"],
        pos_vel=pos_vel,
        time_hours=time_hours,
        area=existing["area"],
        mass=existing["mass"],
        sat_id=existing["sat_id"],
    )
    save_result_cache(path, result)

    if WRITE_TEXT_OUTPUT:
        text_path = path.with_suffix(".txt")
        write_text_records(
            text_path,
            result,
            start_index=old_length,
            append=text_path.exists(),
        )

    return result


def gen_satellite(num_satellites=NUM_SATELLITES, days=N_DAYS):
    INFO_DIR.mkdir(exist_ok=True)
    if WRITE_BATCH_CACHE:
        BATCH_DIR.mkdir(exist_ok=True)

    start_index = next_satellite_index()
    stop_index = start_index + num_satellites
    satellites = [
        (index, create_random_satellite_params(index, days=days))
        for index in range(start_index, stop_index)
    ]
    with ProcessPoolExecutor() as executor:
        for batch_start in range(0, num_satellites, BATCH_SIZE):
            batch = satellites[batch_start:batch_start + BATCH_SIZE]
            progress = ProgressBar(
                total=len(batch),
                label=f"Generating satellites {batch[0][0]}-{batch[-1][0]}",
            )
            futures = [executor.submit(write_satellite, item) for item in batch]
            results = []
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                progress.update(completed)
            progress.finish()

            if WRITE_BATCH_CACHE:
                results_by_batch = {}
                for result in results:
                    batch_id = result["index"] // BATCH_SIZE
                    results_by_batch.setdefault(batch_id, []).append(result)

                for batch_id, batch_results in sorted(results_by_batch.items()):
                    save_batch_cache(
                        BATCH_DIR / f"trajectory_batch_{batch_id:04d}.npz",
                        batch_results,
                        append_existing=True,
                    )
            print(f"Generated {min(batch_start + BATCH_SIZE, num_satellites)}/{num_satellites} new satellites.")

    print(f"Generated {num_satellites} random satellites with IDs {start_index}-{stop_index - 1} for {days} days.")


def save_results_to_batches(results):
    if not WRITE_BATCH_CACHE:
        return

    BATCH_DIR.mkdir(exist_ok=True)
    results_by_batch = {}
    for result in results:
        batch_id = result["index"] // BATCH_SIZE
        results_by_batch.setdefault(batch_id, []).append(result)

    for batch_id, batch_results in sorted(results_by_batch.items()):
        save_batch_cache(
            BATCH_DIR / f"trajectory_batch_{batch_id:04d}.npz",
            batch_results,
            append_existing=True,
        )


def extend_satellite_trajectories(days=EXTEND_DAYS):
    if not INFO_DIR.exists():
        print("No satellite info files found. Please generate satellites first.")
        return

    satellite_files = sorted(INFO_DIR.glob("satellite_info_*.npz"))
    if not satellite_files:
        print("No satellite cache files found. Please generate satellites first.")
        return

    results = []
    with ProcessPoolExecutor() as executor:
        for batch_start in range(0, len(satellite_files), BATCH_SIZE):
            batch = satellite_files[batch_start:batch_start + BATCH_SIZE]
            progress = ProgressBar(
                total=len(batch),
                label=f"Extending satellites batch {batch_start // BATCH_SIZE + 1}",
            )
            futures = [executor.submit(extend_satellite, (satellite_file, days)) for satellite_file in batch]
            batch_results = []
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results.append(result)
                batch_results.append(result)
                progress.update(completed)
            progress.finish()

            save_results_to_batches(batch_results)
            print(f"Extended {min(batch_start + BATCH_SIZE, len(satellite_files))}/{len(satellite_files)} existing satellites.")

    print(f"Extended {len(results)} existing satellite trajectories by {days} days.")


def rebuild_batch_cache():
    if not INFO_DIR.exists():
        print("No satellite info files found. Please generate satellites first.")
        return

    satellite_files = sorted(INFO_DIR.glob("satellite_info_*.npz"))
    if not satellite_files:
        print("No satellite cache files found. Please generate satellites first.")
        return

    satellites = []
    for satellite_file in satellite_files:
        satellites.append(load_satellite_cache(satellite_file))

    save_results_to_batches(satellites)
    print(f"Updated batch caches with {len(satellites)} loaded satellites.")


def simulate():
    rebuild_batch_cache()

    






if __name__ == "__main__":
    if RUN_MODE == "generate":
        gen_satellite(NUM_SATELLITES, N_DAYS)
    elif RUN_MODE == "extend":
        extend_satellite_trajectories(EXTEND_DAYS)
    elif RUN_MODE == "rebuild_batches":
        rebuild_batch_cache()
    else:
        raise ValueError(f"Unknown RUN_MODE: {RUN_MODE}")
