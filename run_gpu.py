import argparse
import re
import sys
import time
from math import ceil
from pathlib import Path

import numpy as np

"""GPU-based satellite trajectory generator and cache manager.

This module creates and extends satellite orbital trajectories using CuPy on a
CUDA-capable GPU. It writes results to both individual satellite cache files
and batch caches compatible with the collision detection tool.
"""

NUM_SATELLITES = 1000
N_DAYS = 7
DT_SECONDS = 36.0
GPU_BATCH_SIZE = 1000
BATCH_SIZE = 500

INFO_DIR = Path("info_files")
BATCH_DIR_NAME = "batches"

ALTITUDE_MIN = 210000.0
ALTITUDE_MAX = 210050.0
RANDOMIZE_ORBIT_PHASE = True
WRITE_TEXT_OUTPUT = False
WRITE_INDIVIDUAL_CACHE = True
WRITE_BATCH_CACHE = True
APPEND_EXISTING = True

EARTH_RADIUS = 6371000.0
EARTH_MASS = 5.972e24
GRAVITATIONAL_CONSTANT = 6.67430e-11
MU = EARTH_MASS * GRAVITATIONAL_CONSTANT
DRAG_COEFF = 1.5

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
    dt_seconds = float(DT_SECONDS)
    if days <= 0:
        return 1
    return int(ceil(days * 24 * 60 * 60 / dt_seconds)) + 1


def infer_dt_seconds(time_hours):
    if len(time_hours) < 2:
        return DT_SECONDS

    deltas = np.diff(time_hours) * 3600.0
    positive_deltas = deltas[deltas > 0]
    return float(np.median(positive_deltas)) if len(positive_deltas) > 0 else DT_SECONDS


def require_cupy():
    """Import CuPy and validate that a CUDA GPU is available."""
    try:
        import cupy as cp
    except ImportError as exc:
        raise SystemExit(
            "CuPy is not installed. Install a CUDA-compatible CuPy package, "
            "for example cupy-cuda12x, then run this script again."
        ) from exc

    try:
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        name = props["name"].decode("utf-8")
    except Exception as exc:
        raise SystemExit(f"CuPy is installed, but no usable CUDA GPU was found: {exc}") from exc

    print(f"Using CUDA device {device.id}: {name}")
    return cp


def existing_satellite_indices(info_dir):
    indices = set()
    batch_dir = info_dir / BATCH_DIR_NAME

    if info_dir.exists():
        for path in info_dir.glob("satellite_info_*.*"):
            match = SATELLITE_FILE_PATTERN.fullmatch(path.name)
            if match:
                indices.add(int(match.group(1)))

    if batch_dir.exists():
        for path in batch_dir.glob("trajectory_batch_*.npz"):
            with np.load(path) as data:
                indices.update(int(index) for index in data["indices"])

    return indices


def next_satellite_index(info_dir):
    indices = existing_satellite_indices(info_dir)
    if not indices:
        return 0
    return max(indices) + 1


def assert_no_existing_outputs(info_dir, indices, overwrite_existing):
    if overwrite_existing:
        return

    conflicts = []
    for index in indices:
        text_path = info_dir / f"satellite_info_{index}.txt"
        cache_path = info_dir / f"satellite_info_{index}.npz"
        if text_path.exists() or cache_path.exists():
            conflicts.append(index)

    if conflicts:
        preview = ", ".join(str(index) for index in conflicts[:10])
        suffix = "..." if len(conflicts) > 10 else ""
        raise SystemExit(
            f"Refusing to overwrite existing satellite files for IDs {preview}{suffix}. "
            "Use --overwrite-existing or choose a different --start-index."
        )


def build_initial_conditions(count, start_index, seed):
    """Create randomized starting orbital states for a batch of satellites."""
    rng = np.random.default_rng(seed)
    ids = np.arange(start_index, start_index + count, dtype=np.int64)
    altitudes = rng.uniform(ALTITUDE_MIN, ALTITUDE_MAX, size=count)
    orbital_radii = EARTH_RADIUS + altitudes
    speeds = np.sqrt(MU / orbital_radii)

    positions = np.zeros((count, 3), dtype=np.float64)
    if RANDOMIZE_ORBIT_PHASE:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=count)
        positions[:, 0] = orbital_radii * np.cos(phases)
        positions[:, 2] = orbital_radii * np.sin(phases)
    else:
        positions[:, 0] = rng.uniform(orbital_radii - 5.0, orbital_radii + 5.0)
        positions[:, 2] = np.sqrt(np.abs(orbital_radii**2 - positions[:, 0] ** 2))

    velocities = np.zeros((count, 3), dtype=np.float64)
    velocities[:, 1] = speeds
    masses = rng.uniform(100.0, 10000.0, size=count).astype(np.float64)
    areas = rng.uniform(100.0, 1000.0, size=count).astype(np.float64)

    return ids, positions, velocities, masses, areas


def acceleration(cp, positions, velocities, masses, areas):
    """Compute gravity + simplified atmospheric drag on GPU arrays."""
    distances = cp.linalg.norm(positions, axis=1)
    safe_distances = cp.maximum(distances, 1.0)
    gravity = -positions * (MU / safe_distances**3)[:, None]

    altitude_km = (distances - EARTH_RADIUS) / 1000.0
    safe_altitude_km = cp.maximum(altitude_km, 1.0)
    rho = safe_altitude_km ** (-7.2) * 10**7.6

    speed = cp.linalg.norm(velocities, axis=1)
    drag_scale = 0.5 * rho * speed * DRAG_COEFF * areas / masses
    drag = -drag_scale[:, None] * velocities
    drag = cp.where(speed[:, None] > 0.0, drag, 0.0)

    return gravity + drag


def rk4_step(cp, positions, velocities, masses, areas, dt):
    """Advance a batch of satellite states one time step using RK4."""
    k1_pos = velocities
    k1_vel = acceleration(cp, positions, velocities, masses, areas)

    k2_pos = velocities + 0.5 * dt * k1_vel
    k2_vel = acceleration(
        cp,
        positions + 0.5 * dt * k1_pos,
        velocities + 0.5 * dt * k1_vel,
        masses,
        areas,
    )

    k3_pos = velocities + 0.5 * dt * k2_vel
    k3_vel = acceleration(
        cp,
        positions + 0.5 * dt * k2_pos,
        velocities + 0.5 * dt * k2_vel,
        masses,
        areas,
    )

    k4_pos = velocities + dt * k3_vel
    k4_vel = acceleration(
        cp,
        positions + dt * k3_pos,
        velocities + dt * k3_vel,
        masses,
        areas,
    )

    next_positions = positions + (dt / 6.0) * (k1_pos + 2.0 * k2_pos + 2.0 * k3_pos + k4_pos)
    next_velocities = velocities + (dt / 6.0) * (k1_vel + 2.0 * k2_vel + 2.0 * k3_vel + k4_vel)
    return next_positions, next_velocities


def simulate_gpu_batch(cp, positions_np, velocities_np, masses_np, areas_np, steps, dt):
    """Run the GPU simulation for one batch of satellites and return trajectories."""
    count = len(positions_np)
    positions = cp.asarray(positions_np, dtype=cp.float64)
    velocities = cp.asarray(velocities_np, dtype=cp.float64)
    masses = cp.asarray(masses_np, dtype=cp.float64)
    areas = cp.asarray(areas_np, dtype=cp.float64)

    trajectories = cp.empty((steps, count, 6), dtype=cp.float64)



    trajectories[0, :, :3] = positions

    trajectories[0, :, 3:] = velocities

    active = cp.linalg.norm(positions, axis=1) > EARTH_RADIUS
    progress = ProgressBar(max(steps - 1, 0), "GPU integrating")

    for step in range(1, steps):
        next_positions, next_velocities = rk4_step(cp, positions, velocities, masses, areas, dt)
        positions = cp.where(active[:, None], next_positions, positions)
        velocities = cp.where(active[:, None], next_velocities, velocities)
        trajectories[step, :, :3] = positions
        trajectories[step, :, 3:] = velocities

        still_above_earth = cp.linalg.norm(positions, axis=1) > EARTH_RADIUS
        active = active & still_above_earth
        progress.update(step)

    progress.finish()
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(trajectories)


def trim_decayed_trajectory(pos_vel):
    radii = np.linalg.norm(pos_vel[:, :3], axis=1)
    decayed = np.flatnonzero(radii <= EARTH_RADIUS)
    if len(decayed) == 0:
        return pos_vel
    return pos_vel[: decayed[0] + 1]


def build_result(index, pos_vel, time_hours, area, mass):
    pos_vel = np.asarray(pos_vel, dtype=np.float64)
    time_hours = np.asarray(time_hours, dtype=np.float64)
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
            "sat_id": int(index),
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
        "sat_id": int(index),
    }


def load_satellite_cache(path):
    with np.load(path) as data:
        return {
            "index": int(data["id"]),
            "pos_vel": np.asarray(data["pos_vel"], dtype=np.float64),
            "time_hours": np.asarray(data["time_hours"], dtype=np.float64),
            "area": float(data["area"]),
            "mass": float(data["mass"]),
        }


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


def write_text_records(path, result, start_index=0, append=False):
    """Write a satellite trajectory to a human-readable text file."""
    mode = "a" if append and path.exists() else "w"
    lines = []
    for row in range(start_index, len(result["pos_vel"])):
        time_hours = result["time_hours"][row]
        state = result["pos_vel"][row]
        if row == 0 and mode == "w":
            lines.append(f"T: {time_hours:.2f}h, A: {result['area']} P: {state}\n")
        else:
            lines.append(f"T: {time_hours:.2f}h, P: {state}\n")

    with path.open(mode, encoding="utf-8") as satellite_info:
        satellite_info.writelines(lines)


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
            mass = float(masses[row]) if masses is not None else 1000.0
            results.append(
                build_result(
                    index=int(index),
                    pos_vel=pos_vel[start:stop],
                    time_hours=time_hours[start:stop],
                    area=float(data["areas"][row]),
                    mass=mass,
                )
            )

    return results


def save_batch_cache(path, results, append_existing=APPEND_EXISTING):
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
        areas=np.array([item["area"] for item in results], dtype=np.float64),
        masses=np.array([item["mass"] for item in results], dtype=np.float64),
        min_radius=np.array([item["min_radius"] for item in results], dtype=np.float64),
        max_radius=np.array([item["max_radius"] for item in results], dtype=np.float64),
        min_bounds=np.vstack([item["min_bounds"] for item in results]),
        max_bounds=np.vstack([item["max_bounds"] for item in results]),
    )


def save_results(info_dir, results, write_text, write_individual, write_batch, append_existing):
    """Persist generated results to disk in individual and batch caches."""
    info_dir.mkdir(exist_ok=True)
    batch_dir = info_dir / BATCH_DIR_NAME
    if write_batch:
        batch_dir.mkdir(exist_ok=True)

    for result in results:
        index = result["index"]
        if write_individual:
            save_result_cache(info_dir / f"satellite_info_{index}.npz", result)
        if write_text:
            write_text_records(info_dir / f"satellite_info_{index}.txt", result)

    if not write_batch:
        return

    results_by_batch = {}
    for result in results:
        batch_id = result["index"] // BATCH_SIZE
        results_by_batch.setdefault(batch_id, []).append(result)

    for batch_id, batch_results in sorted(results_by_batch.items()):
        save_batch_cache(
            batch_dir / f"trajectory_batch_{batch_id:04d}.npz",
            batch_results,
            append_existing=append_existing,
        )


def generate_gpu(args):
    cp = require_cupy()
    info_dir = Path(args.info_dir)
    start_index = args.start_index
    if start_index is None:
        start_index = next_satellite_index(info_dir)

    ids, positions, velocities, masses, areas = build_initial_conditions(
        count=args.num_satellites,
        start_index=start_index,
        seed=args.seed,
    )
    assert_no_existing_outputs(info_dir, ids, args.overwrite_existing)

    dt_seconds = args.dt_seconds if args.dt_seconds is not None else DT_SECONDS
    steps = days_to_steps(args.days, dt_seconds)
    time_hours_full = np.arange(steps, dtype=np.float64) * dt_seconds / 3600.0
    print(
        f"Generating {args.num_satellites} GPU satellites for {args.days} days "
        f"({steps} stored steps, dt={dt_seconds}s)."
    )
    print(f"Satellite IDs: {ids[0]}-{ids[-1]}")

    all_results = []
    for batch_start in range(0, args.num_satellites, args.gpu_batch_size):
        batch_stop = min(batch_start + args.gpu_batch_size, args.num_satellites)
        batch_ids = ids[batch_start:batch_stop]
        print(f"GPU batch IDs {batch_ids[0]}-{batch_ids[-1]}")

        trajectories = simulate_gpu_batch(
            cp=cp,
            positions_np=positions[batch_start:batch_stop],
            velocities_np=velocities[batch_start:batch_stop],
            masses_np=masses[batch_start:batch_stop],
            areas_np=areas[batch_start:batch_stop],
            steps=steps,
            dt=dt_seconds,
        )

        batch_results = []
        for local_index, sat_id in enumerate(batch_ids):
            pos_vel = trim_decayed_trajectory(trajectories[:, local_index, :])
            time_hours = time_hours_full[: len(pos_vel)]
            result = build_result(
                index=int(sat_id),
                pos_vel=pos_vel,
                time_hours=time_hours,
                area=areas[batch_start + local_index],
                mass=masses[batch_start + local_index],
            )
            batch_results.append(result)

        save_results(
            info_dir=info_dir,
            results=batch_results,
            write_text=args.write_text,
            write_individual=args.write_individual,
            write_batch=args.write_batch,
            append_existing=not args.overwrite_existing,
        )
        all_results.extend(batch_results)
        print(f"Saved {len(all_results)}/{args.num_satellites} GPU-generated satellites.")

    print(f"GPU generation complete: {len(all_results)} satellites saved to {info_dir}.")


def extend_gpu(args):
    cp = require_cupy()
    info_dir = Path(args.info_dir)
    if not info_dir.exists():
        raise SystemExit(f"No satellite info directory found: {info_dir}")

    satellite_files = sorted(info_dir.glob("satellite_info_*.npz"))
    if not satellite_files:
        raise SystemExit(
            f"No existing satellite cache files found in {info_dir}. "
            "Generate satellites first or place .npz files there."
        )

    print(
        f"Extending {len(satellite_files)} existing satellite trajectories by {args.days} days."
    )

    satellites = [load_satellite_cache(path) for path in satellite_files]
    if args.dt_seconds is None:
        dt_seconds = infer_dt_seconds(satellites[0]["time_hours"])
    else:
        dt_seconds = args.dt_seconds

    steps = days_to_steps(args.days, dt_seconds)
    extension_time = np.arange(steps, dtype=np.float64) * dt_seconds / 3600.0

    all_results = []
    for batch_start in range(0, len(satellites), args.gpu_batch_size):
        batch = satellites[batch_start : batch_start + args.gpu_batch_size]
        print(
            f"Extending GPU batch {batch_start}-{batch_start + len(batch) - 1} "
            f"with dt={dt_seconds}s for {args.days} days."
        )

        initial_positions = np.stack([sat["pos_vel"][-1, :3] for sat in batch])
        initial_velocities = np.stack([sat["pos_vel"][-1, 3:] for sat in batch])
        masses = np.array([sat["mass"] for sat in batch], dtype=np.float64)
        areas = np.array([sat["area"] for sat in batch], dtype=np.float64)

        trajectories = simulate_gpu_batch(
            cp=cp,
            positions_np=initial_positions,
            velocities_np=initial_velocities,
            masses_np=masses,
            areas_np=areas,
            steps=steps,
            dt=dt_seconds,
        )

        batch_results = []
        for local_index, sat in enumerate(batch):
            old_length = len(sat["pos_vel"])
            new_states = (
                trajectories[1:, local_index, :]
                if trajectories.shape[0] > 1
                else np.empty((0, 6), dtype=np.float64)
            )

            if len(new_states) > 0:
                pos_vel = np.vstack([sat["pos_vel"], new_states])
                time_hours = np.concatenate(
                    [sat["time_hours"], sat["time_hours"][-1] + extension_time[1:]]
                )
            else:
                pos_vel = sat["pos_vel"]
                time_hours = sat["time_hours"]

            result = build_result(
                index=int(sat["index"]),
                pos_vel=pos_vel,
                time_hours=time_hours,
                area=sat["area"],
                mass=sat["mass"],
            )

            save_result_cache(info_dir / f"satellite_info_{result['index']}.npz", result)
            if args.write_text:
                text_path = info_dir / f"satellite_info_{result['index']}.txt"
                write_text_records(
                    text_path,
                    result,
                    #start_index=old_length,
                    #append=text_path.exists(),
                )

            batch_results.append(result)
            all_results.append(result)

        if args.write_batch:
            save_results(
                info_dir=info_dir,
                results=batch_results,
                write_text=False,
                write_individual=False,
                write_batch=True,
                append_existing=True,
            )

        print(f"Extended {min(batch_start + len(batch), len(satellites))}/{len(satellites)} satellites.")

    print(
        f"Extended {len(all_results)} existing satellite trajectories by {args.days} days."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Experimental GPU satellite trajectory generator. "
            "Writes outputs compatible with Collisions.py."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["generate", "extend"],
        default="generate",
        help="generate new satellites or extend existing satellite cache files.",
    )
    parser.add_argument("--num-satellites", type=int, default=NUM_SATELLITES)
    parser.add_argument("--days", type=float, default=N_DAYS)
    parser.add_argument("--dt-seconds", type=float, default=None)
    parser.add_argument("--gpu-batch-size", type=int, default=GPU_BATCH_SIZE)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--info-dir", type=Path, default=INFO_DIR)
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--no-text", dest="write_text", action="store_false")
    parser.add_argument("--no-individual-cache", dest="write_individual", action="store_false")
    parser.add_argument("--no-batch-cache", dest="write_batch", action="store_false")
    parser.set_defaults(
        write_text=WRITE_TEXT_OUTPUT,
        write_individual=WRITE_INDIVIDUAL_CACHE,
        write_batch=WRITE_BATCH_CACHE,
    )
    return parser.parse_args()


def main():
    """Main entrypoint for command-line GPU satellite generation or extension."""
    args = parse_args()
    if args.num_satellites <= 0:
        raise SystemExit("--num-satellites must be greater than 0")
    if args.days <= 0:
        raise SystemExit("--days must be greater than 0")
    if args.dt_seconds is not None and args.dt_seconds <= 0:
        raise SystemExit("--dt-seconds must be greater than 0")
    if args.gpu_batch_size <= 0:
        raise SystemExit("--gpu-batch-size must be greater than 0")

    if args.mode == "generate":
        generate_gpu(args)
    else:
        extend_gpu(args)


if __name__ == "__main__":
    main()
