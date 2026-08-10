import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

import numpy as np

"""Large-satellite collision detection using cached trajectory data.

This script loads precomputed satellite trajectory records, optionally trims
older trajectory segments, and finds candidate close approaches using either
spatial hashing or coarse radius/bounds filtering. It then checks each
candidate pair for a collision or minimum distance event.
"""

INFO_DIR = Path("info_files")
BATCH_DIR = INFO_DIR / "batches"
SATELLITE_COUNT = None

CLOSE_APPROACH_DISTANCE = 10000.0
SPATIAL_CELL_SIZE = 10000.0
USE_SPATIAL_HASH = True
MAX_PRINTED_RESULTS = 100
COLLISION_LOG_FILE = Path(__file__).with_name("collision_log.txt")
LARGE_OBJECT_AREA_THRESHOLD = 0.0
# Only check collisions within the last N days of each satellite's recorded trajectory.
# Set to a positive number to enable trimming; set to None or 0 to disable.
CHECK_DAYS = 7

_TIME_PATTERN = re.compile(r"T:\s*([0-9.+-eE]+)h")
_AREA_PATTERN = re.compile(r"A:\s*([0-9.+-eE]+)")
_STATE_PATTERN = re.compile(r"\[(.*?)\]", re.DOTALL)
_NEIGHBOR_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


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


@dataclass(frozen=True)
class SatelliteTrack:
    index: int
    pos_vel: np.ndarray
    time: np.ndarray
    area: float
    min_radius: float
    max_radius: float
    min_bounds: np.ndarray
    max_bounds: np.ndarray

    @property
    def collision_radius(self):
        return float(np.sqrt(self.area / np.pi))


def _iter_records(path):
    record = []
    with path.open("r", encoding="utf-8") as data:
        for line in data:
            if line.startswith("T:") and record:
                yield "".join(record)
                record = []
            record.append(line)

    if record:
        yield "".join(record)


def _metadata(index, pos_vel, time, area):
    """Compute summary metadata for a satellite trajectory."""
    if len(pos_vel) == 0:
        empty_bounds = np.full(3, np.inf)
        return SatelliteTrack(
            index=index,
            pos_vel=pos_vel,
            time=np.asarray(time, dtype=float),
            area=float(area),
            min_radius=np.inf,
            max_radius=-np.inf,
            min_bounds=empty_bounds,
            max_bounds=-empty_bounds,
        )

    positions = pos_vel[:, :3]
    radii = np.linalg.norm(positions, axis=1)
    return SatelliteTrack(
        index=index,
        pos_vel=pos_vel,
        time=np.asarray(time, dtype=float),
        area=float(area),
        min_radius=float(np.min(radii)),
        max_radius=float(np.max(radii)),
        min_bounds=np.min(positions, axis=0),
        max_bounds=np.max(positions, axis=0),
    )


def _track_from_arrays(index, pos_vel, time, area, min_radius, max_radius, min_bounds, max_bounds):
    return SatelliteTrack(
        index=int(index),
        pos_vel=np.asarray(pos_vel, dtype=float),
        time=np.asarray(time, dtype=float),
        area=float(area),
        min_radius=float(min_radius),
        max_radius=float(max_radius),
        min_bounds=np.asarray(min_bounds, dtype=float),
        max_bounds=np.asarray(max_bounds, dtype=float),
    )


def _load_npz_track(index):
    path = INFO_DIR / f"satellite_info_{index}.npz"
    if not path.exists():
        return None

    with np.load(path) as data:
        return _track_from_arrays(
            index=index,
            pos_vel=data["pos_vel"],
            time=data["time_hours"],
            area=data["area"],
            min_radius=data["min_radius"],
            max_radius=data["max_radius"],
            min_bounds=data["min_bounds"],
            max_bounds=data["max_bounds"],
        )


def load_batch_tracks(batch_dir=BATCH_DIR):
    tracks = []
    for path in sorted(batch_dir.glob("trajectory_batch_*.npz")):
        with np.load(path) as data:
            indices = data["indices"]
            offsets = data["offsets"]
            lengths = data["lengths"]
            pos_vel = data["pos_vel"]
            time = data["time_hours"]

            for row, index in enumerate(indices):
                start = int(offsets[row])
                stop = start + int(lengths[row])
                tracks.append(
                    _track_from_arrays(
                        index=index,
                        pos_vel=pos_vel[start:stop],
                        time=time[start:stop],
                        area=data["areas"][row],
                        min_radius=data["min_radius"][row],
                        max_radius=data["max_radius"][row],
                        min_bounds=data["min_bounds"][row],
                        max_bounds=data["max_bounds"][row],
                    )
                )

    return tracks


def retrieve_posvel(filename):
    path = INFO_DIR / f"satellite_info_{filename}.txt"
    time = []
    pos_vel = []
    area = None

    for record in _iter_records(path):
        time_match = _TIME_PATTERN.search(record)
        state_match = _STATE_PATTERN.search(record)
        if not time_match or not state_match:
            continue

        if area is None:
            area_match = _AREA_PATTERN.search(record)
            area = float(area_match.group(1)) if area_match else 0.0

        state = np.fromstring(state_match.group(1).replace("\n", " "), sep=" ")
        if state.size == 6:
            time.append(float(time_match.group(1)))
            pos_vel.append(state)

    return np.asarray(pos_vel, dtype=float), time, float(area or 0.0)


def load_track(index):
    cached_track = _load_npz_track(index)
    if cached_track is not None:
        return cached_track

    pos_vel, time, area = retrieve_posvel(index)
    return _metadata(index, pos_vel, time, area)


def _discover_satellite_count():
    cached_files = list(INFO_DIR.glob("satellite_info_*.npz"))
    if cached_files:
        return len(cached_files)
    return len(list(INFO_DIR.glob("satellite_info_*.txt")))


def load_satellites(num_satellites=SATELLITE_COUNT):
    batch_tracks = load_batch_tracks()
    if batch_tracks:
        tracks = sorted(batch_tracks, key=lambda track: track.index)
        return tracks if num_satellites is None else tracks[:num_satellites]

    if num_satellites is None:
        num_satellites = _discover_satellite_count()
    return [load_track(index) for index in range(num_satellites)]


def can_skip_pair(track_0, track_1, padding=CLOSE_APPROACH_DISTANCE):
    """Return whether two tracks can be safely skipped from pairwise checking."""
    padding += track_0.collision_radius + track_1.collision_radius

    radial_gap = max(
        track_0.min_radius - track_1.max_radius,
        track_1.min_radius - track_0.max_radius,
        0.0,
    )
    if radial_gap > padding:
        return True, "radius"

    axis_gap = np.maximum(
        np.maximum(track_0.min_bounds - track_1.max_bounds, track_1.min_bounds - track_0.max_bounds),
        0.0,
    )
    if np.linalg.norm(axis_gap) > padding:
        return True, "bounds"

    return False, None


def _cell_for_position(position, cell_size):
    return tuple(np.floor(position / cell_size).astype(np.int64))


def _neighbor_cells(cell):
    x, y, z = cell
    for dx, dy, dz in _NEIGHBOR_OFFSETS:
        yield x + dx, y + dy, z + dz


def find_candidate_pairs(tracks, cell_size=SPATIAL_CELL_SIZE):
    """Build candidate pairs using spatial hashing on trajectory positions."""
    track_by_index = {track.index: track for track in tracks}
    max_steps = max((len(track.pos_vel) for track in tracks), default=0)
    candidate_pairs = set()
    occupied_checks = 0
    progress = ProgressBar(max_steps, "Building spatial candidates")

    for step in range(max_steps):
        cells = {}
        for track in tracks:
            if step >= len(track.pos_vel):
                continue

            cell = _cell_for_position(track.pos_vel[step, :3], cell_size)
            cells.setdefault(cell, []).append(track.index)

        for cell, indices in cells.items():
            if len(indices) > 1:
                for pair in combinations(sorted(indices), 2):
                    candidate_pairs.add(pair)

            for neighbor in _neighbor_cells(cell):
                if neighbor <= cell:
                    continue

                neighbor_indices = cells.get(neighbor)
                if not neighbor_indices:
                    continue

                occupied_checks += 1
                for index_0 in indices:
                    for index_1 in neighbor_indices:
                        pair = (index_0, index_1) if index_0 < index_1 else (index_1, index_0)
                        track_0 = track_by_index[pair[0]]
                        track_1 = track_by_index[pair[1]]
                        skip, _reason = can_skip_pair(track_0, track_1)
                        if not skip:
                            candidate_pairs.add(pair)

        progress.update(step + 1)

    progress.finish()
    return candidate_pairs, occupied_checks


def coarse_candidate_pairs(tracks):
    candidates = []
    skipped_by_radius = 0
    skipped_by_bounds = 0
    total_pairs = len(tracks) * (len(tracks) - 1) // 2
    progress = ProgressBar(total_pairs, "Filtering candidate pairs")

    for checked, (track_0, track_1) in enumerate(combinations(tracks, 2), start=1):
        skip, reason = can_skip_pair(track_0, track_1)
        if skip:
            skipped_by_radius += reason == "radius"
            skipped_by_bounds += reason == "bounds"
        else:
            candidates.append((track_0.index, track_1.index))
        progress.update(checked)

    progress.finish()
    return candidates, skipped_by_radius, skipped_by_bounds


def check_collision(pos_vel_0, time_0, area_0, pos_vel_1, time_1, area_1):
    """Evaluate a fine-grained collision check between two trajectory segments."""
    common_steps = min(len(pos_vel_0), len(pos_vel_1))
    if common_steps == 0:
        return False, np.inf, float("nan")

    pos_vel_0 = pos_vel_0[:common_steps]
    pos_vel_1 = pos_vel_1[:common_steps]

    # Align times for the common range; if they differ, use the midpoint.
    times_0 = np.asarray(time_0, dtype=float)[:common_steps]
    times_1 = np.asarray(time_1, dtype=float)[:common_steps]
    if times_0.shape == times_1.shape and np.allclose(times_0, times_1):
        times = times_0
    else:
        times = (times_0 + times_1) / 2.0

    radius_0 = np.sqrt(area_0 / np.pi)
    radius_1 = np.sqrt(area_1 / np.pi)
    collision_distance = radius_0 + radius_1

    distances = np.linalg.norm(pos_vel_0[:, :3] - pos_vel_1[:, :3], axis=1)
    min_idx = int(np.argmin(distances))
    min_distance = float(distances[min_idx])
    collide = bool(np.any(distances < collision_distance))

    # Default simulated time is the time at the minimum-distance step
    sim_time = float(times[min_idx])

    close_indices = np.flatnonzero(distances[1:-1] < CLOSE_APPROACH_DISTANCE) + 1
    for index in close_indices:
        is_local_minimum = distances[index - 1] > distances[index] < distances[index + 1]
        if not is_local_minimum:
            continue

        col_pos_0 = pos_vel_0[index, :3].copy()
        col_vel_0 = pos_vel_0[index, 3:6]
        col_pos_1 = pos_vel_1[index, :3].copy()
        col_vel_1 = pos_vel_1[index, 3:6]

        for step in range(361):
            col_pos_0 += col_vel_0 * 0.1
            col_pos_1 += col_vel_1 * 0.1

            distance = float(np.linalg.norm(col_pos_0 - col_pos_1))
            if distance < min_distance:
                min_distance = distance
                sim_time = float(times[index] + (step + 1) * 0.1)
            if distance < collision_distance:
                collide = True
                sim_time = float(times[index] + (step + 1) * 0.1)
                break

    return collide, min_distance, sim_time


def check_track_collision(track_0, track_1):
    return check_collision(
        track_0.pos_vel,
        track_0.time,
        track_0.area,
        track_1.pos_vel,
        track_1.time,
        track_1.area,
    )


def append_collision_message(index_0, index_1, min_distance, area_0, area_1, sim_time):
    if area_0 <= LARGE_OBJECT_AREA_THRESHOLD or area_1 <= LARGE_OBJECT_AREA_THRESHOLD:
        return False

    # Record simulated time (in hours) rather than wall-clock time.
    message = (
        f"[sim_time={sim_time:.6f}h] Collision detected between large objects {index_0} and {index_1}: "
        f"minimum distance={min_distance:.6f}, areas={area_0:.6f}, {area_1:.6f}"
    )
    with COLLISION_LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    return True


def main():
    satellites = load_satellites()

    # Optionally trim each satellite's trajectory to the last `CHECK_DAYS` days.
    if CHECK_DAYS and CHECK_DAYS > 0:
        trimmed = []
        for track in satellites:
            if len(track.time) == 0:
                continue
            # times are in hours; compute cutoff in hours relative to track end
            cutoff = float(track.time[-1]) - float(CHECK_DAYS) * 24.0
            if cutoff <= float(track.time[0]):
                # nothing to trim
                trimmed.append(track)
                continue

            idx = int(np.searchsorted(track.time, cutoff, side="left"))
            pos_vel_slice = track.pos_vel[idx:]
            time_slice = track.time[idx:]
            if len(pos_vel_slice) == 0:
                continue
            trimmed.append(_metadata(track.index, pos_vel_slice, time_slice, track.area))

        satellites = trimmed
    track_by_index = {track.index: track for track in satellites}
    total_pairs = len(satellites) * (len(satellites) - 1) // 2

    if USE_SPATIAL_HASH:
        candidate_pairs, occupied_checks = find_candidate_pairs(satellites)
        skipped_by_radius = 0
        skipped_by_bounds = 0
        broad_phase = "spatial hash"
    else:
        candidate_pairs, skipped_by_radius, skipped_by_bounds = coarse_candidate_pairs(satellites)
        occupied_checks = 0
        broad_phase = "radius/bounds"

    collisions = []
    closest = []
    printed_results = []
    progress = ProgressBar(len(candidate_pairs), "Checking candidate pairs")

    for checked, (index_0, index_1) in enumerate(sorted(candidate_pairs), start=1):
        track_0 = track_by_index[index_0]
        track_1 = track_by_index[index_1]
        collide, min_distance, sim_time = check_track_collision(track_0, track_1)
        result = (collide, min_distance, index_0, index_1, track_0.area, track_1.area)

        if collide:
            collisions.append(result)
            append_collision_message(index_0, index_1, min_distance, track_0.area, track_1.area, sim_time)
        closest.append(result)

        if len(printed_results) < MAX_PRINTED_RESULTS:
            printed_results.append(result)
        progress.update(checked)

    progress.finish()

    closest.sort(key=lambda item: item[1])
    skipped = total_pairs - len(candidate_pairs)

    for collide, min_distance, index_0, index_1, area_0, area_1 in printed_results:
        print(
            f"Collision: {collide}, minimum distance: {min_distance}, "
            f"between objects ({index_0} and {index_1}) "
            f"with areas: {area_0}, {area_1}"
        )

    if len(candidate_pairs) > len(printed_results):
        print(f"suppressed {len(candidate_pairs) - len(printed_results)} additional candidate-pair results")

    print(f"broad phase: {broad_phase}")
    print(f"loaded satellites: {len(satellites)}")
    print(f"candidate pairs: {len(candidate_pairs)}/{total_pairs}")
    print(f"skipped pairs: {skipped} ({skipped_by_radius} radius, {skipped_by_bounds} bounds)")
    print(f"occupied neighbor-cell checks: {occupied_checks}")
    print(f"collisions found: {len(collisions)}")

    if closest:
        print("closest candidate approaches:")
        for collide, min_distance, index_0, index_1, _area_0, _area_1 in closest[:10]:
            print(f"  {index_0}-{index_1}: collision={collide}, min_distance={min_distance}")

    print("done")





if __name__ == "__main__":
    main()
