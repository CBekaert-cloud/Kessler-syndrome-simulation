# Kessler Syndrome Simulation

This project simulates low Earth orbit satellite trajectories with gravity and a simple atmospheric drag model, writes trajectory output, and checks for close approaches/collisions.

The code has been refactored and optimized so the output format remains familiar while the larger collision workflow can scale beyond the original all-pairs implementation.

## Current Entry Points

Generate trajectories:

```powershell
.\.venv\Scripts\python.exe main.py
```

Run collision detection:

```powershell
.\.venv\Scripts\python.exe Collisions.py
```

## What Changed

### Safer Script Structure

`main.py` and `Collisions.py` now use explicit `main()` entry points. This means importing either file no longer immediately starts a long simulation or collision run.

### Faster Trajectory Output

The original human-readable `.txt` trajectory files are still supported:

```text
ISS_info.txt
info_files/satellite_info_0.txt
info_files/satellite_info_1.txt
...
```

The generator can also write binary NumPy caches:

```text
ISS_info.npz
info_files/satellite_info_0.npz
info_files/satellite_info_1.npz
...
```

For large runs, it also writes batch files:

```text
info_files/batches/trajectory_batch_0000.npz
info_files/batches/trajectory_batch_0001.npz
...
```

The `.npz` files store the same trajectory arrays produced by the simulation, plus metadata used for fast collision filtering.

### Batch Storage for Large Runs

For thousands of satellites, writing one text file and one cache file per satellite becomes slow and messy. `main.py` now supports batch trajectory cache files using:

```python
BATCH_SIZE = 500
WRITE_BATCH_CACHE = True
```

For very large runs, use:

```python
NUM_SATELLITES = 11000
WRITE_TEXT_OUTPUT = False
WRITE_INDIVIDUAL_CACHE = False
WRITE_BATCH_CACHE = True
```

This avoids creating tens of thousands of small files.

### Parallel Generation

Satellite trajectory generation uses `ProcessPoolExecutor`, so independent satellite integrations can run across CPU cores.

This improves throughput, but the numerical orbital integration is still the main cost for large datasets.

Generation now prints a lightweight progress bar for each batch, including elapsed time and estimated remaining time.

### Cached Collision Loading

`Collisions.py` now loads data in this order:

1. Batch `.npz` files from `info_files/batches/`
2. Individual satellite `.npz` cache files
3. Original text files as a fallback

The original `retrieve_posvel(...)` text parser still exists for compatibility.

### Unique Pair Checking

The original collision code checked ordered pairs:

```text
0 vs 1
1 vs 0
```

The optimized version checks unique pairs only:

```text
0 vs 1
```

This cuts the pair count almost in half without changing the physical result for pairwise distance checks.

### Broad-Phase Filtering

`Collisions.py` now avoids many impossible or unlikely detailed checks before running the expensive narrow collision logic.

It uses:

- radius range checks,
- trajectory bounding boxes,
- spatial hashing per timestep.

The spatial hash divides space into grid cells:

```python
SPATIAL_CELL_SIZE = 10000.0
```

At each timestep, satellites are placed into cells. Only satellites in the same or neighboring cells become candidate collision pairs.

This matters for large datasets because it avoids checking every satellite against every other satellite.

### Reduced Console Output

Large runs should not print millions of pair results. `Collisions.py` now prints only the first set of candidate results:

```python
MAX_PRINTED_RESULTS = 100
```

It then prints summary statistics, including:

- loaded satellite count,
- candidate pair count,
- skipped pair count,
- collisions found,
- closest candidate approaches.

Collision detection also prints progress bars while building spatial-hash candidates and while checking candidate pairs.

## Why The Optimized Data Is Still Trustworthy

The optimizations preserve the same simulation and collision assumptions that the original project used.

### The Same Trajectory Data Is Used

The `.npz` caches are written directly from `satellite.ys` and `satellite.ts`, which are the same arrays used to write the `.txt` files.

The cache does not recalculate the orbit differently. It stores the same generated states in a faster-to-load format.

### Text Output Remains Compatible

When text output is enabled, the files still follow the same basic format:

```text
T: ...h, A: ... P: [x y z vx vy vz]
T: ...h, P: [x y z vx vy vz]
```

Existing workflows that read these text files can still use them.

### Unique Pairs Do Not Remove Information

For distance-based collision checks:

```text
distance(A, B) == distance(B, A)
```

Checking both directions duplicates work. Checking each pair once preserves the same collision result.

### Broad-Phase Filtering Is Conservative Within The Current Model

The broad phase is designed to remove pairs that cannot be close under the sampled trajectory model:

- If two radial ranges never overlap within the configured padding, they are skipped.
- If two trajectory bounding boxes are separated by more than the configured padding, they are skipped.
- If two satellites are never in the same or neighboring spatial grid cells at sampled timesteps, they are not promoted to narrow checking.

With `SPATIAL_CELL_SIZE = CLOSE_APPROACH_DISTANCE = 10000.0`, any two objects within the close-approach threshold at a sampled timestep should fall in the same or neighboring grid cells.

The narrow phase still performs the detailed distance calculation on candidate pairs.

### The Collision Algorithm Itself Was Not Replaced

The narrow collision logic still:

- compares positions over shared timesteps,
- finds close sampled approaches,
- refines local close approaches using velocity extrapolation,
- compares distance against the collision radii inferred from object area.

The optimized pipeline changes which pairs reach that narrow phase; it does not change how a candidate pair is judged.

## Important Trust Boundaries

The results are trustworthy for comparing outputs inside this project, under this project's assumptions. They should not be treated as high-fidelity orbital safety predictions.

Known limitations:

- Satellite generation is random unless a seed is added.
- The atmosphere/drag model is simplified.
- Collision detection is based on sampled timesteps plus local extrapolation.
- If two satellites pass close between sampled timesteps without being close at any sampled timestep, the current model may miss them. This was already true of the original approach.
- The broad-phase spatial hash preserves the current sampled-timestep model; it does not solve continuous-time collision detection.
- The model does not include all real-world perturbations, object attitude, fragmentation, covariance, tracking uncertainty, or real conjunction assessment methods.

So the data is safe to trust as an optimized version of this simulation, not as authoritative real-world space traffic analysis.

## Large Run Guidance

For an 11,000 satellite run, use batch-only output:

```python
NUM_SATELLITES = 11000
WRITE_TEXT_OUTPUT = False
WRITE_INDIVIDUAL_CACHE = False
WRITE_BATCH_CACHE = True
```

Recommended staged test:

1. Run `NUM_SATELLITES = 500`
2. Check runtime and disk usage
3. Run `NUM_SATELLITES = 1000`
4. Estimate the 11,000 run from measured performance

Collision detection is now much more scalable, but trajectory generation is still CPU-heavy.

## Performance Notes From Local Testing

On the 30-satellite sample:

- Collision detection completed in about one second after spatial hashing.
- Candidate pairs dropped from `435` possible unique pairs to `45` in one test run.
- Batch loading correctly detected all generated satellites.

Actual performance varies because the satellite generator is random and different trajectories can make the orbital solver work harder.

## Main Configuration Values

In `main.py`:

```python
NUM_SATELLITES = 30
BATCH_SIZE = 500
ALTITUDE_MIN = 200000.0
ALTITUDE_MAX = 200005.0
RANDOMIZE_ORBIT_PHASE = True
WRITE_TEXT_OUTPUT = True
WRITE_INDIVIDUAL_CACHE = True
WRITE_BATCH_CACHE = True
```

In `Collisions.py`:

```python
CLOSE_APPROACH_DISTANCE = 10000.0
SPATIAL_CELL_SIZE = 10000.0
USE_SPATIAL_HASH = True
MAX_PRINTED_RESULTS = 100
```
