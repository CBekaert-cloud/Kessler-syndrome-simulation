# Kessler Syndrome Simulation

This project simulates low Earth orbit satellite trajectories for objects experiencing a gravitional and atmospheric drag force, writes trajectory output, and checks for close approaches/collisions.

The code has been refactored and optimized so the output format remains familiar while the larger collision workflow can scale beyond the original all-pairs implementation.


## satellite.py

Creates classes considering small and large objects, which have appropriate attributes, and contain methods to propagate the orbit and check for any collisions with small objects using probabilities


## generate_gpu.py

This file in the program generates a number of satellites which can be edited by changing NUM_SATELLITES, with trajectories spanning a select number of days which can be changed. Each satellites can be given a randomised phase and there is a select altitude range to choose from when creating the satellites.

This file can also extend the trajectories of satellites which have already been created by changing the mode from 'generate' to 'extend'.

It does this by creating satellite classes found in satellite.py


## main.py 

main.py has the same functuality as generate_gpu, except that it doesn't use the GPU to simulate the satellites' trajectory. This is a lot slower than using the GPU.


## collisions.py

Looks through each satellite and its trajectory, determines possible collision pairs between satellites to then determine whether a collision occurs or not, where if a collision occurs it is saved to a collision log file.


## Main Configuration Values

In `generate_gpu.py`:

```python
NUM_SATELLITES = 2000
BATCH_SIZE = 500
ALTITUDE_MIN = 200000.0
ALTITUDE_MAX = 200050.0
RANDOMIZE_ORBIT_PHASE = True
WRITE_TEXT_OUTPUT = False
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
