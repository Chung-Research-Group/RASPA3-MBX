# Binary ParallelTMMC on Linux

Use this experimental mode to sample the **joint molecule counts of two exchangeable adsorbates**.
It partitions an inclusive count rectangle into overlapping windows. Independent processes run
the native joint `MonteCarloTransitionMatrix` driver. Within a window, walkers share adaptive
counts and freeze the same bias for production. Different windows have independent biases.

## Run the tracer example

Start with a Linux build of `raspa3` and Python 3.10 or newer. The
[noninteracting example](../examples/parallel/joint_parallel_tmmc/simulation.json)
uses no external framework, MBX or CUDA. From the repository root with `raspa3` on PATH, run

```bash
binary=$(command -v raspa3)
case_dir=$(mktemp -d)
cp examples/parallel/joint_parallel_tmmc/*.json "$case_dir/"
(cd "$case_dir" && RASPA_DIR="$case_dir" "$binary")
python3 tests/joint_parallel_tmmc.py --binary "$binary"
```

The test runs fresh cases, checks accepted move records and compares the reweighted grid to
the product of two independent Poisson laws truncated to the specified count rectangle.
The example has 100 windows, 900 possible count pairs, 180 neighboring pairs and 81 interior
four-window intersections. Each production walker attempts 400 × 50 moves.

## Choose the grid and process budget

Specify the two axes in `Components` order. Give each adsorbate explicit integer
`MinMacrostate`, `MaxMacrostate` and an initial `CreateNumberOfMolecules` in range.
The coordinator clamps each initial count to the window bounds. Packing can still fail.
Use one system, a single temperature, a fresh directory, positive production cycles and
a fixed schedule. The following keys are a subset of the complete example.

```json
{
  "SimulationType": "ParallelTMMC",
  "JointTMMCWalkers": 1,
  "NumberOfWindows": [10, 10],
  "JointTMMCOverlap": [2, 2],
  "JointTMMCMaxWorkers": 6,
  "JointTMMCStepsPerCycle": 50,
  "JointTMMCTrackCrossings": true,
  "UseTMMCBias": true,
  "WriteBinaryRestartEvery": 0
}
```

| Field | Meaning |
| --- | --- |
| `JointTMMCWalkers` | Enables binary parallel mode. Set 1–64 walkers **per window**. Omit to retain the upstream scalar driver. |
| `NumberOfWindows` | Two positive counts. Omit or use `[1,1]` for a single pooled window. |
| `JointTMMCOverlap` | Shared integer count values on each axis. For a split axis of minimum core width *w*, choose 1 to *w* − 1. The default is max(1, floor(*w*/5)). Use 0 on an unsplit axis. |
| `JointTMMCMaxWorkers` | Cap on sampling processes. Defaults to the walker count. All walkers in a window must fit at once. Coordinator processes are additional. |
| `JointTMMCStepsPerCycle` | Positive fixed move budget per cycle. Required for axis feedback. Otherwise standard cycle lengths apply. |
| `JointTMMCTrackCrossings` | Opt in to per-walker directed counts and a sparse event log in production. |

Core widths differ by at most one value. The earlier cores get any remainder. For odd overlaps,
the higher-index window extends one more value toward its neighbor than the lower-index window does.
Denser initial windows start first. Window and walker indices determine the streams for a fixed
`RandomSeed`, independently of completion order.

Run from the directory with `simulation.json`. Keep inputs self-contained. The driver copies
top-level `.json`, `.cif`, `.dat`, `.def`, `.nrg`, `.pes`, `.grid` and `.cube` inputs (plus any
local relative `ForceField` or `MBXSettingsFile` paths) into private worker directories. Each worker
uses one thread. The dispatcher uses Linux process spawning, `/proc/self/exe` and local sockets.
For GPU applications, bind the job to the intended GPUs via `CUDA_VISIBLE_DEVICES`. Concurrent
windows and pooled walkers cycle across the visible device list. For distinct grids on different GPUs,
launch them in separate directories. Budget memory for all concurrent worker processes (coordinators
release their template `System` before spawning workers).

## Bias and sampling reservoirs

In binary `ParallelTMMC` (`JointTMMCWalkers`), `JointTMMCCenterBias` defaults to `true`, shifting
the minimum bias to zero before capping each histogram update so repeated normalizations cannot
saturate `maxBias`. Set `"JointTMMCCenterBias": false` explicitly only to reproduce uncentered
standalone `MonteCarloTransitionMatrix` updates. CFCMC fractional swaps and volume moves are
rejected because the 2D macrostate matrix tracks integer molecule counts at fixed box volume.
To replace the default feedback, add the example's `JointTMMCAxisBias` object.

```json
{
  "SampleTMMCEvery": 1,
  "NumberOfEquilibrationCycles": 80,
  "JointTMMCAxisBias": {
    "InitialGain": [0.7, 0.85],
    "FinalGain": [0.045, 0.05],
    "SlopeLimit": [2.25, 1.65],
    "HoldCycles": 20
  }
}
```

Each pair has one value per axis in [1e-8, 30]. Final gains cannot exceed initial gains.
Both adaptation and the subsequent hold must contain a positive integer number of
`SampleTMMCEvery` intervals. In this example, 60 adaptive updates precede 20 hold cycles.
Initialization counts are discarded before this feedback begins. Each interval pools walker
histograms before updating the two count marginals. The algorithm subtracts the marginal
occupancy fraction times a geometrically decaying gain, bounds adjacent log-bias differences
and shifts each minimum to zero. The sum of the two biases is capped at the matrix maximum.
Axis feedback always centers its own values. The production matrix and histogram start empty
after the hold. The adaptive estimator uses histogram feedback, distinct from the scalar
driver's HybridTM. No cross-window configuration exchange occurs.

For an optional sampling ladder, set `JointTMMCFugacityScales` to two arrays of positive
multipliers, one entry per window along each axis. This requires positive parent pressure,
positive mole fractions summing to one and explicit unit fugacity coefficients. Each window
uses scaled partial pressures, so its total pressure can differ from the target. For count pair
*n* and window *i*, the WHAM weight is proportional to

```text
exp(bias_i(n) + sum_k n_k log(scale_i,k))
```

The unscaled parent defines the reconstruction target. The code subtracts a window-specific
constant from the log weight for numerical stability. Large contrasts require narrower windows.

## Read the output

- `joint-tmmc/grid.json` records bounds, seed, launch order, exit status, shared visits,
  four-way intersections, connected components and largest component. Only successful
  windows enter the component count. Two neighboring windows must visit the same **pair**
  in production to share an edge.
- `joint-tmmc/distribution.csv` contains probabilities normalized on observed support.
  The driver writes it only after every window succeeds, the observed graph connects
  and the WHAM iteration converges. Inspect `status` even after a zero exit code.
  `disconnected` and `wham_iteration_limit` withhold the distribution. A failed worker
  produces an incomplete grid and the grid run fails. Check the affected `walker.log`.
- A single window writes `joint-tmmc/summary.json` and `joint-tmmc/tmmc_statistics.txt`.
  Multiple walkers in a grid use this same layout under each `window-r-c` directory.
  The collection matrix, histogram and energy sums are pooled only within a window.
- With tracking enabled, each worker's `tmmc/crossings.csv` records directional departures
  and first- and second-half visits. `tmmc/travel.csv` records the one-based production step
  and source and destination state indices for accepted changes. Repeated stays have no
  event. Use the ordered events to count whole-window returns. The buffer flushes at 4096
  events. The final CSV names are published at the end of production.

Full grid connectivity establishes overlap of observed counts only. Check repeat visits,
time blocks, endpoints, bidirectional moves and independent runs before interpreting a
physical loading. No resume, automatic stopping, scalar temperature ladder, or simulation
with more than two exchangeable species is implemented for this mode.
