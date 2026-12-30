module;

export module frenkel_ladd_cuda;

import std;

import double3;
import frenkel_ladd_analysis;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;

export namespace FrenkelLadd
{
/// Returns true when an NVIDIA CUDA driver (`libcuda` / `nvcuda.dll`) and at least one FP64-capable GPU (CC >= 7.0)
/// are available at runtime. Requires no build-time CUDA toolkit and no NVRTC library.
[[nodiscard]] bool isCudaGpuAvailable();

/// Human-readable description of the detected CUDA GPU or the reason CUDA is unavailable.
[[nodiscard]] std::string cudaGpuStatusString();

/// Creates and attaches a persistent FP64 CUDA force-field backend onto `evaluator.deviceBackend`.
/// Throws `std::runtime_error` if no compatible CUDA GPU is available.
void attachCudaForceFieldBackend(FLForceFieldEvaluator& evaluator);

/// Overrides the current per-atom neighbor table capacity on an attached CUDA backend (minimum 1).
/// Used for deterministic testing of dynamic neighbor-table overflow recovery (`errCode == 5`).
void setCudaMaxNeighborsCapacity(FLForceFieldEvaluator& evaluator, int maxNeighborsCapacity);

/// Returns `{capacity, maxObservedNeighbors}` from an attached CUDA backend.
[[nodiscard]] std::pair<int, int> getCudaNeighborTableStats(const FLForceFieldEvaluator& evaluator);

/// Executes the bidirectional fixed-cell Frenkel-Ladd switching MD protocol completely resident on the CUDA GPU
/// in IEEE-754 FP64 precision (`--fmad=false`), consuming the exact same host PRNG streams (`velocityRng` and
/// `csvrRng`) and feeding the exact same `FLSwitchingSession` (`ExactAccumulator` free-energy analysis and output
/// writers) as CPU switching. Because bonded force accumulation and energy reductions use `atomicAdd(double*, double)`,
/// single-point forces/energies agree with CPU to ~1e-12..1e-14 while long chaotic MD trajectories are statistically
/// equivalent rather than bitwise identical.
[[nodiscard]] FLSwitchingRunOutput runFixedCellSwitchingGpuResident(
    FLState& state, FLForceFieldEvaluator& evaluator, const FLEinsteinAnchor& anchor,
    const FLSwitchingSettings& settings, const std::optional<std::filesystem::path>& outputDir = std::nullopt);

/// Executes pure fixed-cell Velocity-Verlet NVE MD completely resident on the CUDA GPU in FP64 (`--fmad=false`).
[[nodiscard]] FLPureNVEBenchmarkResult runPureNVEFixedCellGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                                      std::size_t steps, double temperatureK,
                                                                      double dtFs, std::uint64_t seed);

/// Executes fixed-cell FIRE atomic minimization completely resident on the CUDA GPU in FP64 (`--fmad=false`),
/// eliminating per-iteration PCIe round-trips during mean-cell anchor relaxation and post-switch quenching.
[[nodiscard]] FLMinimizationSummary runFixedCellFIREGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                                double etolRel, double ftolKcalMolA, double dmaxA,
                                                                std::size_t maxIterations, std::size_t maxEvaluations);

/// Executes fixed-cell Velocity-Verlet + momentum rescale + global CSVR 3D unwrapped per-type MSD sampling completely
/// resident on the CUDA GPU in FP64 (`--fmad=false`), returning mean MSD [A^2] ordered identically to `sortedTypeIds`.
[[nodiscard]] std::vector<double> runFixedCellMSDGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                             std::span<const double3> anchorUnwrappedBySlot,
                                                             std::span<const std::size_t> sortedTypeIds,
                                                             std::size_t equilibrationSteps, std::size_t averagingSteps,
                                                             std::size_t sampleIntervalSteps, double temperatureK,
                                                             double tauThermostatFs, double dtFs, std::uint64_t seed);

struct FLGpuNphStepSample
{
  double peKcalMol{0.0};
  double tempK{0.0};
  double volumeA3{0.0};
  double lx{0.0};
  double ly{0.0};
  double lz{0.0};
  double xy{0.0};
  double xz{0.0};
  double yz{0.0};
};

/// Executes restricted lower-triangular triclinic MTK NPH + global CSVR cell equilibration and averaging completely
/// resident on the CUDA GPU in FP64 (`--fmad=false`), returning per-step thermodynamic/cell samples for the averaging
/// window `(equilibrationSteps + 1 .. equilibrationSteps + averagingSteps)`.
[[nodiscard]] std::vector<FLGpuNphStepSample> runTriclinicNPHGpuResident(
    FLState& state, FLForceFieldEvaluator& evaluator, std::size_t equilibrationSteps, std::size_t averagingSteps,
    double temperatureK, double externalPressureAtm, double tauThermostatFs, double tauBarostatFs, double dtFs,
    std::uint64_t seed);
}  // namespace FrenkelLadd
