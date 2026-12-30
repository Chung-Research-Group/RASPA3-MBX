module;

export module frenkel_ladd_md;

import std;

import double3;
import frenkel_ladd_analysis;
import frenkel_ladd_forcefield;
import json;
import randomnumbers;

export namespace FrenkelLadd
{
/// ID-indexed unwrapped reference positions and per-type spring constants for the Einstein crystal (Sec. 6-7).
struct FLEinsteinAnchor
{
  std::vector<double3> x0UnwrappedById{};  // 1-based immutable atom ID -> unwrapped reference position [A]
  std::vector<double> springByType{};      // 1-based atom type -> k_a [kcal/(mol * A^2)]
  std::vector<EinsteinTypeEntry> typeTable{};
  std::size_t nrep{1};
  double referenceVolumeA3{0.0};
  double3 referenceCOM{};
  std::string referenceDigest{};

  FLEinsteinAnchor();
  ~FLEinsteinAnchor();

  [[nodiscard]] static FLEinsteinAnchor fromStateAndTypeTable(const FLState& referenceState,
                                                              std::span<const EinsteinTypeEntry> types,
                                                              std::size_t nrep, double volumeA3,
                                                              std::string digest = {});
};

struct FLEinsteinEvaluation
{
  double totalEnergyKcalMol{0.0};
  std::vector<double> energyByTypeIndex{};  // ordered identically to anchor.typeTable
  std::vector<double3> forcesBySlot{};      // -k_{type(slot)} * u_slot [kcal/(mol * A)]
};

/// Evaluates continuous unwrapped displacements u_i = r_i^u - r_i^{0,u} (NEVER minimum-image wrapped),
/// spring energy U_EC = 0.5 * sum_i k_i |u_i|^2, per-type spring energies, and spring forces -k_i * u_i.
[[nodiscard]] FLEinsteinEvaluation evaluateEinsteinCrystal(const FLState& state, const FLEinsteinAnchor& anchor);

struct FLMixedForceResult
{
  double lambda{0.0};
  double uRealKcalMol{0.0};
  double uECKcalMol{0.0};
  double dEnergyKcalMol{0.0};  // D = U_real - U_EC (no projection energy added, Sec. 7.1 & 7.3)
  std::vector<double3> mixedForcesBeforeProjection{};
  std::vector<double3> projectedForcesBySlot{};
  double3 netForceBeforeProjection{};
  double3 netForceAfterProjection{};
};

/// Forms G_i = (1 - lambda) F_{i,real} - lambda k_i u_i and applies one global mass-ratio projection
/// F_i^used = G_i - (m_i / M) sum_j G_j across the entire supercell (never per-subnetwork, Sec. 7.3).
[[nodiscard]] FLMixedForceResult computeMixedAndProjectedForces(const FLState& state, double uRealKcalMol,
                                                                std::span<const double3> realForcesBySlot,
                                                                const FLEinsteinEvaluation& ecEval, double lambda);

/// Samples chi-squared distribution with `degreesOfFreedom` >= 1 using RandomNumber.
[[nodiscard]] double sampleChiSquared(RandomNumber& rng, std::size_t degreesOfFreedom);

/// Computes COM-relative translational kinetic energy in kcal/mol and temperature in K (nu = 3N - 3).
[[nodiscard]] std::pair<double, double> computeComRelativeKineticEnergyAndTemp(const FLState& state);

/// Initializes Gaussian velocities in canonical immutable atom-ID order (1..N), removes linear momentum,
/// and rescales to target temperature T with nu = 3N - 3 degrees of freedom.
void initializeGaussianVelocities(FLState& state, double temperatureK, RandomNumber& rng);

/// Removes total linear momentum while preserving total kinetic energy (`fix momentum 1 linear 1 1 1 rescale`).
void removeLinearMomentumRescale(FLState& state);

/// Applies a single global CSVR thermostat (`fix temp/csvr`, nu = 3N - 3) to COM-relative velocities (Sec. 8.1).
/// Throws std::runtime_error if COM-relative kinetic energy K <= 0.
[[nodiscard]] double applyGlobalCSVR(FLState& state, double targetTemperatureK, double tauFs, double dtFs,
                                     RandomNumber& rng);

enum class FLThermostatKind : std::uint8_t
{
  GlobalCSVR = 0,
  ProjectedLangevin = 1
};

enum class FLOptimizerKind : std::uint8_t
{
  FIRE = 0,
  LBFGS = 1
};

enum class FLBarostatMode : std::uint8_t
{
  Triclinic = 0,
  Anisotropic = 1,
  Isotropic = 2,
  FixedCell = 3
};

inline constexpr std::string_view kBaselineCsvrModelId = "R2-P-v1-cp01";
inline constexpr std::string_view kProjectedLangevinModelId = "R2-P-v1-langevin-comproj";

/// Stateless counter-based Philox4x32-10 + Box-Muller Gaussian triple keyed by `(seed, step, immutableAtomId)`.
[[nodiscard]] double3 philoxBaoabGaussian3(std::uint64_t seed, std::uint64_t step, std::uint32_t atomId) noexcept;

/// Applies one exact mass-weighted COM-projected Ornstein-Uhlenbeck velocity step (duration `dtFs`, damping `tauFs`)
/// without kinetic-energy rescaling, preserving exact conditional canonical variance on sum_i m_i v_i == 0.
void applyProjectedLangevinOU(FLState& state, double targetTemperatureK, double tauFs, double dtFs, std::uint64_t seed,
                              std::size_t stepIndex);

/// Fixed-cell local structure minimization summary (FIRE or L-BFGS).
struct FLMinimizationSummary
{
  std::size_t iterations{0};
  std::size_t evaluations{0};
  double initialPEKcalMol{0.0};
  double finalPEKcalMol{0.0};
  double maxAtomForceNormKcalMolA{0.0};
  double maxAbsPressureAtm{0.0};
  double wallSeconds{0.0};
  bool converged{false};
  std::string optimizer{"fire"};

  [[nodiscard]] nlohmann::json toJson() const;
};

[[nodiscard]] FLMinimizationSummary minimizeFixedCellFIRE(FLState& state, FLForceFieldEvaluator& evaluator,
                                                          double etolRel = 1.0e-6, double ftolKcalMolA = 0.0,
                                                          double dmaxA = 0.05, std::size_t maxIterations = 10000,
                                                          std::size_t maxEvaluations = 100000);

/// Fixed-cell continuous-unwrapped limited-memory BFGS (`m = 8`) with Armijo backtracking and `dmaxA` step cap.
[[nodiscard]] FLMinimizationSummary minimizeFixedCellLBFGS(FLState& state, FLForceFieldEvaluator& evaluator,
                                                           double etolRel = 1.0e-6, double ftolKcalMolA = 0.0,
                                                           double dmaxA = 0.05, std::size_t maxIterations = 2000,
                                                           std::size_t maxEvaluations = 20000);

/// Dispatches fixed-cell local minimization to `FIRE` (LAMMPS default) or `LBFGS`.
[[nodiscard]] FLMinimizationSummary minimizeFixedCellStructure(FLState& state, FLForceFieldEvaluator& evaluator,
                                                               FLOptimizerKind optimizer = FLOptimizerKind::FIRE,
                                                               double etolRel = 1.0e-6, double ftolKcalMolA = 0.0,
                                                               double dmaxA = 0.05, std::size_t maxIterations = 10000,
                                                               std::size_t maxEvaluations = 100000);

struct FLSwitchingSettings
{
  double temperatureK{300.0};
  double externalPressureAtm{0.0};
  double dtFs{1.0};
  double tauThermostatFs{100.0};
  std::size_t endpointEquilibrationSteps{30000};
  std::size_t switchStepsEach{400000};
  std::uint64_t seed{29511404};
  std::size_t monitorStride{100};
  bool runPostSwitchQuench{true};
  std::size_t numThreads{1};
  bool useGPU{false};
  FLThermostatKind thermostat{FLThermostatKind::ProjectedLangevin};
  FLOptimizerKind optimizer{FLOptimizerKind::FIRE};
  std::string model{kProjectedLangevinModelId};
};

struct FLCOMCheckSummary
{
  double maxEveryStepCOMDriftA{0.0};
  double maxResidualForceNormKcalMolA{0.0};
  std::size_t checkedSteps{0};
  double3 referenceCOM{};
  bool passCOM{false};
  std::string modelDescription{"R2-P-v1 mass projection, CSVR unchanged"};

  [[nodiscard]] nlohmann::json toJson() const;
};

struct FLFailureRecord
{
  std::string stage{};
  std::string direction{};
  std::size_t lastCompletedStep{0};
  std::uint64_t seed{0};
  std::string errorMessage{};

  [[nodiscard]] nlohmann::json toJson() const;
};

struct FLSwitchingRunOutput
{
  std::vector<SwitchingSample> forwardSamples{};
  std::vector<SwitchingSample> backwardSamples{};
  std::vector<TimestampedSwitchingSample> forwardTimestamped{};
  std::vector<TimestampedSwitchingSample> backwardTimestamped{};
  FLCOMCheckSummary comCheck{};
  std::optional<EndpointEquipartitionReport> lambda1Endpoint{};
  PairAnalysisResult analysis{};
  std::optional<FLMinimizationSummary> postSwitchQuench{};
  double mdLoopWallSeconds{0.0};
};

struct FLPureNVEBenchmarkResult
{
  std::size_t steps{0};
  double loopWallSeconds{0.0};
  double initialPEKcalMol{0.0};
  double initialKEKcalMol{0.0};
  double finalPEKcalMol{0.0};
  double finalKEKcalMol{0.0};
};

/// Shared recorder, diagnostic streamer, and compensated trapezoidal post-processor used identically across
/// custom-potential switching, zero-allocation CPU switching, and CUDA GPU-resident switching.
class FLSwitchingSession
{
 public:
  FLSwitchingSession(const FLEinsteinAnchor& anchor, const FLSwitchingSettings& settings, const double3& initialCOM,
                     const std::optional<std::filesystem::path>& outputDir);

  [[nodiscard]] static std::string directionForStep(std::size_t step, std::size_t eqSteps, std::size_t swSteps);
  [[nodiscard]] bool needsTypeEnergies(std::size_t step) const noexcept;
  void setActiveStep(std::size_t step);

  void recordStep(std::size_t step, double lambdaVal, double dEnergyKcalMol, const double3& com,
                  const double3& residualForce, std::span<const double> typeEnergies = {});

  [[nodiscard]] FLSwitchingRunOutput finalize();
  void writeFailureIfOutputDir(std::string_view errorMessage) const;

 private:
  const FLEinsteinAnchor& anchor_;
  FLSwitchingSettings settings_;
  double3 initialCOM_{};
  std::optional<std::filesystem::path> outputDir_{};
  std::size_t eq_{0};
  std::size_t sw_{0};
  std::size_t nTypes_{0};
  double lowerEndpointStep_{0.0};
  double upperEndpointStep_{0.0};

  std::size_t activeStep_{0};
  std::string activeDirection_{"equilibration_lambda0"};

  std::ofstream forwardOut_{};
  std::ofstream backwardOut_{};
  std::ofstream comSpringsOut_{};
  std::ofstream comForceOut_{};

  std::vector<ExactAccumulator> endpointTypeSums_{};
  std::size_t endpointSamples_{0};
  FLSwitchingRunOutput output_{};
};

/// Executes the bidirectional fixed-cell Frenkel-Ladd switching MD protocol in memory (Sec. 8).
/// Accepts any potential evaluator callback `(const FLState&) -> pair<double, vector<double3>>`, enabling both
/// full R2-P MOF switching and exact analytical 2-atom harmonic oscillator MD benchmarks.
using FLPotentialCallback = std::function<std::pair<double, std::vector<double3>>(const FLState&)>;

[[nodiscard]] FLSwitchingRunOutput runFixedCellSwitchingCustomPotential(
    FLState& state, const FLPotentialCallback& potentialCallback, const FLEinsteinAnchor& anchor,
    const FLSwitchingSettings& settings, const std::optional<std::filesystem::path>& outputDir = std::nullopt);

[[nodiscard]] FLSwitchingRunOutput runFixedCellSwitching(
    FLState& state, FLForceFieldEvaluator& evaluator, const FLEinsteinAnchor& anchor,
    const FLSwitchingSettings& settings, const std::optional<std::filesystem::path>& outputDir = std::nullopt,
    const FLLammpsDataFile* templateDataForOutput = nullptr);

/// Loads stored reference files (`switching_reference.data`, `spring_reference.dump`, `forcefield.*.in`,
/// `force_k.dat`, `volume.dat`, and `conditions.json`) and executes fixed-cell switching into a fresh `outputDir`.
/// Never overwrites files in `referencePairDir`.
[[nodiscard]] FLSwitchingRunOutput runFixedCellSwitchingFromStoredReference(
    const std::filesystem::path& referencePairDir, const std::filesystem::path& outputDir,
    std::optional<FLSwitchingSettings> overrideSettings = std::nullopt);

/// Executes pure fixed-cell Velocity-Verlet NVE MD (no Einstein springs, no COM force projection, no thermostat,
/// and no per-step file I/O) to benchmark pure force-kernel and neighbor-list throughput directly against LAMMPS NVE.
[[nodiscard]] FLPureNVEBenchmarkResult runPureNVEFixedCell(FLState& state, FLForceFieldEvaluator& evaluator,
                                                           std::size_t steps, double temperatureK, double dtFs,
                                                           std::uint64_t seed);
}  // namespace FrenkelLadd
