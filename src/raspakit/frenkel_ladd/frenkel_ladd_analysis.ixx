module;

export module frenkel_ladd_analysis;

import std;

import double3;
import json;

export namespace FrenkelLadd
{
namespace Constants
{
/// CODATA 2018 exact SI constants for analytical Einstein crystal and COM free-energy corrections (Sec. 10).
namespace SI
{
inline constexpr double kB = 1.380649e-23;                                  // J / K
inline constexpr double NA = 6.02214076e23;                                 // 1 / mol
inline constexpr double amu = 1.66053906660e-27;                            // kg
inline constexpr double hbar = 1.054571817e-34;                             // J * s
inline constexpr double kcalToKJ = 4.184;                                   // kJ / kcal
inline constexpr double joulePerCal = 4.184;                                // J / cal
inline constexpr double R_kcal = (kB * NA) / 4184.0;                        // kcal / (mol * K)
inline constexpr double angstromPerMeterSquared = 1.0e20;                   // A^2 / m^2
inline constexpr double atmA3ToKJMol = (101325.0 * 1.0e-30 * NA) / 1000.0;  // kJ/mol per (atm * A^3)
}  // namespace SI

/// Input script gas constant used exclusively to convert per-type MSD into Einstein spring constants (Sec. 6).
namespace MSD
{
inline constexpr double R_msd = 0.00198720425864083;  // kcal / (mol * K)
inline constexpr double minimumSpring = 10.0;         // kcal / (mol * A^2)
}  // namespace MSD

/// LAMMPS (stable_22Jul2025_update6) `units real` dynamics constants (Sec. 2.1).
namespace MD
{
inline constexpr double boltz = 0.0019872067;               // kcal / (mol * K)
inline constexpr double v2eRoot = 48.88821291;              // sqrt(mvv2e)
inline constexpr double mvv2e = v2eRoot * v2eRoot;          // kcal/mol per (u * (A/fs)^2)
inline constexpr double ftm2v = 1.0 / (v2eRoot * v2eRoot);  // (A/fs^2) per ((kcal/(mol*A))/u)
inline constexpr double nktv2p = 68568.415;                 // atm * A^3 per (kcal/mol)
}  // namespace MD
}  // namespace Constants

/// Exact adaptive floating-point expansion accumulator (Shewchuk, equivalent to Python math.fsum).
struct ExactAccumulator
{
  std::vector<double> partials{};

  ExactAccumulator();
  ~ExactAccumulator();

  void add(double value);
  [[nodiscard]] double total() const;
};

/// FIPS 180-4 SHA-256 helpers for input, topology, and output provenance tracking.
[[nodiscard]] std::string sha256HexBytes(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::string sha256HexString(std::string_view text);
[[nodiscard]] std::string sha256HexFile(const std::filesystem::path& path);

/// Boundary unit conversions between LAMMPS real units and RASPA3 internal units (Sec. 2.1).
[[nodiscard]] double kcalPerMolToRaspaEnergy(double energyKcalMol);
[[nodiscard]] double raspaEnergyToKcalPerMol(double raspaEnergy);
[[nodiscard]] double kcalPerMolAngstromToRaspaGradient(double forceComponentKcalMolA);
[[nodiscard]] double raspaGradientToForceKcalMolAngstrom(double raspaGradientComponent);

/// Quintic-derivative polynomial switching function `function 2`: s(t) = t^5(70 t^4 - 315 t^3 + 540 t^2 - 420 t + 126).
[[nodiscard]] double switchingSchedule(double normalizedTime);

/// Bidirectional lambda schedule at 0-based step j in [0, 2 * (eqSteps + switchSteps)] (Sec. 7.2).
[[nodiscard]] double lambdaAtStep(std::size_t step, std::size_t eqSteps, std::size_t switchSteps);

/// Spring constant formula from 3D per-type unwrapped MSD: k_a = max(10.0, 3 * R_msd * T / MSD_a).
[[nodiscard]] std::pair<double, bool> springFromMSD(double msdA2, double temperatureK);

/// Global mass-ratio COM force projection F_i^used = G_i - (m_i / M) * sum_j G_j (Sec. 7.3).
[[nodiscard]] std::vector<double3> projectForcesMassWeighted(std::span<const double3> rawForces,
                                                             std::span<const double> masses);

struct SwitchingSample
{
  double dEnergyKcalMol{};  // D = U_real - U_EC [kcal/mol-cell]
  double lambda{};          // dimensionless switching parameter
};

struct TimestampedSwitchingSample
{
  std::size_t step{};
  double dEnergyKcalMol{};
  double lambda{};
};

struct SwitchingPathIntegral
{
  double integralKcalMol{};
  std::size_t sampleCount{};
  bool hadLeadingDuplicateLambda{false};
  double firstLambda{};
  double lastLambda{};
};

/// Integrates (D, lambda) along its recorded lambda sequence without sorting or clamping.
[[nodiscard]] SwitchingPathIntegral integrateSwitchingSamples(
    std::span<const SwitchingSample> samples, bool forward,
    std::optional<std::size_t> expectedSwitchSteps = std::nullopt);

/// Streaming two-column (D, lambda) file/stream integrator.
[[nodiscard]] SwitchingPathIntegral integrateSwitchingStream(
    std::istream& input, bool forward, std::optional<std::size_t> expectedSwitchSteps = std::nullopt,
    std::string_view streamLabel = "stream");

/// Streaming three-column (step, D, lambda) integrator that also rejects missing or non-consecutive steps.
[[nodiscard]] SwitchingPathIntegral integrateTimestampedSwitchingStream(
    std::istream& input, bool forward, std::size_t expectedStartStep, std::size_t expectedSwitchSteps,
    std::string_view streamLabel = "timestamped_stream");

struct EinsteinTypeEntry
{
  std::size_t typeId{};
  std::size_t count{};
  double massU{};
  double springKcalMolA2{};
  double msdA2{};
};

struct EinsteinReferenceResult
{
  std::size_t totalAtoms{};
  std::size_t nrep{1};
  double totalMassU{};
  double massWeightedComplianceA2MolPerKcal{};  // S = sum(n_a m_a^2 / k_a) / M^2
  double minimumSpringKcalMolA2{};
  std::vector<double> omegaRadPerSec{};
  double fECTotalKcalMol{};
  double fCOMTotalKcalMol{};
  std::vector<double> endpointTargetKcalMol{};  // constrained lambda=1 per-type targets
};

/// Computes classical 3N-momentum Einstein crystal free energy and fixed-COM V/nrep correction (Sec. 10).
[[nodiscard]] EinsteinReferenceResult computeEinsteinReference(std::span<const EinsteinTypeEntry> types,
                                                               double volumeA3, double temperatureK, std::size_t nrep);

struct EndpointEquipartitionReport
{
  std::size_t sampleCount{};
  std::vector<std::size_t> typeIds{};
  std::vector<double> meanEnergyKcalMol{};
  std::vector<double> targetEnergyKcalMol{};
  std::vector<double> byTypeRatio{};
  double totalRatio{};
};

struct PairAnalysisResult
{
  std::size_t totalAtoms{};
  std::size_t nrep{1};
  double totalMassU{};
  double massWeightedComplianceA2MolPerKcal{};
  double minimumSpringKcalMolA2{};
  std::vector<double> omegaRadPerSec{};
  std::vector<double> endpointTargetKcalMol{};
  double temperatureK{};
  double externalPressureAtm{0.0};
  double volumeA3{};
  double fECTotalKcalMol{};
  double fCOMTotalKcalMol{};
  double iForwardTotalKcalMol{};
  double iReverseTotalKcalMol{};
  double wRealMinusECTotalKcalMol{};
  double qSignedTotalKcalMol{};
  double fRawKcalMolAtom{};
  double fRawKJMolAtom{};
  double fCOMKJMolAtom{};
  double fCorrectedKJMolAtom{};
  double pvKJMolAtom{0.0};
  double gCorrectedKJMolAtom{0.0};
  double absDissipationKJMolAtom{};
  std::optional<std::size_t> inputNodeCount{};
  std::optional<double> fCorrectedKJMolNode{};
  std::size_t switchSamplesForward{};
  std::size_t switchSamplesReverse{};
  std::optional<std::uint64_t> seed{};
  std::string model{};
  std::string status{"numerical_complete"};
  bool validatedF{false};
  std::map<std::string, std::string> inputSha256{};
  std::optional<EndpointEquipartitionReport> lambda1Endpoint{};
  std::optional<double> nptMeanPEKJMolAtom{};

  [[nodiscard]] nlohmann::json toJson() const;
};

struct MultiPairSummary
{
  std::size_t pairCount{};
  double meanFCorrectedKJMolAtom{};
  std::optional<double> standardErrorKJMolAtom{};  // nullopt when pairCount < 2 (Sec. 12.3)
  std::vector<double> pairValuesKJMolAtom{};
  double meanGCorrectedKJMolAtom{};
  std::optional<double> standardErrorGKJMolAtom{};
  std::vector<double> pairGValuesKJMolAtom{};
  double meanAbsDissipationKJMolAtom{0.0};
  double maxAbsDissipationKJMolAtom{0.0};
  std::vector<double> pairAbsDissipationKJMolAtom{};
  std::vector<std::uint64_t> pairSeeds{};
  bool sharesCellAndSprings{true};
  bool validatedF{false};

  [[nodiscard]] nlohmann::json toJson() const;
};

[[nodiscard]] std::vector<EinsteinTypeEntry> readForceKFile(const std::filesystem::path& path);
[[nodiscard]] double readVolumeFile(const std::filesystem::path& path);

[[nodiscard]] PairAnalysisResult analyzePairStreams(std::istream& forwardStream, std::istream& backwardStream,
                                                    std::span<const EinsteinTypeEntry> types, double volumeA3,
                                                    double temperatureK, std::size_t nrep,
                                                    std::optional<std::size_t> expectedSwitchSteps = std::nullopt,
                                                    std::optional<std::size_t> inputNodeCount = std::nullopt,
                                                    double externalPressureAtm = 0.0);

/// Re-integrates a pair directory directly from forward.dat, backward.dat, force_k.dat, volume.dat, and
/// conditions.json. Never reads numerical.json to substitute any computed quantity.
[[nodiscard]] PairAnalysisResult analyzePairDirectory(const std::filesystem::path& pairDirectory,
                                                      bool strictConditions = true,
                                                      std::optional<double> overrideTemperatureK = std::nullopt,
                                                      std::optional<std::size_t> overrideNrep = std::nullopt);

[[nodiscard]] MultiPairSummary summarizeIndependentPairs(std::span<const PairAnalysisResult> pairs,
                                                         bool sharesCellAndSprings = true);
}  // namespace FrenkelLadd
