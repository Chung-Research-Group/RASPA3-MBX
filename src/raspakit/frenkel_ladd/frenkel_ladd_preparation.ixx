module;

export module frenkel_ladd_preparation;

import std;

import double3;
import frenkel_ladd_analysis;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import int3;
import json;

export namespace FrenkelLadd
{
struct FLReplicationPlan
{
  int3 factors{1, 1, 1};
  std::size_t nrep{1};
  std::size_t sourceAtomCount{0};
  std::size_t expectedAtomCount{0};
  FLCell supercell{};
  double volumeA3{0.0};
  double3 vectorLengthsA{};
  double3 perpendicularHeightsA{};
  double minimumHeightA{0.0};
  double aspectRatio{1.0};

  [[nodiscard]] nlohmann::json toJson() const;
};

/// Selects supercell integer replication factors (1..maxFactor)^3 satisfying N >= minAtoms, minHeight >= minHeightA,
/// aspect <= maxAspect ordered lexicographically by (nrep, aspectRatio, nx + ny + nz, nx, ny, nz) (Sec. 4.2).
[[nodiscard]] FLReplicationPlan chooseSupercellReplicas(const FLCell& cell, std::size_t sourceAtomCount,
                                                        std::size_t minimumAtoms = 5000, double minimumHeightA = 25.0,
                                                        double maxAspectRatio = 2.0, int maxFactor = 16);

/// Builds a replication plan directly from explicit integer factors (nx, ny, nz >= 1).
[[nodiscard]] FLReplicationPlan makeExplicitSupercellPlan(const FLCell& cell, std::size_t sourceAtomCount,
                                                          const int3& factors);

struct FLReplicationEquivalence
{
  FLLammpsDataFile replicatedData{};
  FLReplicationPlan plan{};
  double dEnergyKJMolAtom{0.0};
  double maxForceDiffKcalMolA{0.0};
  double volumeDiffPerReplicaA3{0.0};
  std::vector<EinsteinTypeEntry> typeCountsAndMasses{};
  bool passedEquivalence{false};

  [[nodiscard]] nlohmann::json toJson() const;
};

/// Explicitly replicates a periodic crystal graph preserving every original bond/angle/dihedral/improper term
/// and verifies single-point energy, force, and volume equivalence against the un-replicated cell (Sec. 4.3).
[[nodiscard]] FLReplicationEquivalence replicatePeriodicGraphExplicit(
    const FLLammpsDataFile& sourceData, const FLForceFieldParameters& ffParams, const int3& factors,
    const std::optional<std::filesystem::path>& outputDir = std::nullopt, std::size_t numThreads = 1,
    bool useGPU = false);

struct FLZeroKelvinRelaxationSummary
{
  FLLammpsDataFile minimumData{};
  double u0CellKcalMol{0.0};
  double u0KJMolAtom{0.0};
  double volumeA3{0.0};
  double minimumHeightA{0.0};
  double maxAtomForceKcalMolA{0.0};
  double maxAbsStressAtm{0.0};
  double wallSeconds{0.0};
  bool extraRefinementTriggered{false};
  bool extraRefinementRetained{false};
  bool staticResidualCheck{false};
  std::size_t alternatingCyclesExecuted{0};
  std::string minimumSha256{};

  [[nodiscard]] nlohmann::json toJson() const;
};

/// Performs 0 K relaxation: fixed-cell quench -> alternating fixed-cell optimizer and triclinic box/relax CG ->
/// residual refinement gate (Sec. 4.1). Explicitly records in metadata that line-search internals are RASPA3 native.
[[nodiscard]] FLZeroKelvinRelaxationSummary relaxZeroKelvinStructureAndCell(
    const FLLammpsDataFile& startData, const FLForceFieldParameters& ffParams,
    const std::optional<std::filesystem::path>& outputDir = std::nullopt, std::size_t maxAlternatingCycles = 10,
    std::size_t maxRefinementCycles = 32, std::size_t numThreads = 1, bool useGPU = false,
    FLOptimizerKind fixedCellOptimizer = FLOptimizerKind::FIRE);

struct FLThermalPreparationSettings
{
  double temperatureK{300.0};
  double externalPressureAtm{0.0};
  double dtFs{1.0};
  double tauThermostatFs{100.0};
  double tauBarostatFs{1000.0};
  std::size_t nptEquilibrationSteps{100000};
  std::size_t nptAveragingSteps{100000};
  std::size_t msdEquilibrationSteps{50000};
  std::size_t msdAveragingSteps{50000};
  std::size_t sampleIntervalSteps{10};
  std::size_t nptBlockSteps{1000};
  std::uint64_t seed{29511404};
  std::size_t nrep{1};
  std::size_t numThreads{1};
  bool useGPU{false};
  FLOptimizerKind optimizer{FLOptimizerKind::FIRE};
  FLBarostatMode barostatMode{FLBarostatMode::Triclinic};
  FLThermostatKind msdThermostat{FLThermostatKind::GlobalCSVR};
};

struct FLThermalPreparationOutput
{
  FLCell meanCell{};
  double meanCellDeterminantVolumeA3{0.0};  // V = det(<H>) written to volume.dat (Sec. 5.2)
  double meanNptVolumeA3{0.0};              // <det(H)> during 2nd NPT segment
  double meanNptPEKJMolAtom{0.0};
  double meanNptTemperatureK{0.0};
  double externalPressureAtm{0.0};
  FLBarostatMode barostatMode{FLBarostatMode::Triclinic};
  FLThermostatKind msdThermostat{FLThermostatKind::GlobalCSVR};
  double nptWallSeconds{0.0};
  double quenchWallSeconds{0.0};
  double msdWallSeconds{0.0};
  FLMinimizationSummary meanCellFireSummary{};
  std::vector<EinsteinTypeEntry> springsFromMSD{};
  std::vector<bool> springFloorApplied{};
  double anchorRestoreMaxAbsDiffA{0.0};
  FLLammpsDataFile switchingReferenceData{};
  FLState anchoredSwitchingState{};
  FLEinsteinAnchor einsteinAnchor{};

  [[nodiscard]] nlohmann::json toJson() const;
};

/// Executes triclinic NPH + global CSVR cell equilibration & averaging, remaps into <H>, re-minimizes via fixed-cell
/// FIRE, runs type-specific 3D unwrapped MSD, and restores the exact minimized anchor before spring definition (Sec.
/// 5-6).
[[nodiscard]] FLThermalPreparationOutput prepareThermalCellAndSprings(
    const FLLammpsDataFile& replicatedData, const FLForceFieldParameters& ffParams,
    const FLThermalPreparationSettings& settings, const std::optional<std::filesystem::path>& outputDir = std::nullopt);

struct FLContactDiagnostics
{
  std::size_t metalCoordinationNotFive{0};
  std::size_t unusualMetalCoordination{0};
  std::optional<double> minHydrogenAnyA{};
  double minHeavyHeavyA{0.0};
  std::optional<double> minMetalCarbonA{};
  std::optional<double> minUnbondedMetalCarbonA{};
  std::optional<double> minNonbondedA{};
  std::size_t missingTrimerCarboxylate{0};
  double maxBondLengthA{0.0};
  double maxBondStretchRatio{0.0};
  std::size_t brokenBonds{0};
  std::size_t metalPairsLost{0};
  std::size_t metalPairsGained{0};
  bool contactFlag{false};

  [[nodiscard]] nlohmann::json toJson() const;
};

/// Real-space and topology-aware structural sanity screen for general periodic MOFs (backward-compatible with Sec.
/// 12.1 `contact99.py`).
[[nodiscard]] FLContactDiagnostics assessStructureContacts(const FLLammpsDataFile& data,
                                                           std::span<const std::string> siteTypeNames = {});

/// Computes minimum-image Cartesian RMSD [A] and maximum single-atom displacement [A] between two structures sharing
/// immutable atom IDs 1..N (after removing uniform fractional COM drift).
[[nodiscard]] std::pair<double, double> computeMinimumImageRmsdAndMaxDisp(const FLLammpsDataFile& referenceData,
                                                                          const FLLammpsDataFile& targetData);
}  // namespace FrenkelLadd
