module;

export module frenkel_ladd_forcefield;

import std;

import double3;
import double3x3;
import int3;
import json;
import simulationbox;

export namespace FrenkelLadd
{
/// Restricted lower-triangular row-vector triclinic cell H = [[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]] (Sec. 2.2).
/// At the boundary with RASPA3's column-vector SimulationBox, `toSimulationBox()` transposes H into column vectors.
struct FLCell
{
  double3 origin{0.0, 0.0, 0.0};
  double lx{0.0};
  double ly{0.0};
  double lz{0.0};
  double xy{0.0};
  double xz{0.0};
  double yz{0.0};

  FLCell();
  FLCell(double3 origin, double lx, double ly, double lz, double xy = 0.0, double xz = 0.0, double yz = 0.0);
  ~FLCell();

  [[nodiscard]] static FLCell fromLammpsBounds(double xlo, double xhi, double ylo, double yhi, double zlo, double zhi,
                                               double xy = 0.0, double xz = 0.0, double yz = 0.0);
  [[nodiscard]] static FLCell fromLammpsDumpBoundingBox(double xloBound, double xhiBound, double yloBound,
                                                        double yhiBound, double zloBound, double zhiBound, double xy,
                                                        double xz, double yz);
  [[nodiscard]] static FLCell fromSimulationBox(const SimulationBox& box, double3 origin = double3(0.0, 0.0, 0.0));

  [[nodiscard]] SimulationBox toSimulationBox() const;
  [[nodiscard]] double volume() const;
  [[nodiscard]] double3 vectorLengths() const;
  [[nodiscard]] double3 perpendicularHeights() const;
  [[nodiscard]] double minimumPerpendicularHeight() const;
  [[nodiscard]] double aspectRatio() const;

  [[nodiscard]] double3 rowMultiply(const double3& s) const;
  [[nodiscard]] double3 rowMultiplyInt(const int3& shift) const;
  [[nodiscard]] double3 toFractional(const double3& cartesian) const;
  [[nodiscard]] double3 toCartesian(const double3& fractional) const;
  [[nodiscard]] double3 unwrapPosition(const double3& wrappedPosition, const int3& image) const;

  /// Wraps a Cartesian position into [0, 1)^3 relative to `origin` and updates its periodic image flags continuously.
  void wrapPositionAndUpdateImage(double3& position, int3& image) const;
};

struct FLAtomRecord
{
  std::size_t id{};        // immutable 1-based LAMMPS atom ID (1..N)
  std::size_t molecule{};  // LAMMPS molecule ID (subnetwork tag, may be >= 1)
  std::size_t type{};      // 1-based LAMMPS atom type
  double charge{0.0};
  double3 position{};
  int3 image{0, 0, 0};
  double3 velocity{0.0, 0.0, 0.0};  // Angstrom / fs when loaded
};

struct FLBondedRecord
{
  std::size_t id{};
  std::size_t type{};
  std::vector<std::size_t> atomIds{};  // ordered 1-based immutable atom IDs
};

struct FLLammpsDataFile
{
  std::string headerComment{};
  std::size_t atomTypes{};
  std::size_t bondTypes{};
  std::size_t angleTypes{};
  std::size_t dihedralTypes{};
  std::size_t improperTypes{};
  FLCell cell{};
  std::map<std::size_t, double> masses{};
  std::map<std::size_t, std::string> typeLabels{};
  std::vector<FLAtomRecord> atoms{};  // stored in whatever order given; lookup by ID is always explicit
  bool hasVelocities{false};
  std::vector<FLBondedRecord> bonds{};
  std::vector<FLBondedRecord> angles{};
  std::vector<FLBondedRecord> dihedrals{};
  std::vector<FLBondedRecord> impropers{};
};

struct FLDumpFrame
{
  std::size_t timestep{0};
  FLCell cell{};
  bool hasCoordinates{false};
  bool hasImages{false};
  bool hasForces{false};
  std::vector<std::size_t> ids{};
  std::vector<std::size_t> types{};
  std::vector<double3> positions{};
  std::vector<int3> images{};
  std::vector<double3> forces{};
};

enum class FLBondStyle : std::uint8_t
{
  Harmonic = 0,  // E = K * (r - r0)^2
  Morse = 1,     // E = D0 * [1 - exp(-alpha * (r - r0))]^2
  Quartic = 2    // E = K2 * (r - r0)^2 + K3 * (r - r0)^3 + K4 * (r - r0)^4
};

enum class FLAngleStyle : std::uint8_t
{
  CosinePeriodic = 0,
  Fourier = 1,
  HarmonicTheta = 2  // E = K * (theta - theta0_rad)^2
};

enum class FLDihedralStyle : std::uint8_t
{
  Harmonic = 0,  // E = K * [1 + d * cos(n * phi)]
  Opls = 1       // E = 0.5*K1*(1+cos phi) + 0.5*K2*(1-cos 2phi) + 0.5*K3*(1+cos 3phi) + 0.5*K4*(1-cos 4phi)
};

enum class FLImproperStyle : std::uint8_t
{
  Fourier = 0,       // E = K * [C0 + C1 * s + C2 * (2 * s^2 - 1)]
  HarmonicAngle = 1  // E = K * (asin(c) - chi0_rad)^2
};

struct FLBondCoeff
{
  double kKcalMolA2{};  // Harmonic: K, Morse: D0 [kcal/mol], Quartic: K2 [kcal/(mol*A^2)]
  double r0A{};
  FLBondStyle style{FLBondStyle::Harmonic};
  double param3{0.0};  // Morse: alpha [1/A], Quartic: K3 [kcal/(mol*A^3)]
  double param4{0.0};  // Quartic: K4 [kcal/(mol*A^4)]
};

struct FLAngleCoeff
{
  FLAngleStyle style{FLAngleStyle::CosinePeriodic};
  // CosinePeriodic: E = (2 * c0 / n^2) * [1 - b * (-1)^n * cos(n * theta)]
  // Fourier:        E = k * [c0 + c1 * cos(theta) + c2 * cos(2 * theta)]
  // HarmonicTheta:  E = k * (theta - theta0_rad)^2  (kOrC = k [kcal/(mol*rad^2)], c0OrB = theta0_rad [rad])
  double kOrC{};
  double c0OrB{};
  double c1{};
  double c2{};
  int periodicityN{1};

  [[nodiscard]] static constexpr FLAngleCoeff makeCosineSquared(double kKcalMol, double cosTheta0) noexcept
  {
    return FLAngleCoeff{FLAngleStyle::Fourier, kKcalMol, 0.5 + cosTheta0 * cosTheta0, -2.0 * cosTheta0, 0.5, 1};
  }

  [[nodiscard]] static constexpr FLAngleCoeff makeHarmonicTheta(double kKcalMolRad2, double theta0Rad) noexcept
  {
    return FLAngleCoeff{FLAngleStyle::HarmonicTheta, kKcalMolRad2, theta0Rad, 0.0, 0.0, 1};
  }
};

struct FLDihedralCoeff
{
  double kKcalMol{};  // Harmonic: K, Opls: K1 [kcal/mol]
  int signD{1};
  int periodicityN{1};
  FLDihedralStyle style{FLDihedralStyle::Harmonic};
  double k2KcalMol{0.0};
  double k3KcalMol{0.0};
  double k4KcalMol{0.0};

  [[nodiscard]] static constexpr FLDihedralCoeff makeOpls(double k1, double k2, double k3, double k4) noexcept
  {
    return FLDihedralCoeff{k1, 1, 1, FLDihedralStyle::Opls, k2, k3, k4};
  }
};

struct FLImproperCoeff
{
  double kKcalMol{};  // Fourier: K, HarmonicAngle: K [kcal/(mol*rad^2)]
  double c0{};        // Fourier: C0, HarmonicAngle: chi0_rad [rad]
  double c1{};
  double c2{};
  int allFlag{0};
  FLImproperStyle style{FLImproperStyle::Fourier};

  [[nodiscard]] static constexpr FLImproperCoeff makeUmbrellaSin(double kKcalMolVal, double s0) noexcept
  {
    return FLImproperCoeff{kKcalMolVal, 0.5 + s0 * s0, -2.0 * s0, 0.5, 0, FLImproperStyle::Fourier};
  }

  [[nodiscard]] static constexpr FLImproperCoeff makeHarmonicAngle(double kKcalMolRad2, double chi0Rad = 0.0) noexcept
  {
    return FLImproperCoeff{kKcalMolRad2, chi0Rad, 0.0, 0.0, 0, FLImproperStyle::HarmonicAngle};
  }
};

enum class FLCoulombStyle : std::uint8_t
{
  None = 0,
  Cut = 1,  // E = w_c * C * q_i * q_j * (1/r - shift/r_c)
  Dsf = 2,  // Fennell-Gezelter damped shifted force (LAMMPS lj/cut/coul/dsf)
  Wolf = 3  // Conservative shifted-potential Wolf (erfc(alpha*r)/r - erfc(alpha*r_c)/r_c)
};

struct FLPairSelfCoeff
{
  double epsilonKcalMol{};
  double sigmaA{};
};

struct FLForceFieldParameters
{
  double cutoffA{12.5};
  bool geometricMixing{true};
  bool shiftPotential{true};
  bool tailCorrection{false};
  FLCoulombStyle coulombStyle{FLCoulombStyle::None};
  double coulombCutoffA{0.0};  // 0.0 => defaults to cutoffA
  double coulombAlpha{0.20};   // [1/A] damping parameter for Dsf / Wolf
  double dielectric{1.0};
  std::array<double, 3> specialLJ{0.0, 0.0, 1.0};
  std::array<double, 3> specialCoulomb{0.0, 0.0, 1.0};
  std::map<std::size_t, double> masses{};
  std::map<std::size_t, FLPairSelfCoeff> pairSelf{};
  std::map<std::pair<std::size_t, std::size_t>, FLPairSelfCoeff> pairCross{};
  std::map<std::size_t, FLBondCoeff> bonds{};
  std::map<std::size_t, FLAngleCoeff> angles{};
  std::map<std::size_t, FLDihedralCoeff> dihedrals{};
  std::map<std::size_t, FLImproperCoeff> impropers{};
};

[[nodiscard]] FLLammpsDataFile readLammpsDataFile(const std::filesystem::path& dataPath);
[[nodiscard]] FLForceFieldParameters readLammpsForceFieldFiles(const std::filesystem::path& stylesPath,
                                                               const std::filesystem::path& coefficientsPath);
void writeLammpsForceFieldFiles(const std::filesystem::path& stylesPath, const std::filesystem::path& coefficientsPath,
                                const FLForceFieldParameters& ff);
[[nodiscard]] FLDumpFrame readLammpsDumpFrame(const std::filesystem::path& dumpPath);

void writeLammpsDataFile(const std::filesystem::path& path, const FLLammpsDataFile& data,
                         std::string_view commentOverride = {});
void writeLammpsPositionDump(const std::filesystem::path& path, std::size_t timestep, const FLCell& cell,
                             std::span<const FLAtomRecord> atoms);
void writeLammpsForceDump(const std::filesystem::path& path, std::size_t timestep, const FLCell& cell,
                          std::span<const FLAtomRecord> atoms, std::span<const double3> forcesBySlot);

/// Applies full-precision coordinates, cell, and periodic image flags from a LAMMPS dump onto a parsed data structure.
void applyDumpCoordinatesAndImages(FLLammpsDataFile& data, const FLDumpFrame& dump);

struct FLEnergyComponents
{
  double ebond{0.0};
  double eangle{0.0};
  double edihed{0.0};
  double eimp{0.0};
  double evdwl{0.0};
  double ecoul{0.0};
  double etail{0.0};
  double pe{0.0};

  [[nodiscard]] nlohmann::json toJson() const;
};

struct FLEvaluationResult
{
  FLEnergyComponents energy{};
  std::vector<double3> forcesBySlot{};  // kcal / (mol * A), same slot order as FLState::atoms
  double3x3 virialKcalMol{};            // atomic configurational virial tensor [kcal/mol]
  std::array<double, 6> pressureAtm{};  // {Pxx, Pyy, Pzz, Pxy, Pxz, Pyz} [atm] at T = 0 (configurational)
  double scalarPressureAtm{0.0};        // (Pxx + Pyy + Pzz) / 3 [atm]
};

struct FLResolvedBondTerm
{
  std::size_t coeffType{};
  std::array<std::size_t, 2> slots{};
  int3 unwrappedOffsetJFromI{};  // r_ij = (r_j^u - r_i^u) + offset * H
};

struct FLResolvedAngleTerm
{
  std::size_t coeffType{};
  std::array<std::size_t, 3> slots{};  // (i, j_center, k)
  std::array<int3, 3> unwrappedOffsets{};
};

struct FLResolvedQuadTerm
{
  std::size_t coeffType{};
  std::array<std::size_t, 4> slots{};
  std::array<int3, 4> unwrappedOffsets{};
};

struct FLSpecialPairTerm
{
  std::size_t slotA{};
  std::size_t slotB{};
  int3 unwrappedOffsetBFromA{};
  double scaleLJ{0.0};
  double scaleCoul{0.0};
};

struct FLNeighborPair
{
  std::size_t slotI{};
  std::size_t slotJ{};
  int3 unwrappedShiftJ{};  // r_ij = (r_j^u - r_i^u) + unwrappedShiftJ * H
};

struct FLLJPairPrecomp
{
  double lj1{0.0};     // 48 * eps * sigma^12
  double lj2{0.0};     // 24 * eps * sigma^6
  double lj3{0.0};     //  4 * eps * sigma^12
  double lj4{0.0};     //  4 * eps * sigma^6
  double offset{0.0};  // shifted cutoff energy offset at r_c
};

struct FLShiftedNeighbor
{
  std::uint32_t slotJ{};
  std::uint32_t shiftIdx{};
};

/// Dynamic state indexed by slot 0..N-1, with immutable atom ID -> slot lookup table.
struct FLState
{
  FLCell cell{};
  std::vector<FLAtomRecord> atoms{};
  std::vector<double> massesBySlot{};
  std::vector<std::size_t> idToSlot{};  // 1-based atomId -> slot index (size N + 1)
  double totalMassU{0.0};

  [[nodiscard]] std::size_t slotForAtomId(std::size_t atomId) const;
  [[nodiscard]] double3 unwrappedPositionBySlot(std::size_t slot) const;
  [[nodiscard]] double3 unwrappedPositionById(std::size_t atomId) const;
  [[nodiscard]] double3 computeUnwrappedCOM() const;
  void wrapAllPositions();
};

/// General triclinic periodic-graph LAMMPS R2-P force-field evaluator with CSR Verlet neighbor list and worker pool.
struct FLForceFieldEvaluator
{
  FLForceFieldParameters params{};
  std::size_t atomCount{0};
  std::size_t maxAtomType{0};
  double neighborSkinA{2.0};
  std::size_t threadCount{1};

  std::vector<double> mixedEpsilon{};  // [(typeA) * (maxType + 1) + typeB]
  std::vector<double> mixedSigma{};
  std::vector<FLLJPairPrecomp> ljPrecompTable{};
  std::vector<std::uint16_t> typeBySlot{};
  std::vector<double> chargeBySlot{};

  bool hasActiveCoulomb{false};
  double ljCutoffA{12.5};
  double coulCutoffA{0.0};
  double maxCutoffA{12.5};
  double qqrd2eEff{332.06371};
  double coulAlpha{0.20};
  double coulShiftA{0.0};  // force-shift constant A_c [1/A^2] (Dsf > 0, Wolf/Cut == 0)
  double coulShiftB{0.0};  // potential-shift constant B_c [1/A]
  double selfCoulombEnergyKcalMol{0.0};

  std::vector<FLBondCoeff> bondCoeffsFlat{};
  std::vector<FLAngleCoeff> angleCoeffsFlat{};
  std::vector<FLDihedralCoeff> dihedralCoeffsFlat{};
  std::vector<FLImproperCoeff> improperCoeffsFlat{};

  std::vector<FLResolvedBondTerm> bonds{};
  std::vector<FLResolvedAngleTerm> angles{};
  std::vector<FLResolvedQuadTerm> dihedrals{};
  std::vector<FLResolvedQuadTerm> impropers{};
  std::vector<FLSpecialPairTerm> specialPairs{};

  // Sorted list of excluded (1-2 and 1-3) covalently connected pairs: (slotMin, slotMax, offsetMaxFromMin)
  struct ExcludedPairKey
  {
    std::size_t slotA{};
    std::size_t slotB{};
    int ox{};
    int oy{};
    int oz{};
    auto operator<=>(const ExcludedPairKey&) const = default;
  };
  struct ExcludedTarget
  {
    std::uint32_t slotB{};
    int ox{};
    int oy{};
    int oz{};
  };
  std::vector<ExcludedPairKey> excluded12And13{};
  std::vector<std::vector<ExcludedTarget>> excludedByMinSlot{};

  // Cached 2-stream CSR Verlet neighbor list (unwrapped-offset representation: invariant across PBC wraps)
  bool neighborListValid{false};
  FLCell buildCell{};
  int3 buildMaxAbsUnwrappedShift{1, 1, 1};
  std::vector<double> buildRx{};
  std::vector<double> buildRy{};
  std::vector<double> buildRz{};
  std::vector<std::uint32_t> centralRowOffsets{};
  std::vector<std::uint32_t> centralTargets{};
  std::vector<std::uint32_t> shiftedRowOffsets{};
  std::vector<FLShiftedNeighbor> shiftedTargets{};
  std::vector<int3> uniqueShifts{};
  std::vector<FLNeighborPair> neighborPairs{};  // retained empty unless inspected; total pairs = central + shifted
  std::size_t totalNeighborPairs{0};
  std::size_t neighborListRebuilds{0};

  // Persistent SoA evaluation scratch buffers and optional multi-threaded worker team
  struct ThreadScratch
  {
    std::vector<double> fx{};
    std::vector<double> fy{};
    std::vector<double> fz{};
    double ebond{0.0};
    double eangle{0.0};
    double edihed{0.0};
    double eimp{0.0};
    double evdwl{0.0};
    double ecoul{0.0};
    double3x3 virial{};
  };
  struct FLDeviceBackend
  {
    virtual ~FLDeviceBackend() = default;
    virtual void invalidateNeighborList() = 0;
    virtual void evaluateInto(const FLState& state, FLEvaluationResult& out, bool computeVirial) = 0;
  };

  using ParallelRangeFn = void (*)(std::size_t begin, std::size_t end, std::size_t tid, void* ctx);

  struct WorkerPool;
  struct ClusterWorkspace;

  std::vector<double> evalRx{};
  std::vector<double> evalRy{};
  std::vector<double> evalRz{};
  std::vector<double> evalShiftX{};
  std::vector<double> evalShiftY{};
  std::vector<double> evalShiftZ{};
  std::vector<ThreadScratch> threadScratch{};
  FLCell activeEvalCell{};
  std::vector<double3>* activeOutForces{nullptr};
  std::atomic<int> evalErrorCode{0};
  std::unique_ptr<WorkerPool> workerPool{};
  std::unique_ptr<ClusterWorkspace> clusterWorkspace{};
  std::unique_ptr<FLDeviceBackend> deviceBackend{};

  FLForceFieldEvaluator();
  FLForceFieldEvaluator(const FLLammpsDataFile& data, const FLForceFieldParameters& parameters, double skinA = 2.0,
                        std::size_t numThreads = 1);
  FLForceFieldEvaluator(const FLForceFieldEvaluator&) = delete;
  FLForceFieldEvaluator& operator=(const FLForceFieldEvaluator&) = delete;
  FLForceFieldEvaluator(FLForceFieldEvaluator&&) = delete;
  FLForceFieldEvaluator& operator=(FLForceFieldEvaluator&&) = delete;
  ~FLForceFieldEvaluator();

  [[nodiscard]] static FLState makeInitialState(const FLLammpsDataFile& data, const FLForceFieldParameters& parameters);

  [[nodiscard]] bool hasAvx2Support() const noexcept;
  void parallelFor(std::size_t count, std::size_t grainSize, ParallelRangeFn fn, void* ctx);

  void invalidateNeighborList();
  void ensureNeighborList(const FLState& state);
  void evaluateInto(const FLState& state, FLEvaluationResult& out, bool computeVirial = true,
                    bool computeEnergy = true);
  void evaluatePreUnwrappedInto(const FLCell& cell, FLEvaluationResult& out, bool computeVirial = false,
                                bool computeEnergy = true);
  [[nodiscard]] FLEvaluationResult evaluate(const FLState& state, bool computeVirial = true);

 private:
  [[nodiscard]] bool checkCanReuseNeighborList(const FLCell& cell, double& outMaxAllowedDispSq) const noexcept;
  void unwrapStateIntoEvalR(const FLState& state);
  void rebuildNeighborListFromEvalR(const FLCell& cell);
  void evaluateCore(const FLState* stateOpt, const FLCell& cell, FLEvaluationResult& out, bool computeVirial,
                    bool computeEnergy);
  void executeBondedTask(std::size_t taskIdx, std::size_t tid, bool computeVirial, bool computeEnergy);
  void executeFallbackNonbondedRange(std::size_t atomBegin, std::size_t atomEnd, std::size_t tid, bool computeVirial,
                                     bool computeEnergy);
  void executeWorkerEvaluate(std::size_t tid);
};
}  // namespace FrenkelLadd
