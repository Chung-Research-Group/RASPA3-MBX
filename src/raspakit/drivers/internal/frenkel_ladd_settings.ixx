module;

export module frenkel_ladd_settings;

import std;

export struct FrenkelLaddDriverSettings
{
  enum class Mode : std::uint8_t
  {
    Disabled = 0,
    Replay = 1,
    SinglePoint = 2,
    FixedCellFromReference = 3,
    FullPipeline = 4,
    BenchmarkNVE = 5
  };

  Mode mode{Mode::Disabled};
  std::filesystem::path pairDirectory{};
  std::vector<std::filesystem::path> pairDirectories{};
  std::filesystem::path cifFile{};
  std::filesystem::path dataFile{};
  std::filesystem::path dumpFile{};
  std::filesystem::path stylesFile{};
  std::filesystem::path coefficientsFile{};
  std::filesystem::path forceFieldOverrideFile{};
  std::string forceFieldName{"UFF4MOF"};
  std::string forceFieldOverridesJson{};
  std::optional<double> cutoffOverrideA{};
  std::optional<bool> geometricMixingOverride{};
  std::optional<bool> shiftPotentialOverride{};
  std::optional<std::string> coulombStyleOverride{};
  std::optional<double> coulombCutoffOverrideA{};
  std::optional<double> coulombAlphaOverride{};
  std::optional<double> dielectricOverride{};
  std::optional<std::array<double, 3>> specialLJOverride{};
  std::optional<std::array<double, 3>> specialCoulombOverride{};
  std::filesystem::path referencePairDirectory{};
  std::filesystem::path outputDirectory{"frenkel_ladd_output"};

  double temperatureK{300.0};
  bool temperatureExplicitlySet{false};
  double externalPressureAtm{0.0};
  bool externalPressureExplicitlySet{false};
  double dtFs{1.0};
  double tauThermostatFs{100.0};
  double tauBarostatFs{1000.0};
  double nptPsEach{100.0};
  double msdPsEach{50.0};
  double endpointEqPs{30.0};
  double switchPsEach{400.0};
  std::size_t benchmarkSteps{1200};
  std::uint64_t seed{29511404};
  std::size_t numIndependentPairs{1};
  std::vector<std::uint64_t> seeds{};
  bool independentThermalPreparation{false};
  std::size_t minimumAtoms{5000};
  double minimumHeightA{25.0};
  double maxAspectRatio{2.0};
  int maxReplicationFactor{16};
  std::optional<std::array<int, 3>> supercellFactors{};
  std::optional<std::size_t> nrepOverride{};
  bool strictReplay{true};
  bool runZeroKelvinRelaxation{true};
  bool runExplicitReplication{true};
  bool runPostSwitchQuench{true};
  std::size_t numThreads{1};
  bool threadsExplicitlySet{false};
  bool useGPU{false};
  bool deviceExplicitlySet{false};
  std::uint8_t thermostatKind{1};     // 0 = GlobalCSVR, 1 = ProjectedLangevin
  std::uint8_t msdThermostatKind{0};  // 0 = GlobalCSVR, 1 = ProjectedLangevin
  bool matchMsdThermostat{false};
  std::uint8_t barostatMode{0};   // 0 = Triclinic, 1 = Anisotropic, 2 = Isotropic, 3 = FixedCell
  std::uint8_t optimizerKind{0};  // 0 = FIRE (LAMMPS default), 1 = LBFGS
  bool modelExplicitlySet{false};
  std::string model{"R2-P-v1-langevin-comproj"};
};
