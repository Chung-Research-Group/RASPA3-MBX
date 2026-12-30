module;

module frenkel_ladd_driver;

import std;

import finite_value;
import frenkel_ladd_analysis;
import frenkel_ladd_cif;
import frenkel_ladd_cuda;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import frenkel_ladd_preparation;
import frenkel_ladd_settings;
import input_reader;
import int3;
import json;
import stringutils;

namespace
{
std::filesystem::path resolveRelativePath(const std::filesystem::path& baseDir, const std::string& raw)
{
  const std::filesystem::path p(raw);
  if (p.is_absolute() || baseDir.empty()) return p;
  return (baseDir / p).lexically_normal();
}

bool hasCifExtension(const std::filesystem::path& p)
{
  if (p.empty()) return false;
  std::string ext = p.extension().string();
  for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return ext == ".cif";
}

/// The options of the 'FrenkelLadd' block, in the spelling that parseSettingsJson reads.
// clang-format off
constexpr std::string_view knownOptions[] = {
    "Barostat", "BarostatMode", "BarostatTauFs", "CIFFile", "CoefficientsFile", "CoulombAlpha", "CoulombCutoff",
    "CoulombCutoffA", "CoulombStyle", "Cutoff", "CutoffA", "DataFile", "Device", "Dielectric", "DumpFile",
    "EndpointEquilibrationPs", "ExternalPressureAtm", "FitFile", "ForceField", "ForceFieldFile",
    "ForceFieldOverrides", "ForceFieldOverridesFile", "FrameworkFile", "IndependentPairs",
    "IndependentThermalPreparation", "MSDDurationPsEach", "MaxAspectRatio", "MaxReplicationFactor", "MinimumAtoms",
    "MinimumHeightA", "MinimumPerpendicularHeightA", "MixingRule", "Mode", "Model", "MsdThermostat",
    "NPTDurationPsEach", "Nrep", "NumIndependentPairs", "NumPairs", "NumberOfThreads", "Optimizer", "OutputDirectory",
    "PairDirectories", "PairDirectory", "PressureAtm", "PressureBar", "PressureMPa", "ReferencePairDirectory",
    "RunExplicitReplication", "RunPostSwitchQuench", "RunZeroKelvinRelaxation", "Seed", "Seeds", "ShiftPotential",
    "SpecialBonds", "SpecialBondsCoul", "SpecialBondsCoulomb", "SpecialBondsLJ", "Steps", "StrictReplay",
    "StylesFile", "SupercellFactors", "SwitchDurationPsEach", "Temperature", "Thermostat", "ThermostatTauFs",
    "Threads", "TimeStepFs", "UseGPU"};
// clang-format on

/// Returns the block with every option in the spelling of 'knownOptions'. Option names are matched without regard
/// to case, as everywhere in the RASPA3 input, and an option that is not known is refused: a misspelled
/// 'Temperature' or 'SwitchDurationPsEach' was ignored, and the run was made with the default.
nlohmann::json withCanonicalOptionNames(const nlohmann::json& block)
{
  nlohmann::json canonical = nlohmann::json::object();
  for (const auto& [key, value] : block.items())
  {
    const auto known = std::ranges::find_if(
        knownOptions, [&](std::string_view name) { return caseInSensStringCompare(std::string(name), key); });
    if (known == std::ranges::end(knownOptions))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: unknown option '{}'", key));
    }
    const std::string name(*known);
    if (canonical.contains(name))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: option '{}' is given more than once", name));
    }
    canonical[name] = value;
  }
  return canonical;
}

/// Refuses a directory that holds the records of a switching run, before anything is run or written there.
void requireNoSwitchingRecords(const std::filesystem::path& directory)
{
  for (const char* name : {"forward.dat", "backward.dat", "numerical.json"})
  {
    if (std::filesystem::exists(directory / name))
    {
      throw std::runtime_error(std::format(
          "[FrenkelLadd]: '{}' already holds the switching records of a run ('{}'); nothing was run or written. "
          "Choose another 'OutputDirectory'",
          directory.string(), name));
    }
  }
}

FrenkelLadd::FLCoulombStyle parseCoulombStyleName(std::string_view raw)
{
  if (caseInSensStringCompare(std::string(raw), "none") || caseInSensStringCompare(std::string(raw), "off"))
  {
    return FrenkelLadd::FLCoulombStyle::None;
  }
  if (caseInSensStringCompare(std::string(raw), "cut") || caseInSensStringCompare(std::string(raw), "coul/cut"))
  {
    return FrenkelLadd::FLCoulombStyle::Cut;
  }
  if (caseInSensStringCompare(std::string(raw), "dsf") || caseInSensStringCompare(std::string(raw), "coul/dsf"))
  {
    return FrenkelLadd::FLCoulombStyle::Dsf;
  }
  if (caseInSensStringCompare(std::string(raw), "wolf") || caseInSensStringCompare(std::string(raw), "coul/wolf"))
  {
    return FrenkelLadd::FLCoulombStyle::Wolf;
  }
  throw std::invalid_argument(
      std::format("[FrenkelLadd]: unknown CoulombStyle '{}' (expected none, cut, dsf, or wolf)", raw));
}

void applyTopLevelForceFieldOverrides(FrenkelLadd::FLForceFieldParameters& ff,
                                      const FrenkelLaddDriverSettings& settings)
{
  if (settings.cutoffOverrideA.has_value()) ff.cutoffA = *settings.cutoffOverrideA;
  if (settings.geometricMixingOverride.has_value()) ff.geometricMixing = *settings.geometricMixingOverride;
  if (settings.shiftPotentialOverride.has_value()) ff.shiftPotential = *settings.shiftPotentialOverride;
  if (settings.coulombStyleOverride.has_value())
  {
    ff.coulombStyle = parseCoulombStyleName(*settings.coulombStyleOverride);
  }
  if (settings.coulombCutoffOverrideA.has_value()) ff.coulombCutoffA = *settings.coulombCutoffOverrideA;
  if (settings.coulombAlphaOverride.has_value()) ff.coulombAlpha = *settings.coulombAlphaOverride;
  if (settings.dielectricOverride.has_value()) ff.dielectric = *settings.dielectricOverride;
  if (settings.specialLJOverride.has_value()) ff.specialLJ = *settings.specialLJOverride;
  if (settings.specialCoulombOverride.has_value()) ff.specialCoulomb = *settings.specialCoulombOverride;
}

std::vector<std::uint64_t> resolvePairSeeds(const FrenkelLaddDriverSettings& settings)
{
  if (!settings.seeds.empty())
  {
    return settings.seeds;
  }
  const std::size_t count = std::max<std::size_t>(1uz, settings.numIndependentPairs);
  std::vector<std::uint64_t> out;
  out.reserve(count);
  out.push_back(settings.seed);
  auto splitMix64 = [](std::uint64_t x) noexcept -> std::uint64_t
  {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
  };
  std::uint64_t state = settings.seed;
  while (out.size() < count)
  {
    state = splitMix64(state);
    // Keep within 53-bit integer range so JSON number round-trips cleanly across Python/JS/C++ parsers.
    const std::uint64_t cand = (state & 0x001FFFFFFFFFFFFFULL) + 1ULL;
    if (std::ranges::find(out, cand) == out.end())
    {
      out.push_back(cand);
    }
  }
  return out;
}

FrenkelLadd::FLCifBuildResult loadCifWithDriverSettings(const std::filesystem::path& cifPath,
                                                        const FrenkelLaddDriverSettings& settings)
{
  FrenkelLadd::FLCifBuildOptions opts{};
  opts.forceFieldName = settings.forceFieldName;
  if (settings.cutoffOverrideA.has_value()) opts.cutoffA = *settings.cutoffOverrideA;
  if (settings.geometricMixingOverride.has_value()) opts.geometricMixing = *settings.geometricMixingOverride;
  if (settings.shiftPotentialOverride.has_value()) opts.shiftPotential = *settings.shiftPotentialOverride;

  nlohmann::json mergedOverrides = nlohmann::json::object();
  if (!settings.forceFieldOverrideFile.empty())
  {
    std::ifstream in(settings.forceFieldOverrideFile);
    if (!in)
    {
      throw std::runtime_error(std::format("[FrenkelLadd]: cannot open ForceFieldFile/FitFile '{}'",
                                           settings.forceFieldOverrideFile.string()));
    }
    mergedOverrides = nlohmann::json::parse(in);
    if (!mergedOverrides.is_object())
    {
      throw std::invalid_argument("[FrenkelLadd]: ForceFieldFile/FitFile must contain a JSON object");
    }
  }
  if (!settings.forceFieldOverridesJson.empty())
  {
    const nlohmann::json inlineOv = nlohmann::json::parse(settings.forceFieldOverridesJson);
    if (!inlineOv.is_object())
    {
      throw std::invalid_argument("[FrenkelLadd]: 'ForceFieldOverrides' must be a JSON object");
    }
    for (const auto& [k, v] : inlineOv.items())
    {
      mergedOverrides[k] = v;
    }
  }
  // Top-level simulation.json non-bonded & electrostatic options override defaults inside FitFile/ForceFieldFile.
  if (settings.cutoffOverrideA.has_value())
  {
    mergedOverrides["cutoff_A"] = *settings.cutoffOverrideA;
  }
  if (settings.geometricMixingOverride.has_value())
  {
    mergedOverrides["mixing_rule"] = *settings.geometricMixingOverride ? "geometric" : "lorentz_berthelot";
  }
  if (settings.shiftPotentialOverride.has_value())
  {
    mergedOverrides["shift_potential"] = *settings.shiftPotentialOverride;
  }
  if (settings.coulombStyleOverride.has_value())
  {
    mergedOverrides["coulomb_style"] = *settings.coulombStyleOverride;
  }
  if (settings.coulombCutoffOverrideA.has_value())
  {
    mergedOverrides["coulomb_cutoff_A"] = *settings.coulombCutoffOverrideA;
  }
  if (settings.coulombAlphaOverride.has_value())
  {
    mergedOverrides["coulomb_alpha"] = *settings.coulombAlphaOverride;
  }
  if (settings.dielectricOverride.has_value())
  {
    mergedOverrides["dielectric"] = *settings.dielectricOverride;
  }
  if (settings.specialLJOverride.has_value())
  {
    mergedOverrides["special_lj"] = *settings.specialLJOverride;
  }
  if (settings.specialCoulombOverride.has_value())
  {
    mergedOverrides["special_coul"] = *settings.specialCoulombOverride;
  }
  opts.overrides = std::move(mergedOverrides);
  FrenkelLadd::FLCifBuildResult built = FrenkelLadd::buildFrameworkFromCIF(cifPath, opts);
  applyTopLevelForceFieldOverrides(built.ffParams, settings);
  return built;
}

std::size_t stepsFromPs(double durationPs, double dtFs, std::string_view label)
{
  if (!isFiniteValue(durationPs) || !(durationPs > 0.0) || !isFiniteValue(dtFs) || !(dtFs > 0.0))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: '{}' and 'dt_fs' must be positive finite numbers", label));
  }
  const double rawSteps = (1000.0 * durationPs) / dtFs;
  if (std::abs(rawSteps - std::round(rawSteps)) > 1.0e-8 || rawSteps < 1.0)
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: '{}' is not an integer multiple of dt_fs", label));
  }
  return static_cast<std::size_t>(std::llround(rawSteps));
}
}  // namespace

FrenkelLaddDriver::FrenkelLaddDriver(const FrenkelLaddDriverSettings& config) : settings(config) {}

FrenkelLaddDriver::FrenkelLaddDriver(const InputReader& reader) : settings(reader.frenkelLaddSettings)
{
  if (!this->settings.threadsExplicitlySet && reader.numberOfThreads > 1)
  {
    this->settings.numThreads = reader.numberOfThreads;
  }
}

FrenkelLaddDriver::~FrenkelLaddDriver() = default;

FrenkelLaddDriverSettings FrenkelLaddDriver::parseSettingsJson(const nlohmann::json& input,
                                                               const std::filesystem::path& baseDirectory)
{
  if (!input.is_object())
  {
    throw std::invalid_argument("[FrenkelLadd]: 'FrenkelLadd' configuration must be a JSON object");
  }
  const nlohmann::json flBlock = withCanonicalOptionNames(input);
  FrenkelLaddDriverSettings cfg{};
  const std::string modeStr = flBlock.value("Mode", std::string("Replay"));
  if (caseInSensStringCompare(modeStr, "Replay"))
  {
    cfg.mode = FrenkelLaddDriverSettings::Mode::Replay;
  }
  else if (caseInSensStringCompare(modeStr, "SinglePoint"))
  {
    cfg.mode = FrenkelLaddDriverSettings::Mode::SinglePoint;
  }
  else if (caseInSensStringCompare(modeStr, "FixedCellFromReference") ||
           caseInSensStringCompare(modeStr, "FixedCellSwitching"))
  {
    cfg.mode = FrenkelLaddDriverSettings::Mode::FixedCellFromReference;
  }
  else if (caseInSensStringCompare(modeStr, "FullPipeline") || caseInSensStringCompare(modeStr, "PrepareAndSwitch"))
  {
    cfg.mode = FrenkelLaddDriverSettings::Mode::FullPipeline;
  }
  else if (caseInSensStringCompare(modeStr, "BenchmarkNVE"))
  {
    cfg.mode = FrenkelLaddDriverSettings::Mode::BenchmarkNVE;
  }
  else
  {
    throw std::invalid_argument(std::format(
        "[FrenkelLadd]: unknown Mode '{}' (expected Replay, SinglePoint, FixedCellFromReference, FullPipeline, or "
        "BenchmarkNVE)",
        modeStr));
  }

  if (flBlock.contains("PairDirectory"))
  {
    cfg.pairDirectory = resolveRelativePath(baseDirectory, flBlock.at("PairDirectory").get<std::string>());
  }
  if (flBlock.contains("PairDirectories"))
  {
    if (!flBlock.at("PairDirectories").is_array())
    {
      throw std::invalid_argument("[FrenkelLadd]: 'PairDirectories' must be an array of paths");
    }
    for (const auto& item : flBlock.at("PairDirectories"))
    {
      cfg.pairDirectories.push_back(resolveRelativePath(baseDirectory, item.get<std::string>()));
    }
  }
  if (flBlock.contains("CIFFile"))
  {
    cfg.cifFile = resolveRelativePath(baseDirectory, flBlock.at("CIFFile").get<std::string>());
  }
  else if (flBlock.contains("FrameworkFile"))
  {
    cfg.cifFile = resolveRelativePath(baseDirectory, flBlock.at("FrameworkFile").get<std::string>());
  }
  if (flBlock.contains("DataFile"))
  {
    const std::filesystem::path p = resolveRelativePath(baseDirectory, flBlock.at("DataFile").get<std::string>());
    if (hasCifExtension(p) && cfg.cifFile.empty())
    {
      cfg.cifFile = p;
    }
    else
    {
      cfg.dataFile = p;
    }
  }
  if (flBlock.contains("DumpFile"))
  {
    cfg.dumpFile = resolveRelativePath(baseDirectory, flBlock.at("DumpFile").get<std::string>());
  }
  if (flBlock.contains("StylesFile"))
  {
    cfg.stylesFile = resolveRelativePath(baseDirectory, flBlock.at("StylesFile").get<std::string>());
  }
  if (flBlock.contains("CoefficientsFile"))
  {
    cfg.coefficientsFile = resolveRelativePath(baseDirectory, flBlock.at("CoefficientsFile").get<std::string>());
  }
  if (flBlock.contains("ForceField"))
  {
    cfg.forceFieldName = flBlock.at("ForceField").get<std::string>();
  }
  if (flBlock.contains("FitFile"))
  {
    cfg.forceFieldOverrideFile = resolveRelativePath(baseDirectory, flBlock.at("FitFile").get<std::string>());
  }
  else if (flBlock.contains("ForceFieldFile"))
  {
    cfg.forceFieldOverrideFile = resolveRelativePath(baseDirectory, flBlock.at("ForceFieldFile").get<std::string>());
  }
  else if (flBlock.contains("ForceFieldOverridesFile"))
  {
    cfg.forceFieldOverrideFile =
        resolveRelativePath(baseDirectory, flBlock.at("ForceFieldOverridesFile").get<std::string>());
  }
  if (flBlock.contains("ForceFieldOverrides"))
  {
    if (!flBlock.at("ForceFieldOverrides").is_object())
    {
      throw std::invalid_argument("[FrenkelLadd]: 'ForceFieldOverrides' must be a JSON object");
    }
    cfg.forceFieldOverridesJson = flBlock.at("ForceFieldOverrides").dump();
  }
  if (flBlock.contains("Cutoff"))
  {
    cfg.cutoffOverrideA = flBlock.at("Cutoff").get<double>();
  }
  else if (flBlock.contains("CutoffA"))
  {
    cfg.cutoffOverrideA = flBlock.at("CutoffA").get<double>();
  }
  if (flBlock.contains("MixingRule"))
  {
    const std::string mixStr = flBlock.at("MixingRule").get<std::string>();
    if (caseInSensStringCompare(mixStr, "geometric"))
    {
      cfg.geometricMixingOverride = true;
    }
    else if (caseInSensStringCompare(mixStr, "arithmetic") || caseInSensStringCompare(mixStr, "lorentz_berthelot") ||
             caseInSensStringCompare(mixStr, "lorentz-berthelot"))
    {
      cfg.geometricMixingOverride = false;
    }
    else
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unknown MixingRule '{}' (expected geometric or lorentz_berthelot)", mixStr));
    }
  }
  if (flBlock.contains("ShiftPotential"))
  {
    cfg.shiftPotentialOverride = flBlock.at("ShiftPotential").get<bool>();
  }
  if (flBlock.contains("CoulombStyle"))
  {
    const std::string cs = flBlock.at("CoulombStyle").get<std::string>();
    (void)parseCoulombStyleName(cs);
    cfg.coulombStyleOverride = cs;
  }
  if (flBlock.contains("CoulombCutoff"))
  {
    cfg.coulombCutoffOverrideA = flBlock.at("CoulombCutoff").get<double>();
  }
  else if (flBlock.contains("CoulombCutoffA"))
  {
    cfg.coulombCutoffOverrideA = flBlock.at("CoulombCutoffA").get<double>();
  }
  if (flBlock.contains("CoulombAlpha"))
  {
    cfg.coulombAlphaOverride = flBlock.at("CoulombAlpha").get<double>();
  }
  if (flBlock.contains("Dielectric"))
  {
    cfg.dielectricOverride = flBlock.at("Dielectric").get<double>();
  }
  auto parseSpecialTriple = [](const nlohmann::json& arr, std::string_view keyName) -> std::array<double, 3>
  {
    if (!arr.is_array() || arr.size() != 3uz)
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: '{}' must be a 3-element array [w12, w13, w14]", keyName));
    }
    std::array<double, 3> out{arr[0].get<double>(), arr[1].get<double>(), arr[2].get<double>()};
    for (double w : out)
    {
      if (!isFiniteValue(w) || w < 0.0 || w > 1.0)
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: '{}' weights must lie in [0, 1]", keyName));
      }
    }
    return out;
  };
  if (flBlock.contains("SpecialBonds"))
  {
    const auto w = parseSpecialTriple(flBlock.at("SpecialBonds"), "SpecialBonds");
    cfg.specialLJOverride = w;
    cfg.specialCoulombOverride = w;
  }
  if (flBlock.contains("SpecialBondsLJ"))
  {
    cfg.specialLJOverride = parseSpecialTriple(flBlock.at("SpecialBondsLJ"), "SpecialBondsLJ");
  }
  if (flBlock.contains("SpecialBondsCoul"))
  {
    cfg.specialCoulombOverride = parseSpecialTriple(flBlock.at("SpecialBondsCoul"), "SpecialBondsCoul");
  }
  else if (flBlock.contains("SpecialBondsCoulomb"))
  {
    cfg.specialCoulombOverride = parseSpecialTriple(flBlock.at("SpecialBondsCoulomb"), "SpecialBondsCoulomb");
  }
  if (flBlock.contains("ReferencePairDirectory"))
  {
    cfg.referencePairDirectory =
        resolveRelativePath(baseDirectory, flBlock.at("ReferencePairDirectory").get<std::string>());
  }
  if (flBlock.contains("OutputDirectory"))
  {
    cfg.outputDirectory = resolveRelativePath(baseDirectory, flBlock.at("OutputDirectory").get<std::string>());
  }

  if (flBlock.contains("Temperature"))
  {
    cfg.temperatureK = flBlock.at("Temperature").get<double>();
    cfg.temperatureExplicitlySet = true;
  }
  if (flBlock.contains("ExternalPressureAtm"))
  {
    cfg.externalPressureAtm = flBlock.at("ExternalPressureAtm").get<double>();
    cfg.externalPressureExplicitlySet = true;
  }
  else if (flBlock.contains("PressureAtm"))
  {
    cfg.externalPressureAtm = flBlock.at("PressureAtm").get<double>();
    cfg.externalPressureExplicitlySet = true;
  }
  else if (flBlock.contains("PressureBar"))
  {
    cfg.externalPressureAtm = flBlock.at("PressureBar").get<double>() / 1.01325;
    cfg.externalPressureExplicitlySet = true;
  }
  else if (flBlock.contains("PressureMPa"))
  {
    cfg.externalPressureAtm = flBlock.at("PressureMPa").get<double>() / 0.101325;
    cfg.externalPressureExplicitlySet = true;
  }
  if (flBlock.contains("TimeStepFs")) cfg.dtFs = flBlock.at("TimeStepFs").get<double>();
  if (flBlock.contains("ThermostatTauFs")) cfg.tauThermostatFs = flBlock.at("ThermostatTauFs").get<double>();
  if (flBlock.contains("BarostatTauFs")) cfg.tauBarostatFs = flBlock.at("BarostatTauFs").get<double>();
  if (flBlock.contains("NPTDurationPsEach")) cfg.nptPsEach = flBlock.at("NPTDurationPsEach").get<double>();
  if (flBlock.contains("MSDDurationPsEach")) cfg.msdPsEach = flBlock.at("MSDDurationPsEach").get<double>();
  if (flBlock.contains("EndpointEquilibrationPs"))
    cfg.endpointEqPs = flBlock.at("EndpointEquilibrationPs").get<double>();
  if (flBlock.contains("SwitchDurationPsEach")) cfg.switchPsEach = flBlock.at("SwitchDurationPsEach").get<double>();
  if (flBlock.contains("Steps")) cfg.benchmarkSteps = flBlock.at("Steps").get<std::size_t>();
  if (flBlock.contains("Seed")) cfg.seed = flBlock.at("Seed").get<std::uint64_t>();
  if (flBlock.contains("NumIndependentPairs"))
  {
    cfg.numIndependentPairs = flBlock.at("NumIndependentPairs").get<std::size_t>();
  }
  else if (flBlock.contains("NumPairs"))
  {
    cfg.numIndependentPairs = flBlock.at("NumPairs").get<std::size_t>();
  }
  else if (flBlock.contains("IndependentPairs"))
  {
    cfg.numIndependentPairs = flBlock.at("IndependentPairs").get<std::size_t>();
  }
  if (cfg.numIndependentPairs < 1uz)
  {
    throw std::invalid_argument("[FrenkelLadd]: 'NumIndependentPairs' must be >= 1");
  }
  if (flBlock.contains("Seeds"))
  {
    if (!flBlock.at("Seeds").is_array() || flBlock.at("Seeds").empty())
    {
      throw std::invalid_argument("[FrenkelLadd]: 'Seeds' must be a non-empty array of integer seeds");
    }
    for (const auto& sv : flBlock.at("Seeds"))
    {
      cfg.seeds.push_back(sv.get<std::uint64_t>());
    }
    cfg.seed = cfg.seeds.front();
    cfg.numIndependentPairs = cfg.seeds.size();
  }
  if (flBlock.contains("IndependentThermalPreparation"))
  {
    cfg.independentThermalPreparation = flBlock.at("IndependentThermalPreparation").get<bool>();
  }
  if (flBlock.contains("MinimumAtoms")) cfg.minimumAtoms = flBlock.at("MinimumAtoms").get<std::size_t>();
  if (flBlock.contains("MinimumHeightA"))
  {
    cfg.minimumHeightA = flBlock.at("MinimumHeightA").get<double>();
  }
  else if (flBlock.contains("MinimumPerpendicularHeightA"))
  {
    cfg.minimumHeightA = flBlock.at("MinimumPerpendicularHeightA").get<double>();
  }
  if (flBlock.contains("MaxAspectRatio")) cfg.maxAspectRatio = flBlock.at("MaxAspectRatio").get<double>();
  if (flBlock.contains("MaxReplicationFactor"))
  {
    cfg.maxReplicationFactor = flBlock.at("MaxReplicationFactor").get<int>();
  }
  if (flBlock.contains("SupercellFactors"))
  {
    const auto& sf = flBlock.at("SupercellFactors");
    if (!sf.is_array() || sf.size() != 3uz)
    {
      throw std::invalid_argument("[FrenkelLadd]: 'SupercellFactors' must be a 3-integer array [nx, ny, nz]");
    }
    const std::array<int, 3> f{sf[0].get<int>(), sf[1].get<int>(), sf[2].get<int>()};
    if (f[0] < 1 || f[1] < 1 || f[2] < 1)
    {
      throw std::invalid_argument("[FrenkelLadd]: 'SupercellFactors' entries must be >= 1");
    }
    cfg.supercellFactors = f;
  }
  if (flBlock.contains("Nrep")) cfg.nrepOverride = flBlock.at("Nrep").get<std::size_t>();
  if (flBlock.contains("StrictReplay")) cfg.strictReplay = flBlock.at("StrictReplay").get<bool>();
  if (flBlock.contains("RunZeroKelvinRelaxation"))
  {
    cfg.runZeroKelvinRelaxation = flBlock.at("RunZeroKelvinRelaxation").get<bool>();
  }
  if (flBlock.contains("RunExplicitReplication"))
  {
    cfg.runExplicitReplication = flBlock.at("RunExplicitReplication").get<bool>();
  }
  if (flBlock.contains("RunPostSwitchQuench"))
  {
    cfg.runPostSwitchQuench = flBlock.at("RunPostSwitchQuench").get<bool>();
  }
  if (flBlock.contains("Threads"))
  {
    cfg.numThreads = flBlock.at("Threads").get<std::size_t>();
    cfg.threadsExplicitlySet = true;
  }
  else if (flBlock.contains("NumberOfThreads"))
  {
    cfg.numThreads = flBlock.at("NumberOfThreads").get<std::size_t>();
    cfg.threadsExplicitlySet = true;
  }
  if (flBlock.contains("UseGPU"))
  {
    cfg.useGPU = flBlock.at("UseGPU").get<bool>();
    cfg.deviceExplicitlySet = true;
  }
  else if (flBlock.contains("Device"))
  {
    const std::string devStr = flBlock.at("Device").get<std::string>();
    if (caseInSensStringCompare(devStr, "GPU") || caseInSensStringCompare(devStr, "CUDA"))
    {
      cfg.useGPU = true;
      cfg.deviceExplicitlySet = true;
    }
    else if (caseInSensStringCompare(devStr, "CPU"))
    {
      cfg.useGPU = false;
      cfg.deviceExplicitlySet = true;
    }
    else if (caseInSensStringCompare(devStr, "Auto"))
    {
      cfg.useGPU = FrenkelLadd::isCudaGpuAvailable();
      cfg.deviceExplicitlySet = true;
    }
    else
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unknown Device '{}' (expected CPU, GPU, CUDA, or Auto)", devStr));
    }
  }
  if (flBlock.contains("Model"))
  {
    cfg.model = flBlock.at("Model").get<std::string>();
    cfg.modelExplicitlySet = true;
  }
  if (flBlock.contains("Thermostat"))
  {
    const std::string thStr = flBlock.at("Thermostat").get<std::string>();
    if (caseInSensStringCompare(thStr, "CSVR") || caseInSensStringCompare(thStr, "GlobalCSVR"))
    {
      cfg.thermostatKind = 0;
    }
    else if (caseInSensStringCompare(thStr, "ProjectedLangevin") || caseInSensStringCompare(thStr, "Langevin") ||
             caseInSensStringCompare(thStr, "COMProjectedLangevin"))
    {
      cfg.thermostatKind = 1;
    }
    else
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unknown Thermostat '{}' (expected GlobalCSVR or ProjectedLangevin)", thStr));
    }
  }
  // Old input files can specify the baseline method ID without naming its thermostat.
  else if (cfg.model == FrenkelLadd::kBaselineCsvrModelId)
  {
    cfg.thermostatKind = 0;
  }
  if (!cfg.modelExplicitlySet)
  {
    cfg.model = std::string(cfg.thermostatKind == 1 ? FrenkelLadd::kProjectedLangevinModelId
                                                    : FrenkelLadd::kBaselineCsvrModelId);
  }
  else if ((cfg.thermostatKind == 0 && cfg.model == FrenkelLadd::kProjectedLangevinModelId) ||
           (cfg.thermostatKind == 1 && cfg.model == FrenkelLadd::kBaselineCsvrModelId))
  {
    throw std::invalid_argument("[FrenkelLadd]: Thermostat and Model identify different switching protocols");
  }

  if (flBlock.contains("MsdThermostat"))
  {
    const std::string mthStr = flBlock.at("MsdThermostat").get<std::string>();
    if (caseInSensStringCompare(mthStr, "CSVR") || caseInSensStringCompare(mthStr, "GlobalCSVR"))
    {
      cfg.msdThermostatKind = 0;
    }
    else if (caseInSensStringCompare(mthStr, "ProjectedLangevin") || caseInSensStringCompare(mthStr, "Langevin") ||
             caseInSensStringCompare(mthStr, "COMProjectedLangevin"))
    {
      cfg.msdThermostatKind = 1;
    }
    else if (caseInSensStringCompare(mthStr, "Match") || caseInSensStringCompare(mthStr, "Same"))
    {
      cfg.matchMsdThermostat = true;
    }
    else
    {
      throw std::invalid_argument(std::format(
          "[FrenkelLadd]: unknown MsdThermostat '{}' (expected GlobalCSVR, ProjectedLangevin, or Match)", mthStr));
    }
  }
  if (cfg.matchMsdThermostat)
  {
    cfg.msdThermostatKind = cfg.thermostatKind;
  }

  if (flBlock.contains("BarostatMode") || flBlock.contains("Barostat"))
  {
    const std::string bStr = flBlock.contains("BarostatMode") ? flBlock.at("BarostatMode").get<std::string>()
                                                              : flBlock.at("Barostat").get<std::string>();
    if (caseInSensStringCompare(bStr, "Triclinic") || caseInSensStringCompare(bStr, "Tri"))
    {
      cfg.barostatMode = 0;
    }
    else if (caseInSensStringCompare(bStr, "Anisotropic") || caseInSensStringCompare(bStr, "Aniso"))
    {
      cfg.barostatMode = 1;
    }
    else if (caseInSensStringCompare(bStr, "Isotropic") || caseInSensStringCompare(bStr, "Iso"))
    {
      cfg.barostatMode = 2;
    }
    else if (caseInSensStringCompare(bStr, "FixedCell") || caseInSensStringCompare(bStr, "Fixed_Cell") ||
             caseInSensStringCompare(bStr, "None") || caseInSensStringCompare(bStr, "NVT"))
    {
      cfg.barostatMode = 3;
    }
    else
    {
      throw std::invalid_argument(std::format(
          "[FrenkelLadd]: unknown BarostatMode '{}' (expected Triclinic, Anisotropic, Isotropic, or FixedCell)", bStr));
    }
  }

  if (flBlock.contains("Optimizer"))
  {
    const std::string optStr = flBlock.at("Optimizer").get<std::string>();
    if (caseInSensStringCompare(optStr, "FIRE"))
    {
      cfg.optimizerKind = 0;
    }
    else if (caseInSensStringCompare(optStr, "LBFGS") || caseInSensStringCompare(optStr, "L-BFGS"))
    {
      cfg.optimizerKind = 1;
    }
    else
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unknown Optimizer '{}' (expected FIRE or LBFGS)", optStr));
    }
  }

  return cfg;
}

void FrenkelLaddDriver::run()
{
  using namespace FrenkelLadd;

  switch (this->settings.mode)
  {
    case FrenkelLaddDriverSettings::Mode::Disabled:
      throw std::runtime_error("[FrenkelLadd]: FrenkelLaddDriver invoked while Mode is Disabled");

    case FrenkelLaddDriverSettings::Mode::Replay:
    {
      std::vector<std::filesystem::path> dirs = this->settings.pairDirectories;
      if (dirs.empty())
      {
        if (this->settings.pairDirectory.empty())
        {
          throw std::invalid_argument("[FrenkelLadd]: Replay mode requires 'PairDirectory' or 'PairDirectories'");
        }
        if (!std::filesystem::exists(this->settings.pairDirectory / "forward.dat") &&
            std::filesystem::exists(this->settings.pairDirectory / "pair1" / "forward.dat"))
        {
          for (std::size_t idx = 1;; ++idx)
          {
            const std::filesystem::path sub = this->settings.pairDirectory / std::format("pair{}", idx);
            if (!std::filesystem::exists(sub / "forward.dat")) break;
            dirs.push_back(sub);
          }
        }
      }
      if (!dirs.empty())
      {
        std::vector<PairAnalysisResult> pairResults;
        nlohmann::json pairsJson = nlohmann::json::array();
        for (const auto& d : dirs)
        {
          PairAnalysisResult r =
              analyzePairDirectory(d, this->settings.strictReplay, std::nullopt, this->settings.nrepOverride);
          pairsJson.push_back(r.toJson());
          pairResults.push_back(std::move(r));
        }
        bool sharesCell = true;
        for (std::size_t i = 1; i < pairResults.size(); ++i)
        {
          if (std::abs(pairResults[i].volumeA3 - pairResults[0].volumeA3) > 1.0e-8) sharesCell = false;
        }
        const MultiPairSummary summary = summarizeIndependentPairs(pairResults, sharesCell);
        this->resultJson = pairResults.front().toJson();
        this->resultJson["mode"] = "replay_multi_pair";
        this->resultJson["F_COM_corrected_kJ_mol_atom"] = summary.meanFCorrectedKJMolAtom;
        this->resultJson["G_COM_corrected_kJ_mol_atom"] = summary.meanGCorrectedKJMolAtom;
        this->resultJson["SE_kJ_mol_atom"] =
            summary.standardErrorKJMolAtom.has_value() ? nlohmann::json(*summary.standardErrorKJMolAtom) : nullptr;
        this->resultJson["multi_pair_summary"] = summary.toJson();
        this->resultJson["pairs"] = std::move(pairsJson);
        std::cout << this->resultJson.dump(2) << '\n';
        break;
      }

      const PairAnalysisResult res = analyzePairDirectory(this->settings.pairDirectory, this->settings.strictReplay,
                                                          std::nullopt, this->settings.nrepOverride);
      this->resultJson = res.toJson();
      this->resultJson["mode"] = "replay_only";
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }

    case FrenkelLaddDriverSettings::Mode::SinglePoint:
    {
      FLLammpsDataFile data{};
      FLForceFieldParameters ff{};
      nlohmann::json sourceSha{};
      std::optional<nlohmann::json> cifSummary{};

      if (!this->settings.cifFile.empty())
      {
        FLCifBuildResult cifBuilt = loadCifWithDriverSettings(this->settings.cifFile, this->settings);
        data = std::move(cifBuilt.data);
        ff = std::move(cifBuilt.ffParams);
        cifSummary = std::move(cifBuilt.summaryJson);
        sourceSha["cif"] = sha256HexFile(this->settings.cifFile);
        if (!this->settings.forceFieldOverrideFile.empty())
        {
          sourceSha["forcefield_overrides"] = sha256HexFile(this->settings.forceFieldOverrideFile);
        }
      }
      else
      {
        if (this->settings.dataFile.empty() || this->settings.stylesFile.empty() ||
            this->settings.coefficientsFile.empty())
        {
          throw std::invalid_argument(
              "[FrenkelLadd]: SinglePoint mode requires either 'CIFFile' (with default UFF4MOF) or "
              "'DataFile'/'StylesFile'/'CoefficientsFile'");
        }
        data = readLammpsDataFile(this->settings.dataFile);
        ff = readLammpsForceFieldFiles(this->settings.stylesFile, this->settings.coefficientsFile);
        applyTopLevelForceFieldOverrides(ff, this->settings);
        sourceSha = {{"data", sha256HexFile(this->settings.dataFile)},
                     {"styles", sha256HexFile(this->settings.stylesFile)},
                     {"coefficients", sha256HexFile(this->settings.coefficientsFile)}};
      }

      if (!this->settings.dumpFile.empty() && std::filesystem::exists(this->settings.dumpFile))
      {
        applyDumpCoordinatesAndImages(data, readLammpsDumpFrame(this->settings.dumpFile));
      }

      FLForceFieldEvaluator evaluator(data, ff, 0.0, this->settings.numThreads);
      if (this->settings.useGPU)
      {
        attachCudaForceFieldBackend(evaluator);
      }
      const FLState state = FLForceFieldEvaluator::makeInitialState(data, ff);
      const FLEvaluationResult eval = evaluator.evaluate(state);

      this->resultJson = {{"mode", "single_point"},
                          {"device", this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU"},
                          {"atoms", state.atoms.size()},
                          {"volume_A3", state.cell.volume()},
                          {"energy_kcal_mol", eval.energy.toJson()},
                          {"scalar_pressure_atm", eval.scalarPressureAtm},
                          {"pressure_tensor_atm",
                           {{"Pxx", eval.pressureAtm[0]},
                            {"Pyy", eval.pressureAtm[1]},
                            {"Pzz", eval.pressureAtm[2]},
                            {"Pxy", eval.pressureAtm[3]},
                            {"Pxz", eval.pressureAtm[4]},
                            {"Pyz", eval.pressureAtm[5]}}},
                          {"source_sha256", std::move(sourceSha)}};
      if (cifSummary.has_value())
      {
        this->resultJson["cif_topology"] = std::move(*cifSummary);
      }
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }

    case FrenkelLaddDriverSettings::Mode::FixedCellFromReference:
    {
      if (this->settings.referencePairDirectory.empty())
      {
        throw std::invalid_argument("[FrenkelLadd]: FixedCellFromReference mode requires 'ReferencePairDirectory'");
      }
      const std::vector<std::uint64_t> pairSeeds = resolvePairSeeds(this->settings);
      // (checked for every pair before the first one runs: a second run into one directory changes no file of the
      // first. The session refused the records only after conditions.json of the new run was written.)
      if (pairSeeds.size() == 1uz)
      {
        requireNoSwitchingRecords(this->settings.outputDirectory);
      }
      else
      {
        for (std::size_t idx = 0; idx < pairSeeds.size(); ++idx)
        {
          requireNoSwitchingRecords(this->settings.outputDirectory / std::format("pair{}", idx + 1));
        }
      }

      // The stored reference fixes the thermodynamic state: its temperature and pressure are used for whatever the
      // input leaves out, for one pair and for several pairs alike. The pressure was taken from the reference for
      // one pair only, so that G of one reference depended on the number of pairs, and without 'Temperature' the
      // switching ran at the default of 300 K in the cell and with the springs of another temperature.
      double temperatureK = this->settings.temperatureK;
      double externalPressureAtm = this->settings.externalPressureAtm;
      if (!this->settings.temperatureExplicitlySet || !this->settings.externalPressureExplicitlySet)
      {
        const std::filesystem::path condPath = this->settings.referencePairDirectory / "conditions.json";
        if (std::filesystem::exists(condPath))
        {
          std::ifstream cIn(condPath);
          const nlohmann::json cJson = nlohmann::json::parse(cIn);
          if (cJson.contains("settings") && cJson["settings"].is_object())
          {
            const nlohmann::json& stored = cJson["settings"];
            if (!this->settings.temperatureExplicitlySet && stored.contains("temperature_K") &&
                stored["temperature_K"].is_number())
            {
              temperatureK = stored["temperature_K"].get<double>();
            }
            if (!this->settings.externalPressureExplicitlySet && stored.contains("external_pressure_atm") &&
                stored["external_pressure_atm"].is_number())
            {
              externalPressureAtm = stored["external_pressure_atm"].get<double>();
            }
          }
        }
      }

      FLSwitchingSettings baseSw{};
      baseSw.temperatureK = temperatureK;
      baseSw.externalPressureAtm = externalPressureAtm;
      baseSw.dtFs = this->settings.dtFs;
      baseSw.tauThermostatFs = this->settings.tauThermostatFs;
      baseSw.endpointEquilibrationSteps =
          stepsFromPs(this->settings.endpointEqPs, this->settings.dtFs, "EndpointEquilibrationPs");
      baseSw.switchStepsEach = stepsFromPs(this->settings.switchPsEach, this->settings.dtFs, "SwitchDurationPsEach");
      baseSw.seed = pairSeeds.front();
      baseSw.runPostSwitchQuench = this->settings.runPostSwitchQuench;
      baseSw.numThreads = this->settings.numThreads;
      baseSw.useGPU = this->settings.useGPU;
      baseSw.thermostat =
          (this->settings.thermostatKind == 1) ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;
      baseSw.optimizer = (this->settings.optimizerKind == 1) ? FLOptimizerKind::LBFGS : FLOptimizerKind::FIRE;
      baseSw.model = this->settings.model;

      if (pairSeeds.size() == 1uz)
      {
        const FLSwitchingRunOutput out = runFixedCellSwitchingFromStoredReference(
            this->settings.referencePairDirectory, this->settings.outputDirectory, baseSw);
        this->resultJson = out.analysis.toJson();
        this->resultJson["mode"] = "fixed_cell_switching_from_reference";
        this->resultJson["thermostat"] =
            (baseSw.thermostat == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
        this->resultJson["optimizer"] = (baseSw.optimizer == FLOptimizerKind::LBFGS) ? "lbfgs" : "fire";
        this->resultJson["device"] = this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU";
        this->resultJson["md_loop_seconds"] = out.mdLoopWallSeconds;
        if (out.postSwitchQuench.has_value())
        {
          this->resultJson["post_switch_quench"] = out.postSwitchQuench->toJson();
        }
        this->resultJson["COM_every_step"] = out.comCheck.toJson();
      }
      else
      {
        std::filesystem::create_directories(this->settings.outputDirectory);
        std::vector<PairAnalysisResult> pairAnalyses;
        nlohmann::json pairsArr = nlohmann::json::array();
        double totalMdSec = 0.0;
        bool allComPass = true;
        for (std::size_t idx = 0; idx < pairSeeds.size(); ++idx)
        {
          FLSwitchingSettings swK = baseSw;
          swK.seed = pairSeeds[idx];
          const std::filesystem::path subDir = this->settings.outputDirectory / std::format("pair{}", idx + 1);
          const FLSwitchingRunOutput outK =
              runFixedCellSwitchingFromStoredReference(this->settings.referencePairDirectory, subDir, swK);
          totalMdSec += outK.mdLoopWallSeconds;
          if (!outK.comCheck.passCOM) allComPass = false;
          nlohmann::json pJson = outK.analysis.toJson();
          pJson["pair_index"] = idx + 1;
          pJson["md_loop_seconds"] = outK.mdLoopWallSeconds;
          pJson["COM_every_step"] = outK.comCheck.toJson();
          if (outK.postSwitchQuench.has_value()) pJson["post_switch_quench"] = outK.postSwitchQuench->toJson();
          pairsArr.push_back(std::move(pJson));
          pairAnalyses.push_back(outK.analysis);
        }
        const MultiPairSummary mpSummary = summarizeIndependentPairs(pairAnalyses, true);
        nlohmann::json summaryFileJson = mpSummary.toJson();
        summaryFileJson["all_com_passed"] = allComPass;
        summaryFileJson["pairs"] = pairsArr;
        {
          std::ofstream sumOut(this->settings.outputDirectory / "summary.json");
          sumOut << summaryFileJson.dump(2) << '\n';
        }
        this->resultJson = pairAnalyses.front().toJson();
        this->resultJson["mode"] = "fixed_cell_switching_from_reference";
        this->resultJson["F_COM_corrected_kJ_mol_atom"] = mpSummary.meanFCorrectedKJMolAtom;
        this->resultJson["G_COM_corrected_kJ_mol_atom"] = mpSummary.meanGCorrectedKJMolAtom;
        this->resultJson["SE_kJ_mol_atom"] =
            mpSummary.standardErrorKJMolAtom.has_value() ? nlohmann::json(*mpSummary.standardErrorKJMolAtom) : nullptr;
        this->resultJson["thermostat"] =
            (baseSw.thermostat == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
        this->resultJson["optimizer"] = (baseSw.optimizer == FLOptimizerKind::LBFGS) ? "lbfgs" : "fire";
        this->resultJson["device"] = this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU";
        this->resultJson["md_loop_seconds"] = totalMdSec;
        this->resultJson["multi_pair_summary"] = mpSummary.toJson();
        this->resultJson["pairs"] = std::move(pairsArr);
      }
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }

    case FrenkelLaddDriverSettings::Mode::FullPipeline:
    {
      const auto workflowStart = std::chrono::steady_clock::now();
      const std::vector<std::uint64_t> pairSeeds = resolvePairSeeds(this->settings);
      const std::size_t numPairs = pairSeeds.size();
      // (checked before the preparation: it takes most of the time and writes the cell and the springs of a pair
      // directory. A second run into one directory did all of that, replaced those files and only then stopped at
      // the switching records, which left the old records next to the cell and the springs of another run.)
      for (std::size_t idx = 0; idx < numPairs; ++idx)
      {
        requireNoSwitchingRecords(this->settings.outputDirectory / std::format("pair{}", idx + 1));
      }
      std::filesystem::create_directories(this->settings.outputDirectory);
      const std::filesystem::path staticDir = this->settings.outputDirectory / "static";
      std::filesystem::create_directories(staticDir);

      FLLammpsDataFile currentData{};
      FLForceFieldParameters ff{};
      std::vector<std::string> typeNamesForContacts{};
      nlohmann::json pipelineReport{};

      if (!this->settings.cifFile.empty())
      {
        FLCifBuildResult cifBuilt = loadCifWithDriverSettings(this->settings.cifFile, this->settings);
        currentData = std::move(cifBuilt.data);
        ff = std::move(cifBuilt.ffParams);
        typeNamesForContacts = std::move(cifBuilt.atomTypeNamesById);

        const std::filesystem::path exportedData = staticDir / "start.from_cif.data";
        const std::filesystem::path exportedStyles = staticDir / "forcefield.styles.in";
        const std::filesystem::path exportedCoeffs = staticDir / "forcefield.coefficients.in";
        writeLammpsDataFile(exportedData, currentData);
        writeLammpsForceFieldFiles(exportedStyles, exportedCoeffs, ff);

        cifBuilt.summaryJson["cif_sha256"] = sha256HexFile(this->settings.cifFile);
        if (!this->settings.forceFieldOverrideFile.empty())
        {
          cifBuilt.summaryJson["forcefield_overrides_sha256"] = sha256HexFile(this->settings.forceFieldOverrideFile);
        }
        cifBuilt.summaryJson["exported_files"] = {{"start_data", exportedData.string()},
                                                  {"styles", exportedStyles.string()},
                                                  {"coefficients", exportedCoeffs.string()}};
        {
          std::ofstream cifJsonOut(staticDir / "cif_topology.json");
          cifJsonOut << cifBuilt.summaryJson.dump(2) << '\n';
        }
        pipelineReport["cif_input"] = std::move(cifBuilt.summaryJson);
      }
      else
      {
        if (this->settings.dataFile.empty() || this->settings.stylesFile.empty() ||
            this->settings.coefficientsFile.empty())
        {
          throw std::invalid_argument(
              "[FrenkelLadd]: FullPipeline mode requires either 'CIFFile' (with default UFF4MOF) or "
              "'DataFile'/'StylesFile'/'CoefficientsFile'");
        }
        currentData = readLammpsDataFile(this->settings.dataFile);
        ff = readLammpsForceFieldFiles(this->settings.stylesFile, this->settings.coefficientsFile);
        applyTopLevelForceFieldOverrides(ff, this->settings);
      }

      const FLOptimizerKind optKind =
          (this->settings.optimizerKind == 1) ? FLOptimizerKind::LBFGS : FLOptimizerKind::FIRE;
      const FLBarostatMode baroKind =
          (this->settings.barostatMode == 3)
              ? FLBarostatMode::FixedCell
              : (this->settings.barostatMode == 2
                     ? FLBarostatMode::Isotropic
                     : (this->settings.barostatMode == 1 ? FLBarostatMode::Anisotropic : FLBarostatMode::Triclinic));
      const FLThermostatKind swThermKind =
          (this->settings.thermostatKind == 1) ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;
      const FLThermostatKind msdThermKind =
          (this->settings.msdThermostatKind == 1) ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;

      nlohmann::json staticZeroKContactsJson = nullptr;
      double zeroKSec = 0.0;
      double repSec = 0.0;

      if (this->settings.runZeroKelvinRelaxation)
      {
        FLZeroKelvinRelaxationSummary minRes = relaxZeroKelvinStructureAndCell(
            currentData, ff, staticDir, 10uz, 32uz, this->settings.numThreads, this->settings.useGPU, optKind);
        zeroKSec = minRes.wallSeconds;
        pipelineReport["zero_kelvin_relaxation"] = minRes.toJson();
        staticZeroKContactsJson = assessStructureContacts(minRes.minimumData, typeNamesForContacts).toJson();
        currentData = std::move(minRes.minimumData);
      }

      std::size_t nrep = this->settings.nrepOverride.value_or(1);
      if (this->settings.runExplicitReplication)
      {
        const auto repStart = std::chrono::steady_clock::now();
        const FLReplicationPlan plan =
            this->settings.supercellFactors.has_value()
                ? makeExplicitSupercellPlan(
                      currentData.cell, currentData.atoms.size(),
                      int3((*this->settings.supercellFactors)[0], (*this->settings.supercellFactors)[1],
                           (*this->settings.supercellFactors)[2]))
                : chooseSupercellReplicas(currentData.cell, currentData.atoms.size(), this->settings.minimumAtoms,
                                          this->settings.minimumHeightA, this->settings.maxAspectRatio,
                                          this->settings.maxReplicationFactor);
        FLReplicationEquivalence repRes = replicatePeriodicGraphExplicit(
            currentData, ff, plan.factors, staticDir, this->settings.numThreads, this->settings.useGPU);
        repSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - repStart).count();
        nrep = repRes.plan.nrep;
        pipelineReport["replication"] = repRes.toJson();
        currentData = std::move(repRes.replicatedData);
      }

      const bool indepPrep = this->settings.independentThermalPreparation && (numPairs > 1uz);

      auto makePrepSettings = [&](std::uint64_t prepSeed) -> FLThermalPreparationSettings
      {
        FLThermalPreparationSettings ps{};
        ps.temperatureK = this->settings.temperatureK;
        ps.externalPressureAtm = this->settings.externalPressureAtm;
        ps.dtFs = this->settings.dtFs;
        ps.tauThermostatFs = this->settings.tauThermostatFs;
        ps.tauBarostatFs = this->settings.tauBarostatFs;
        ps.nptEquilibrationSteps =
            (baroKind == FLBarostatMode::FixedCell)
                ? 0uz
                : stepsFromPs(this->settings.nptPsEach, this->settings.dtFs, "NPTDurationPsEach");
        ps.nptAveragingSteps = ps.nptEquilibrationSteps;
        ps.msdEquilibrationSteps = stepsFromPs(this->settings.msdPsEach, this->settings.dtFs, "MSDDurationPsEach");
        ps.msdAveragingSteps = ps.msdEquilibrationSteps;
        ps.seed = prepSeed;
        ps.nrep = nrep;
        ps.numThreads = this->settings.numThreads;
        ps.useGPU = this->settings.useGPU;
        ps.optimizer = optKind;
        ps.barostatMode = baroKind;
        ps.msdThermostat = msdThermKind;
        return ps;
      };

      double totalNptSec = 0.0;
      double totalQuenchSec = 0.0;
      double totalMsdSec = 0.0;
      double totalSwitchingSec = 0.0;
      double totalPostQuenchSec = 0.0;
      double totalGeomSec = 0.0;

      std::optional<FLThermalPreparationOutput> sharedPrep{};
      std::unique_ptr<FLForceFieldEvaluator> sharedEvaluator{};
      const std::filesystem::path pair1Dir = this->settings.outputDirectory / "pair1";

      if (!indepPrep)
      {
        sharedPrep = prepareThermalCellAndSprings(currentData, ff, makePrepSettings(pairSeeds.front()), pair1Dir);
        writeLammpsForceFieldFiles(pair1Dir / "forcefield.styles.in", pair1Dir / "forcefield.coefficients.in", ff);
        totalNptSec += sharedPrep->nptWallSeconds;
        totalQuenchSec += sharedPrep->quenchWallSeconds;
        totalMsdSec += sharedPrep->msdWallSeconds;
        pipelineReport["thermal_preparation"] = sharedPrep->toJson();

        sharedEvaluator = std::make_unique<FLForceFieldEvaluator>(sharedPrep->switchingReferenceData, ff, 2.0,
                                                                  this->settings.numThreads);
        if (this->settings.useGPU)
        {
          attachCudaForceFieldBackend(*sharedEvaluator);
        }
      }

      std::vector<PairAnalysisResult> pairAnalyses;
      pairAnalyses.reserve(numPairs);
      nlohmann::json pairsReportArr = nlohmann::json::array();
      nlohmann::json firstGeometryReport{};
      std::optional<nlohmann::json> firstPostQuenchJson{};
      FLCOMCheckSummary firstComCheck{};
      bool allBasinsPreserved = true;
      bool allComPassed = true;

      for (std::size_t idx = 0; idx < numPairs; ++idx)
      {
        const std::filesystem::path curPairDir = this->settings.outputDirectory / std::format("pair{}", idx + 1);
        std::filesystem::create_directories(curPairDir);

        std::optional<FLThermalPreparationOutput> localPrep{};
        std::unique_ptr<FLForceFieldEvaluator> localEval{};
        FLThermalPreparationOutput* activePrep = nullptr;
        FLForceFieldEvaluator* activeEval = nullptr;

        if (indepPrep)
        {
          localPrep = prepareThermalCellAndSprings(currentData, ff, makePrepSettings(pairSeeds[idx]), curPairDir);
          writeLammpsForceFieldFiles(curPairDir / "forcefield.styles.in", curPairDir / "forcefield.coefficients.in",
                                     ff);
          totalNptSec += localPrep->nptWallSeconds;
          totalQuenchSec += localPrep->quenchWallSeconds;
          totalMsdSec += localPrep->msdWallSeconds;
          if (idx == 0uz) pipelineReport["thermal_preparation"] = localPrep->toJson();
          localEval = std::make_unique<FLForceFieldEvaluator>(localPrep->switchingReferenceData, ff, 2.0,
                                                              this->settings.numThreads);
          if (this->settings.useGPU)
          {
            attachCudaForceFieldBackend(*localEval);
          }
          activePrep = &(*localPrep);
          activeEval = localEval.get();
        }
        else
        {
          activePrep = &(*sharedPrep);
          activeEval = sharedEvaluator.get();
          if (idx > 0uz)
          {
            // Populate self-contained reference files into pair{k} so Replay and FixedCellFromReference work
            // standalone.
            for (const char* fname : {"switching_reference.data", "spring_reference.dump", "msd_reference.dump",
                                      "thermal_reference.data", "cell_average.dat", "npt_blocks.dat",
                                      "thermal_blocks.json", "forcefield.styles.in", "forcefield.coefficients.in"})
            {
              const std::filesystem::path src = pair1Dir / fname;
              if (std::filesystem::exists(src))
              {
                std::filesystem::copy_file(src, curPairDir / fname, std::filesystem::copy_options::overwrite_existing);
              }
            }
          }
        }

        FLSwitchingSettings swSettings{};
        swSettings.temperatureK = this->settings.temperatureK;
        swSettings.externalPressureAtm = this->settings.externalPressureAtm;
        swSettings.dtFs = this->settings.dtFs;
        swSettings.tauThermostatFs = this->settings.tauThermostatFs;
        swSettings.endpointEquilibrationSteps =
            stepsFromPs(this->settings.endpointEqPs, this->settings.dtFs, "EndpointEquilibrationPs");
        swSettings.switchStepsEach =
            stepsFromPs(this->settings.switchPsEach, this->settings.dtFs, "SwitchDurationPsEach");
        swSettings.seed = pairSeeds[idx];
        swSettings.runPostSwitchQuench = this->settings.runPostSwitchQuench;
        swSettings.numThreads = this->settings.numThreads;
        swSettings.useGPU = this->settings.useGPU;
        swSettings.thermostat = swThermKind;
        swSettings.optimizer = optKind;
        swSettings.model = this->settings.model;

        FLState pairState = activePrep->anchoredSwitchingState;
        activeEval->invalidateNeighborList();
        const FLSwitchingRunOutput swOut =
            runFixedCellSwitching(pairState, *activeEval, activePrep->einsteinAnchor, swSettings, curPairDir,
                                  &activePrep->switchingReferenceData);
        totalSwitchingSec += swOut.mdLoopWallSeconds;
        if (swOut.postSwitchQuench.has_value()) totalPostQuenchSec += swOut.postSwitchQuench->wallSeconds;
        if (!swOut.comCheck.passCOM) allComPassed = false;

        const auto geomStart = std::chrono::steady_clock::now();
        nlohmann::json geomK{};
        if (!staticZeroKContactsJson.is_null())
        {
          geomK["static_0K"] = staticZeroKContactsJson;
        }
        const FLContactDiagnostics thermalRefContacts =
            assessStructureContacts(activePrep->switchingReferenceData, typeNamesForContacts);
        geomK["thermal_reference"] = thermalRefContacts.toJson();
        geomK["thermal_reference_PE_kcal_mol"] = activePrep->meanCellFireSummary.finalPEKcalMol;
        bool basinPreservedK = !thermalRefContacts.contactFlag;
        if (swOut.postSwitchQuench.has_value())
        {
          FLLammpsDataFile quenchedData = activePrep->switchingReferenceData;
          quenchedData.cell = pairState.cell;
          quenchedData.atoms = pairState.atoms;
          const FLContactDiagnostics postContacts = assessStructureContacts(quenchedData, typeNamesForContacts);
          const auto [rmsdA, maxDispA] =
              computeMinimumImageRmsdAndMaxDisp(activePrep->switchingReferenceData, quenchedData);
          const double dUBasinKJMolAtom =
              (std::abs(swOut.postSwitchQuench->finalPEKcalMol - activePrep->meanCellFireSummary.finalPEKcalMol) *
               Constants::SI::kcalToKJ) /
              static_cast<double>(quenchedData.atoms.size());
          basinPreservedK = (!postContacts.contactFlag && dUBasinKJMolAtom < 0.05);
          geomK["post_switch_quenched"] = postContacts.toJson();
          geomK["post_switch_quenched_PE_kcal_mol"] = swOut.postSwitchQuench->finalPEKcalMol;
          geomK["post_switch_rmsd_A"] = rmsdA;
          geomK["post_switch_max_atom_disp_A"] = maxDispA;
          geomK["basin_recovery_abs_dU_kJ_mol_atom"] = dUBasinKJMolAtom;
          geomK["basin_preserved"] = basinPreservedK;
        }
        if (!basinPreservedK) allBasinsPreserved = false;
        {
          std::ofstream geomOut(curPairDir / "geometry.json");
          geomOut << geomK.dump(2) << '\n';
        }
        totalGeomSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - geomStart).count();

        if (idx == 0uz)
        {
          firstGeometryReport = geomK;
          firstComCheck = swOut.comCheck;
          if (swOut.postSwitchQuench.has_value()) firstPostQuenchJson = swOut.postSwitchQuench->toJson();
        }

        PairAnalysisResult pairRes = swOut.analysis;
        if (baroKind != FLBarostatMode::FixedCell)
        {
          pairRes.nptMeanPEKJMolAtom = activePrep->meanNptPEKJMolAtom;
        }
        nlohmann::json pairEntry = pairRes.toJson();
        pairEntry["pair_index"] = idx + 1;
        pairEntry["pair_directory"] = curPairDir.filename().string();
        pairEntry["md_loop_seconds"] = swOut.mdLoopWallSeconds;
        pairEntry["COM_every_step"] = swOut.comCheck.toJson();
        pairEntry["geometry"] = geomK;
        if (swOut.postSwitchQuench.has_value()) pairEntry["post_switch_quench"] = swOut.postSwitchQuench->toJson();
        pairsReportArr.push_back(std::move(pairEntry));
        pairAnalyses.push_back(std::move(pairRes));
      }

      const double totalWorkflowSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - workflowStart).count();
      const MultiPairSummary mpSummary = summarizeIndependentPairs(pairAnalyses, !indepPrep);

      nlohmann::json summaryFileJson = mpSummary.toJson();
      summaryFileJson["temperature_K"] = this->settings.temperatureK;
      summaryFileJson["external_pressure_atm"] = this->settings.externalPressureAtm;
      summaryFileJson["all_basins_preserved"] = allBasinsPreserved;
      summaryFileJson["all_com_passed"] = allComPassed;
      summaryFileJson["total_workflow_sec"] = totalWorkflowSec;
      summaryFileJson["pairs"] = pairsReportArr;
      {
        std::ofstream sumOut(this->settings.outputDirectory / "summary.json");
        sumOut << summaryFileJson.dump(2) << '\n';
      }

      firstGeometryReport["all_basins_preserved"] = allBasinsPreserved;
      pipelineReport["geometry"] = firstGeometryReport;
      if (firstPostQuenchJson.has_value())
      {
        pipelineReport["post_switch_quench"] = *firstPostQuenchJson;
      }
      pipelineReport["multi_pair_summary"] = mpSummary.toJson();
      if (numPairs > 1uz)
      {
        pipelineReport["pairs"] = pairsReportArr;
      }
      pipelineReport["workflow_timings_sec"] = {
          {"zero_kelvin_relaxation_sec", zeroKSec},       {"periodic_replication_sec", repSec},
          {"npt_cell_equilibration_sec", totalNptSec},    {"mean_cell_quench_sec", totalQuenchSec},
          {"msd_spring_calibration_sec", totalMsdSec},    {"fl_switching_md_sec", totalSwitchingSec},
          {"post_switch_quench_sec", totalPostQuenchSec}, {"geometry_diagnostics_sec", totalGeomSec},
          {"total_workflow_sec", totalWorkflowSec}};

      this->resultJson = pairAnalyses.front().toJson();
      if (numPairs > 1uz)
      {
        this->resultJson["F_COM_corrected_kJ_mol_atom"] = mpSummary.meanFCorrectedKJMolAtom;
        this->resultJson["G_COM_corrected_kJ_mol_atom"] = mpSummary.meanGCorrectedKJMolAtom;
        this->resultJson["SE_kJ_mol_atom"] =
            mpSummary.standardErrorKJMolAtom.has_value() ? nlohmann::json(*mpSummary.standardErrorKJMolAtom) : nullptr;
        this->resultJson["SE_G_kJ_mol_atom"] = mpSummary.standardErrorGKJMolAtom.has_value()
                                                   ? nlohmann::json(*mpSummary.standardErrorGKJMolAtom)
                                                   : nullptr;
        this->resultJson["pairs"] = std::move(pairsReportArr);
      }
      this->resultJson["multi_pair_summary"] = mpSummary.toJson();
      this->resultJson["mode"] = "full_pipeline";
      this->resultJson["thermostat"] =
          (swThermKind == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
      this->resultJson["msd_thermostat"] =
          (msdThermKind == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
      this->resultJson["barostat_mode"] =
          (baroKind == FLBarostatMode::FixedCell)
              ? "fixed_cell"
              : (baroKind == FLBarostatMode::Isotropic
                     ? "isotropic"
                     : (baroKind == FLBarostatMode::Anisotropic ? "anisotropic" : "triclinic"));
      this->resultJson["optimizer"] = (optKind == FLOptimizerKind::LBFGS) ? "lbfgs" : "fire";
      this->resultJson["device"] = this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU";
      this->resultJson["md_loop_seconds"] = totalSwitchingSec;
      this->resultJson["COM_every_step"] = firstComCheck.toJson();
      this->resultJson["pipeline"] = pipelineReport;
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }

    case FrenkelLaddDriverSettings::Mode::BenchmarkNVE:
    {
      FLLammpsDataFile data{};
      FLForceFieldParameters ff{};
      if (!this->settings.cifFile.empty())
      {
        FLCifBuildResult cifBuilt = loadCifWithDriverSettings(this->settings.cifFile, this->settings);
        data = std::move(cifBuilt.data);
        ff = std::move(cifBuilt.ffParams);
        if (!this->settings.dumpFile.empty() && std::filesystem::exists(this->settings.dumpFile))
        {
          applyDumpCoordinatesAndImages(data, readLammpsDumpFrame(this->settings.dumpFile));
        }
      }
      else
      {
        std::filesystem::path dataPath = this->settings.dataFile;
        std::filesystem::path dumpPath = this->settings.dumpFile;
        std::filesystem::path stylesPath = this->settings.stylesFile;
        std::filesystem::path coeffsPath = this->settings.coefficientsFile;
        if (!this->settings.referencePairDirectory.empty())
        {
          if (dataPath.empty()) dataPath = this->settings.referencePairDirectory / "switching_reference.data";
          if (dumpPath.empty()) dumpPath = this->settings.referencePairDirectory / "spring_reference.dump";
          if (stylesPath.empty()) stylesPath = this->settings.referencePairDirectory / "forcefield.styles.in";
          if (coeffsPath.empty()) coeffsPath = this->settings.referencePairDirectory / "forcefield.coefficients.in";
        }
        if (dataPath.empty() || stylesPath.empty() || coeffsPath.empty())
        {
          throw std::invalid_argument(
              "[FrenkelLadd]: BenchmarkNVE requires 'CIFFile', 'ReferencePairDirectory', or "
              "'DataFile'/'StylesFile'/'CoefficientsFile'");
        }

        data = readLammpsDataFile(dataPath);
        if (!dumpPath.empty() && std::filesystem::exists(dumpPath))
        {
          applyDumpCoordinatesAndImages(data, readLammpsDumpFrame(dumpPath));
        }
        ff = readLammpsForceFieldFiles(stylesPath, coeffsPath);
        applyTopLevelForceFieldOverrides(ff, this->settings);
      }
      FLForceFieldEvaluator evaluator(data, ff, 2.0, this->settings.numThreads);
      if (this->settings.useGPU)
      {
        attachCudaForceFieldBackend(evaluator);
      }
      FLState state = FLForceFieldEvaluator::makeInitialState(data, ff);

      const FLPureNVEBenchmarkResult nveRes =
          runPureNVEFixedCell(state, evaluator, this->settings.benchmarkSteps, this->settings.temperatureK,
                              this->settings.dtFs, this->settings.seed);
      const double eInit = nveRes.initialPEKcalMol + nveRes.initialKEKcalMol;
      const double eFinal = nveRes.finalPEKcalMol + nveRes.finalKEKcalMol;
      const double driftKJMolAtom =
          (std::abs(eFinal - eInit) * Constants::SI::kcalToKJ) / static_cast<double>(state.atoms.size());

      this->resultJson = {{"mode", "benchmark_nve"},
                          {"device", this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU"},
                          {"threads", this->settings.numThreads},
                          {"atoms", state.atoms.size()},
                          {"steps", nveRes.steps},
                          {"md_loop_seconds", nveRes.loopWallSeconds},
                          {"ms_per_step", (1000.0 * nveRes.loopWallSeconds) / static_cast<double>(nveRes.steps)},
                          {"ns_per_day", (0.0864 * this->settings.dtFs * static_cast<double>(nveRes.steps)) /
                                             std::max(1.0e-9, nveRes.loopWallSeconds)},
                          {"initial_total_energy_kcal_mol", eInit},
                          {"final_total_energy_kcal_mol", eFinal},
                          {"abs_energy_drift_kJ_mol_atom", driftKJMolAtom}};
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }
  }
}
