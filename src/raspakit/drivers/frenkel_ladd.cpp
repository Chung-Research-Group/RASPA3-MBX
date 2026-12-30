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
  // Top-level simulation.json Cutoff / MixingRule / ShiftPotential override any defaults inside FitFile/ForceFieldFile.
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
  opts.overrides = std::move(mergedOverrides);
  return FrenkelLadd::buildFrameworkFromCIF(cifPath, opts);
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

FrenkelLaddDriverSettings FrenkelLaddDriver::parseSettingsJson(const nlohmann::json& flBlock,
                                                               const std::filesystem::path& baseDirectory)
{
  if (!flBlock.is_object())
  {
    throw std::invalid_argument("[FrenkelLadd]: 'FrenkelLadd' configuration must be a JSON object");
  }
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
  if (flBlock.contains("ReferencePairDirectory"))
  {
    cfg.referencePairDirectory =
        resolveRelativePath(baseDirectory, flBlock.at("ReferencePairDirectory").get<std::string>());
  }
  if (flBlock.contains("OutputDirectory"))
  {
    cfg.outputDirectory = resolveRelativePath(baseDirectory, flBlock.at("OutputDirectory").get<std::string>());
  }

  if (flBlock.contains("Temperature")) cfg.temperatureK = flBlock.at("Temperature").get<double>();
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
      if (!cfg.modelExplicitlySet)
      {
        cfg.model = std::string(FrenkelLadd::kProjectedLangevinModelId);
      }
    }
    else
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unknown Thermostat '{}' (expected GlobalCSVR or ProjectedLangevin)", thStr));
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
      if (this->settings.pairDirectory.empty())
      {
        throw std::invalid_argument("[FrenkelLadd]: Replay mode requires 'PairDirectory'");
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
      FLSwitchingSettings swSettings{};
      swSettings.temperatureK = this->settings.temperatureK;
      swSettings.dtFs = this->settings.dtFs;
      swSettings.tauThermostatFs = this->settings.tauThermostatFs;
      swSettings.endpointEquilibrationSteps =
          stepsFromPs(this->settings.endpointEqPs, this->settings.dtFs, "EndpointEquilibrationPs");
      swSettings.switchStepsEach =
          stepsFromPs(this->settings.switchPsEach, this->settings.dtFs, "SwitchDurationPsEach");
      swSettings.seed = this->settings.seed;
      swSettings.runPostSwitchQuench = this->settings.runPostSwitchQuench;
      swSettings.numThreads = this->settings.numThreads;
      swSettings.useGPU = this->settings.useGPU;
      swSettings.thermostat =
          (this->settings.thermostatKind == 1) ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;
      swSettings.optimizer = (this->settings.optimizerKind == 1) ? FLOptimizerKind::LBFGS : FLOptimizerKind::FIRE;
      swSettings.model = this->settings.model;

      const FLSwitchingRunOutput out = runFixedCellSwitchingFromStoredReference(
          this->settings.referencePairDirectory, this->settings.outputDirectory, swSettings);
      this->resultJson = out.analysis.toJson();
      this->resultJson["mode"] = "fixed_cell_switching_from_reference";
      this->resultJson["thermostat"] =
          (swSettings.thermostat == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
      this->resultJson["optimizer"] = (swSettings.optimizer == FLOptimizerKind::LBFGS) ? "lbfgs" : "fire";
      this->resultJson["device"] = this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU";
      this->resultJson["md_loop_seconds"] = out.mdLoopWallSeconds;
      if (out.postSwitchQuench.has_value())
      {
        this->resultJson["post_switch_quench"] = out.postSwitchQuench->toJson();
      }
      this->resultJson["COM_every_step"] = out.comCheck.toJson();
      std::cout << this->resultJson.dump(2) << '\n';
      break;
    }

    case FrenkelLaddDriverSettings::Mode::FullPipeline:
    {
      const auto workflowStart = std::chrono::steady_clock::now();
      std::filesystem::create_directories(this->settings.outputDirectory);
      const std::filesystem::path staticDir = this->settings.outputDirectory / "static";
      const std::filesystem::path pairDir = this->settings.outputDirectory / "pair1";
      std::filesystem::create_directories(staticDir);

      FLLammpsDataFile currentData{};
      FLForceFieldParameters ff{};
      nlohmann::json pipelineReport{};

      if (!this->settings.cifFile.empty())
      {
        FLCifBuildResult cifBuilt = loadCifWithDriverSettings(this->settings.cifFile, this->settings);
        currentData = std::move(cifBuilt.data);
        ff = std::move(cifBuilt.ffParams);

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
      }

      const FLOptimizerKind optKind =
          (this->settings.optimizerKind == 1) ? FLOptimizerKind::LBFGS : FLOptimizerKind::FIRE;

      nlohmann::json geometryReport{};
      double zeroKSec = 0.0;
      double repSec = 0.0;

      if (this->settings.runZeroKelvinRelaxation)
      {
        FLZeroKelvinRelaxationSummary minRes = relaxZeroKelvinStructureAndCell(
            currentData, ff, staticDir, 10uz, 32uz, this->settings.numThreads, this->settings.useGPU, optKind);
        zeroKSec = minRes.wallSeconds;
        pipelineReport["zero_kelvin_relaxation"] = minRes.toJson();
        geometryReport["static_0K"] = assessStructureContacts(minRes.minimumData).toJson();
        currentData = std::move(minRes.minimumData);
      }

      std::size_t nrep = this->settings.nrepOverride.value_or(1);
      if (this->settings.runExplicitReplication)
      {
        const auto repStart = std::chrono::steady_clock::now();
        const FLReplicationPlan plan = chooseSupercellReplicas(currentData.cell, currentData.atoms.size());
        FLReplicationEquivalence repRes = replicatePeriodicGraphExplicit(
            currentData, ff, plan.factors, staticDir, this->settings.numThreads, this->settings.useGPU);
        repSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - repStart).count();
        nrep = repRes.plan.nrep;
        pipelineReport["replication"] = repRes.toJson();
        currentData = std::move(repRes.replicatedData);
      }

      FLThermalPreparationSettings prepSettings{};
      prepSettings.temperatureK = this->settings.temperatureK;
      prepSettings.dtFs = this->settings.dtFs;
      prepSettings.tauThermostatFs = this->settings.tauThermostatFs;
      prepSettings.tauBarostatFs = this->settings.tauBarostatFs;
      prepSettings.nptEquilibrationSteps =
          stepsFromPs(this->settings.nptPsEach, this->settings.dtFs, "NPTDurationPsEach");
      prepSettings.nptAveragingSteps = prepSettings.nptEquilibrationSteps;
      prepSettings.msdEquilibrationSteps =
          stepsFromPs(this->settings.msdPsEach, this->settings.dtFs, "MSDDurationPsEach");
      prepSettings.msdAveragingSteps = prepSettings.msdEquilibrationSteps;
      prepSettings.seed = this->settings.seed;
      prepSettings.nrep = nrep;
      prepSettings.numThreads = this->settings.numThreads;
      prepSettings.useGPU = this->settings.useGPU;
      prepSettings.optimizer = optKind;

      FLThermalPreparationOutput prepOut = prepareThermalCellAndSprings(currentData, ff, prepSettings, pairDir);
      pipelineReport["thermal_preparation"] = prepOut.toJson();

      FLSwitchingSettings swSettings{};
      swSettings.temperatureK = this->settings.temperatureK;
      swSettings.dtFs = this->settings.dtFs;
      swSettings.tauThermostatFs = this->settings.tauThermostatFs;
      swSettings.endpointEquilibrationSteps =
          stepsFromPs(this->settings.endpointEqPs, this->settings.dtFs, "EndpointEquilibrationPs");
      swSettings.switchStepsEach =
          stepsFromPs(this->settings.switchPsEach, this->settings.dtFs, "SwitchDurationPsEach");
      swSettings.seed = this->settings.seed;
      swSettings.runPostSwitchQuench = this->settings.runPostSwitchQuench;
      swSettings.numThreads = this->settings.numThreads;
      swSettings.useGPU = this->settings.useGPU;
      swSettings.thermostat =
          (this->settings.thermostatKind == 1) ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;
      swSettings.optimizer = optKind;
      swSettings.model = this->settings.model;

      FLForceFieldEvaluator swEvaluator(prepOut.switchingReferenceData, ff, 2.0, this->settings.numThreads);
      if (this->settings.useGPU)
      {
        attachCudaForceFieldBackend(swEvaluator);
      }
      const FLSwitchingRunOutput swOut =
          runFixedCellSwitching(prepOut.anchoredSwitchingState, swEvaluator, prepOut.einsteinAnchor, swSettings,
                                pairDir, &prepOut.switchingReferenceData);

      const auto geomStart = std::chrono::steady_clock::now();
      const FLContactDiagnostics thermalRefContacts = assessStructureContacts(prepOut.switchingReferenceData);
      geometryReport["thermal_reference"] = thermalRefContacts.toJson();
      geometryReport["thermal_reference_PE_kcal_mol"] = prepOut.meanCellFireSummary.finalPEKcalMol;
      if (swOut.postSwitchQuench.has_value())
      {
        FLLammpsDataFile quenchedData = prepOut.switchingReferenceData;
        quenchedData.cell = prepOut.anchoredSwitchingState.cell;
        quenchedData.atoms = prepOut.anchoredSwitchingState.atoms;
        const FLContactDiagnostics postContacts = assessStructureContacts(quenchedData);
        const double dUBasinKJMolAtom =
            (std::abs(swOut.postSwitchQuench->finalPEKcalMol - prepOut.meanCellFireSummary.finalPEKcalMol) *
             Constants::SI::kcalToKJ) /
            static_cast<double>(quenchedData.atoms.size());
        geometryReport["post_switch_quenched"] = postContacts.toJson();
        geometryReport["post_switch_quenched_PE_kcal_mol"] = swOut.postSwitchQuench->finalPEKcalMol;
        geometryReport["basin_recovery_abs_dU_kJ_mol_atom"] = dUBasinKJMolAtom;
        geometryReport["basin_preserved"] = (!postContacts.contactFlag && dUBasinKJMolAtom < 0.05);
      }
      {
        std::ofstream geomOut(pairDir / "geometry.json");
        geomOut << geometryReport.dump(2) << '\n';
      }
      const double geomSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - geomStart).count();
      const double postQuenchSec = swOut.postSwitchQuench.has_value() ? swOut.postSwitchQuench->wallSeconds : 0.0;
      const double totalWorkflowSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - workflowStart).count();

      pipelineReport["geometry"] = geometryReport;
      if (swOut.postSwitchQuench.has_value())
      {
        pipelineReport["post_switch_quench"] = swOut.postSwitchQuench->toJson();
      }
      pipelineReport["workflow_timings_sec"] = {{"zero_kelvin_relaxation_sec", zeroKSec},
                                                {"periodic_replication_sec", repSec},
                                                {"npt_cell_equilibration_sec", prepOut.nptWallSeconds},
                                                {"mean_cell_quench_sec", prepOut.quenchWallSeconds},
                                                {"msd_spring_calibration_sec", prepOut.msdWallSeconds},
                                                {"fl_switching_md_sec", swOut.mdLoopWallSeconds},
                                                {"post_switch_quench_sec", postQuenchSec},
                                                {"geometry_diagnostics_sec", geomSec},
                                                {"total_workflow_sec", totalWorkflowSec}};

      this->resultJson = swOut.analysis.toJson();
      this->resultJson["mode"] = "full_pipeline";
      this->resultJson["thermostat"] =
          (swSettings.thermostat == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
      this->resultJson["optimizer"] = (swSettings.optimizer == FLOptimizerKind::LBFGS) ? "lbfgs" : "fire";
      this->resultJson["device"] = this->settings.useGPU ? std::format("CUDA ({})", cudaGpuStatusString()) : "CPU";
      this->resultJson["md_loop_seconds"] = swOut.mdLoopWallSeconds;
      this->resultJson["COM_every_step"] = swOut.comCheck.toJson();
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
