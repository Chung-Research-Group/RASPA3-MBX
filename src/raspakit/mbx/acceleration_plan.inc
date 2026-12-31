// Included in mbx_input.cpp after the module imports. Resolve once at startup,
// from the *declared* species, never from the instantaneous GCMC population.
//
// The plan reads the input of the system, a description of the system and the answers of a probe to its questions
// about the build, the device and the environment (mbx/system_descriptor.hpp), and nothing else. The description of
// a System and the probe that asks the engine are in mbx/acceleration_plan_system.inc. With a probe that gives its
// own answers every branch runs on a machine without a device: tests/mbx-tests/acceleration_plan.cpp.
struct MBXPlan
{
  using Descriptor = raspa_mbx::SystemDescriptor;
  using Probe = raspa_mbx::AccelerationProbe;

  bool enabled{}, strict{}, gpu{}, local{}, cache{}, full{}, esp{}, nativeClusters{}, generic{}, requireDevice{};
  bool tune{}, tunePressure{};
  // resolve() moved automatic flexible water back to the CPU: the system that was built before it follows.
  bool flexibleWaterOnCPU{};
  std::size_t steps{128}, repeats{2};
  double minGain{0.02};
  std::string solver, route;
  std::vector<std::string> automatic;
  std::vector<std::string> notes;

  void set(auto& input, const char* key, auto value)
  {
    if (input.contains(key)) return;  // Existing fine-grained overrides win.
    input[key] = value;
    automatic.emplace_back(key);
  }

  static bool flag(const auto& input, const char* key, bool fallback = false)
  {
    if (!input.contains(key)) return fallback;
    if (!input.at(key).is_boolean()) throw std::invalid_argument(std::string(key) + " must be boolean");
    return input.at(key).template get<bool>();
  }

  void prepare(auto& input, bool mc, bool framework, const Probe& probe)
  {
    const bool wantAutoTunePressure = flag(input, "MBXAutoTunePressure", false);
    const bool tuneControls = input.contains("MBXAutoTuneSteps") || input.contains("MBXAutoTuneRepeats") ||
                              input.contains("MBXAutoTuneMinGain") || wantAutoTunePressure;
    if (tuneControls && !input.contains("MBXAcceleration"))
      throw std::invalid_argument("MBXAutoTune controls require MBXAcceleration AutoTune");
    if (!(input.contains("MBXAcceleration") || input.contains("MBXDevice") ||
          input.contains("MBXElectrostatics") || input.contains("MBXPolarizationSolver") ||
          input.contains("MBXLocalUpdates") || input.contains("MBXCache"))) return;
    if (!mc)
      throw std::invalid_argument(
          "MBX acceleration settings require UseMBX and MonteCarlo or single-box MonteCarloTransitionMatrix");
    const auto choice = [&](const char* name, std::initializer_list<std::string_view> choices)
    {
      if (!input.contains(name)) return std::string(*choices.begin());
      if (input.at(name).is_string())
      {
        const auto s = input.at(name).template get<std::string>();
        for (auto c : choices) if (caseInSensStringCompare(s, std::string(c))) return std::string(c);
      }
      throw std::invalid_argument(std::string("Invalid setting for ") + name);
    };
    const auto policy = choice("MBXAcceleration", {"Auto", "AutoTune", "Strict", "Custom"});
    tune = policy == "AutoTune";
    if (!tune && tuneControls)
      throw std::invalid_argument("MBXAutoTune controls require MBXAcceleration AutoTune");
    if (tune)
    {
      tunePressure = wantAutoTunePressure;
      auto integer = [&](const char* key, std::size_t fallback, std::size_t low, std::size_t high)
      {
        if (!input.contains(key)) return fallback;
        const auto& x = input.at(key);
        if (!x.is_number_integer() || x < low || x > high)
          throw std::invalid_argument(std::format("{} must be an integer in [{}, {}]", key, low, high));
        return x.template get<std::size_t>();
      };
      steps = integer("MBXAutoTuneSteps", steps, 16, 4096);
      repeats = integer("MBXAutoTuneRepeats", repeats, 2, 4);
      if (repeats == 3) throw std::invalid_argument("MBXAutoTuneRepeats must be 2 or 4");
      if (input.contains("MBXAutoTuneMinGain"))
      {
        const auto& gain = input.at("MBXAutoTuneMinGain");
        if (!gain.is_number() || !(gain >= 0.0 && gain < 1.0))
          throw std::invalid_argument("MBXAutoTuneMinGain must be a fraction in [0, 1)");
        minGain = gain.template get<double>();
      }
    }
    if (policy == "Custom")
    {
      for (auto k : {"MBXDevice","MBXElectrostatics","MBXPolarizationSolver","MBXLocalUpdates","MBXCache"})
        if (input.contains(k)) throw std::invalid_argument("Custom requires the original individual MBX options");
      return;
    }
    enabled = true;
    strict = policy == "Strict";
    solver = choice("MBXPolarizationSolver", {"Auto", "Native", "MolecularPCG"});
    const auto device = choice("MBXDevice", {"Auto", "CPU", "CUDA"});
    const auto electrostatics = choice("MBXElectrostatics", {"PME", "ESP"});
    const bool requestedESP = flag(input, "MBXGPUCO2ESP") || flag(input, "MBXGPUWaterESP");
    esp = electrostatics == "ESP" || requestedESP;
    if (requestedESP && input.contains("MBXElectrostatics") && electrostatics == "PME")
      throw std::invalid_argument("Conflicting MBX electrostatics options");
    if ((device == "CPU" && flag(input, "MBXUseGPUPME")) ||
        (device == "CUDA" && !flag(input, "MBXUseGPUPME", true)))
      throw std::invalid_argument("MBXDevice conflicts with MBXUseGPUPME");
    const bool explicitGPU = device == "CUDA" || flag(input, "MBXUseGPUPME") || esp;
    requireDevice = explicitGPU || strict;
    gpu = device != "CPU" && flag(input, "MBXUseGPUPME", true);
    if (gpu)
    {
      // (a build with the portable device backend picks among Metal, CUDA and OpenCL; an explicit CUDA is held to)
      if (device == "CUDA") probe.requestCUDA();
      try { probe.requireDevice(); }
      catch (const std::exception& e)
      {
        if (explicitGPU || strict) throw;
        gpu = false;
        notes.emplace_back(std::string("MBXDevice Auto fell back to CPU Native MBX: ") + e.what());
      }
    }
    const bool flexible = flag(input, "MBXFlexibleWater");
    full = gpu && probe.environment("MBX_GPU_ELECTROSTATICS") &&
           (!framework || probe.environment("MBX_GPU_FRAMEWORK_FIELD")) &&
           (!flexible || flag(input, "MBXGPUFlexibleWaterElectrostatics", true));
    if (flexible && !full)
    {
      if (explicitGPU || (strict && gpu)) throw std::invalid_argument("Flexible GPU water requires MBX_GPU_ELECTROSTATICS=1");
      if (gpu)
        notes.emplace_back("MBXDevice Auto kept flexible water on CPU Native MBX: the full CUDA water electrostatics "
                           "needs MBX_GPU_ELECTROSTATICS=1");
      gpu = false;
    }
    if (esp && !full)
      throw std::invalid_argument("Requested electrostatics requires the full CUDA path and corresponding environment");
    cache = choice("MBXCache", {"Auto", "Off"}) != "Off";
    local = flag(input, "MBXLocalUpdates", cache);
    set(input, "MBXUseGPUPME", gpu);
    if (flexible) set(input, "MBXGPUFlexibleWaterElectrostatics", full);
    set(input, "MBXReuseStateEnergy", cache);
    if (framework)
    {
      set(input, "MBXCacheFrameworkField", cache);
      set(input, "MBXReuseFrameworkSiteFields", cache && flag(input, "MBXCacheFrameworkField"));
    }
  }

  void selectFramework(auto& input, const Descriptor& d, const Probe& probe, bool doMD)
  {
    if (!enabled) return;
    // Local host MC evaluates one atom per trial: keep its CPU evaluator. HMC requires the CUDA evaluator.
    if (!doMD) return;
    const bool uffGPU = gpu && probe.hostIntegrator();
    if (uffGPU) set(input, "MBXGPUFrameworkInternal", true);
    set(input, "MBXHMCReuseUFFEnergy", true);
    set(input, "MBXHMCRollback", true);
    if (cache)
    {
      set(input, "MBXHMCDeferEwald", true);
      set(input, "MBXHMCDeferBareHost", true);
    }
    if (uffGPU)
    {
      set(input, "MBXGPUJointIntegration", true);
      if (!d.hostGuestLog)
        set(input, "MBXGPUHMCHostGuest", true);
      else
        notes.emplace_back(
            "MBXGPUHMCHostGuest kept false in Auto: PrintHostGuestTerms requires CPU radial endpoint pairs");
    }
  }

  void selectTrials(auto& input, const Descriptor& d)
  {
    if (!gpu || d.externalField || (d.framework && !d.frameworkRigid)) return;
    const bool keepDirectPairs = d.hostGuestLog;
    // Enable the backend for the system if any trial can use it. The scoring path
    // rechecks each actual component and box, also after an NPT volume change.
    bool trialGPU = false;
    for (const auto& c : d.trials)
    {
      if (!c.deviceCompatible) continue;
      if (c.gridded) continue;
      if (d.framework && !keepDirectPairs) set(input,"MBXGPUFrameworkPairDifference",true);
      if (!c.usesCBMC) continue;
      if (!keepDirectPairs) trialGPU = true;
      if (c.rigidCO2) set(input,"MBXParallelCO2CBMC",true);
    }
    if (keepDirectPairs)
    {
      notes.emplace_back(
          "MBXGPUFrameworkPairDifference and MBXGPUCBMCTrialEnergies kept false in Auto: "
          "PrintHostGuestTerms requires direct CPU framework pair decomposition");
      return;
    }
    if (!trialGPU) return;
    set(input,"MBXGPUCBMCTrialEnergies",true);
    if (flag(input,"MBXGPUCBMCTrialEnergies"))
    {
      set(input,"MBXGPUCBMCBufferedTransfers",true);
      set(input,"MBXGPUCBMCReusePacking",true);
    }
  }

  void resolve(auto& input, const Descriptor& d, const Probe& probe)
  {
    if (!enabled) return;
    const bool tmmc = d.transitionMatrix, binaryRestart = d.binaryRestart;
    const bool single = d.single();
    const bool framework = d.framework;
    const bool flexible = flag(input, "MBXFlexibleWater");
    const auto model = d.model;
    // An empty adsorption box can acquire this species on the first insertion.
    const auto n = std::max(std::size_t{1}, d.molecules);
    const bool wantBulkCO2 = flag(input, "MBXGPUBulkCO2Electrostatics");
    if (wantBulkCO2 &&
        (framework || d.externalField || !single || !model.carbonDioxide() || !d.guestRigid))
      throw std::invalid_argument(
          "MBXGPUBulkCO2Electrostatics requires single-component rigid CO2 or co2cm590 in a bulk box");
    if (wantBulkCO2 && (flag(input, "MBXMolecularPCG") || !gpu))
      throw std::invalid_argument(
          "MBXGPUBulkCO2Electrostatics requires CUDA execution and conflicts with generic MBXMolecularPCG");
    const auto cap = raspa_mbx::electrostaticsCapabilities(model, n, framework, wantBulkCO2);
    const bool compatible = single && (!framework || (d.frameworkRigid && flag(input,"MBXCacheFrameworkField"))) &&
                            (d.guestRigid || flexible) && flag(input, "MBXMutualInduction", true);
    // The automatic bulk preset uses fixed-population caches. Only the
    // framework preset selects the insertion/deletion cache policy.
    const bool frameworkWater = framework && model.water;
    const bool variableBulkWater = cap.water && !framework && (tmmc || d.guestSwappable);
    // The water kernel also accepts the same site fields from the CPU cache.
    const bool solverGPU = full || (frameworkWater && gpu && probe.environment("MBX_GPU_ELECTROSTATICS"));
    const bool exactGPU = !flag(input, "MBXMolecularPCG") && solverGPU && compatible && !variableBulkWater &&
                          (cap.water || cap.carbonDioxide()) &&
                          probe.dedicatedElectrostatics(framework, cap.cm590, frameworkWater, cap.bulkCO2);
    const bool polarization = flag(input, "MBXPolarization", true);
    if (!polarization && !exactGPU)
      throw std::invalid_argument(
          "MBXPolarization=false requires dedicated framework CO2 CUDA PME with MBXCacheFrameworkField, "
          "MBX_GPU_ELECTROSTATICS=1 and MBX_GPU_FRAMEWORK_FIELD=1.");
    if (wantBulkCO2 && !exactGPU)
      throw std::invalid_argument(
          "MBXGPUBulkCO2Electrostatics requires MBX_GPU_ELECTROSTATICS=1, mutual induction and compatible built-in CO2 PME settings");
    if (flexible && gpu && !exactGPU)
    {
      if (requireDevice) throw std::invalid_argument("This flexible water configuration has no full CUDA implementation");
      input["MBXUseGPUPME"] = false;
      input["MBXGPUFlexibleWaterElectrostatics"] = false;
      gpu = false;
      flexibleWaterOnCPU = true;
    }
    generic = !exactGPU;
    if (gpu && local && probe.reciprocalDispersion())
      set(input,"MBXGPUReciprocalDispersion",true);
    if (strict && gpu && !exactGPU) throw std::invalid_argument("No dedicated CUDA electrostatics for this system");
    // A full CUDA kernel is optional. Generic molecular PCG preconditions
    // the actual MBX operator, including virtual sites and exclusions.
    const bool nativePCG = solver == "MolecularPCG" && !exactGPU;
    if ((nativePCG && !flag(input, "MBXMolecularPCG", true)) ||
        (solver == "Native" && flag(input, "MBXMolecularPCG")))
      throw std::invalid_argument("Conflicting molecular polarization solver switches");
    if (nativePCG) set(input, "MBXMolecularPCG", true);
    const bool wantPCG =
        polarization && exactGPU && (solver == "MolecularPCG" || (solver == "Auto" && cap.defaultPCG()));
    const bool pcg = flag(input, "MBXGPUInductionMolecularPCG", wantPCG);
    if ((solver != "Auto" && pcg != wantPCG) || (pcg && !(exactGPU && cap.molecularPCG)))
      throw std::invalid_argument("Requested molecular PCG is unavailable or conflicts with the explicit solver");
    // (water ESP with an external field too: its pressure estimator refuses the field, see System::validateMBX)
    if (esp && (!exactGPU || !cap.supportsESP(pcg) || (cap.water && d.externalField)))
      throw std::invalid_argument("Requested ESP is unsupported for the model, ensemble or solver");
    if (input.contains("MBXElectrostatics") || esp)
    {
      const char* key = cap.water ? "MBXGPUWaterESP" : "MBXGPUCO2ESP";
      if (flag(input,key,esp) != esp) throw std::invalid_argument("Conflicting ESP switch");
      set(input,key,esp);
    }
    nativeClusters = local && single && !model.known() && d.guestRigid &&
                     flag(input, "MBXMixtureClusterCache", true);
    route = !gpu ? "Native MBX" : !exactGPU ? "Native MBX + eligible reciprocal PME" :
            frameworkWater ? "Water in framework CUDA" : cap.water ? "Water CUDA" :
            cap.bulkCO2 ? "Bulk CO2 CUDA" : "Framework guest CUDA";
    if (exactGPU) route += esp ? " ESP" : " PME";
    if (!polarization) route += " (permanent electrostatics only)";
    if (flag(input, "MBXMolecularPCG")) route += " + molecular PCG";
    if (!local)
    {
      for (auto k : {"MBXLocalWaterClusters", "MBXLocalCO2Clusters", "MBXWaterTrimerCache"})
        set(input,k,false);
    }
    // Classical trial scoring does not depend on the MBX induction solver.
    selectTrials(input, d);
    if (!exactGPU) return;
    const auto enable = [&](std::initializer_list<const char*> keys)
    {
      for (auto key : keys) set(input, key, true);
    };
    set(input,"MBXGPUInductionMolecularPCG",pcg);
    const bool rigidBulkWater = cap.water && !framework && !flexible && !variableBulkWater && pcg;
    // Continuations inherit the pressure estimator and PCG schedule from the archive.
    // In particular, never inject the earlier two-iteration poll into a saved device loop.
    const bool restorePCGSchedule = binaryRestart && pcg;
    if (!frameworkWater && (pcg || cap.cm590))
    {
      enable({"MBXGPUInductionStreamOverlap", "MBXGPUInductionGraph"});
      if (rigidBulkWater && !binaryRestart && !strict && !esp && !d.externalField &&
          d.blockLength == 0 && !flag(input,"MBXBlockGuestEwald") &&
          !flag(input,"MBXGPUFP32DefectCorrection") && !flag(input,"MBXGPUHylleraasEnergy"))
      {
        if (cache && flag(input,"MBXReuseStateEnergy") && d.tightDipoleTolerance) enable({"MBXGPUInductionWarmStart"});
        if (!d.anisotropicVolumeMoves)
          enable({"MBXGPURigidWaterPressureVirial"});
        if (flag(input,"MBXGPUInductionGraph") && flag(input,"MBXGPUInductionConditionalGraph",true) &&
            flag(input,"MBXGPUInductionDeviceConvergence",true) && !flag(input,"MBXGPUInductionBatchedChecks") &&
            (!input.contains("MBXGPUInductionPollInterval") || input.at("MBXGPUInductionPollInterval") == 0) &&
            !probe.environment("MBX_PROFILE_INDUCTION_STREAMS") && probe.conditionalWaterGraph())
        {
          enable({"MBXGPUInductionConditionalGraph", "MBXGPUInductionDeviceConvergence"});
          set(input,"MBXGPUInductionPollInterval",0);
          set(input,"MBXGPUInductionBatchedChecks",false);
        }
      }
      if (rigidBulkWater && !binaryRestart && !strict && esp && !d.externalField &&
          d.blockLength == 0 && !flag(input,"MBXBlockGuestEwald") &&
          !flag(input,"MBXGPUFP32DefectCorrection") && !flag(input,"MBXGPUHylleraasEnergy"))
      {
        if (cache && flag(input,"MBXReuseStateEnergy") && d.tightDipoleTolerance) enable({"MBXGPUInductionWarmStart"});
        const bool positivePoll =
            input.contains("MBXGPUInductionPollInterval") &&
            (!input.at("MBXGPUInductionPollInterval").is_number_integer() ||
             input.at("MBXGPUInductionPollInterval").is_boolean() ||
             input.at("MBXGPUInductionPollInterval").template get<int>() != 0);
        if (!positivePoll && !flag(input,"MBXGPUInductionBatchedChecks") &&
            flag(input,"MBXGPUInductionDeviceConvergence",true))
        {
          enable({"MBXGPUInductionDeviceConvergence"});
          set(input,"MBXGPUInductionPollInterval",0);
        }
      }
      if (pcg && !flexible && !flag(input,"MBXGPUInductionBatchedChecks") && !restorePCGSchedule &&
          !flag(input,"MBXGPUInductionDeviceConvergence") && !flag(input,"MBXGPUInductionConditionalGraph"))
        set(input,"MBXGPUInductionPollInterval",2);
      if ((framework || cap.bulkCO2) && flag(input,"MBXGPUInductionGraph")) enable({"MBXGPUInductionGraphReuse"});
    }
    if (cap.carbonDioxide())
    {
      // The permanent charge kernel uses the same three-site Thole damping table.
      enable({"MBXGPUCO2DampingTable"});
      if (!polarization) enable({"MBXGPUCO2SplineReuse"});
      if (pcg) enable({"MBXGPUCO2PCGFusion"});
    }
    if (cap.water && !frameworkWater && pcg)
    {
      const bool polling = input.contains("MBXGPUInductionPollInterval") && input.at("MBXGPUInductionPollInterval") != 0;
      enable({"MBXGPUInductionGeometryGuess","MBXGPUWaterDampingTable","MBXGPUPrelayoutInfluence"});
      if (cache) enable({"MBXGPUWaterPairTensorReuse"});
      if (flexible)
      {
        if (esp) enable({"MBXGPUFlexibleWaterPressureVirial"});
        // As for rigid water: only a fresh run with a known tight dipole tolerance opts in. Strict selects
        // the dedicated device route, not a tolerance-dependent initial iterate. A continuation inherits the
        // archived choice instead of a new automatic request (see MBXRestart).
        if (cache && !binaryRestart && flag(input,"MBXReuseStateEnergy") && d.tightDipoleTolerance)
          enable({"MBXGPUInductionWarmStart"});
        if (!restorePCGSchedule && !polling && !flag(input,"MBXGPUInductionBatchedChecks"))
          enable({"MBXGPUInductionDeviceConvergence"});
      }
      if (!restorePCGSchedule && !polling && !flag(input,"MBXGPUInductionDeviceConvergence") &&
          !flag(input,"MBXGPUInductionConditionalGraph"))
        enable({"MBXGPUInductionBatchedChecks"});
      // Fixed-population rigid water uses the same GPU field and PCG kernels.
      if (!variableBulkWater && !flag(input, "MBXBlockGuestEwald"))
      {
        if (flag(input,"MBXGPUInductionStreamOverlap")) enable({"MBXGPUWaterPMEFirst"});
        enable({"MBXGPUWaterPolarizableSitesOnly","MBXGPUWaterPCGFusion","MBXGPUOptimizedPMEInterpolation"});
        if (cache && flag(input,"MBXGPUWaterPairTensorReuse")) enable({"MBXGPUWaterPermanentPairReuse"});
        if (cache && flag(input,"MBXGPUWaterPermanentPairReuse")) enable({"MBXGPUWaterIncrementalField"});
      }
    }
    if (!local) return;
    if (frameworkWater)
    {
      if (flag(input,"MBXMixtureClusterCache") || flag(input,"MBXGPUGeneratedPIPs")) return;
      enable({"MBXGPUAcceptedDimerCache"});
      // Only the dispersion delta is selected for new rigid-framework water runs.
      // Keep archived choices on restart. Tensor and cell-list reuse remain opt-in.
      if (!strict && !tune && !binaryRestart && !flexible && !input.contains("MBXFrameworkTopology") &&
          probe.dispersionBase())
        enable({"MBXGPULocalRealSpaceDispersion"});
    }
    else
      enable({"MBXLocalMonomerEnergy","MBXGPUAcceptedDimerCache","MBXGPULocalRealSpaceDispersion"});
    if (flag(input,"MBXGPUAcceptedDimerCache"))
    {
      enable({"MBXGPUDimerList"});
      if (!flexible) enable({"MBXDimerLinearSearch"});
      if (flag(input,"MBXGPUDimerList") && !flag(input,"MBXGPUIncrementalDimerSum") &&
          !flag(input,"MBXGPUCompactDimerList")) enable({"MBXGPUFusedDimerRows"});
    }
    if (cap.carbonDioxide())
    {
      enable({"MBXLocalCO2Clusters"});
      if (cap.co2 && flag(input,"MBXLocalCO2Clusters")) enable({"MBXGPUCO2Trimers"});
      // co2cm590 has no 3B polynomial. Standard CO2 returns 3B through the device trimer ledger.
      if (flag(input,"MBXGPUFusedDimerRows") && flag(input,"MBXGPULocalRealSpaceDispersion") &&
          flag(input,"MBXGPUReciprocalDispersion") && flag(input,"MBXLocalMonomerEnergy") &&
          (cap.cm590 || flag(input,"MBXGPUCO2Trimers")))
        enable({"MBXGPUPackedTermResults"});
      return;
    }
    if (!flexible && flag(input,"MBXGPUAcceptedDimerCache")) enable({"MBXDimerModelCutoff"});
    // (not with an external field, as for the options above: the input refuses the rebuilds with one, and set here
    // without the test a run with a field that asked for nothing of the kind stopped at its configuration)
    if (rigidBulkWater && !binaryRestart && esp && !d.externalField &&
        flag(input,"MBXGPULocalRealSpaceDispersion") && !input.contains("MBXGPURigidWaterDispersionRebuilds"))
    {
      if (probe.waterDispersionBase())
        set(input, "MBXGPURigidWaterDispersionRebuilds", true);
      else
        notes.emplace_back(
            "MBXGPURigidWaterDispersionRebuilds kept false in Auto: full-state GPU dispersion base is unavailable "
            "for this companion or cell");
    }
    if (flexible) enable({"MBXAcceptedDimerCache", "MBXLocalRealSpaceDispersion"});
    enable({"MBXLocalWaterClusters"});
    if (flag(input,"MBXLocalWaterClusters")) enable({"MBXWaterTrimerCache"});
    if (flag(input,"MBXWaterTrimerCache")) enable({"MBXGPUWaterTrimers"});
    if (flag(input,"MBXGPUWaterTrimers"))
    {
      enable({"MBXWaterTrimerIncidentList","MBXGPUWaterTrimerParallelPIP"});
      if (!frameworkWater && flag(input,"MBXGPUFusedDimerRows") && flag(input,"MBXGPULocalRealSpaceDispersion") &&
          flag(input,"MBXGPUReciprocalDispersion")) enable({"MBXGPUPackedTermResults"});
    }
    if (!frameworkWater && pcg && flag(input,"MBXGPUFusedDimerRows"))
    {
      enable({"MBXGPUWaterDimerWarps"});
      if (flag(input,"MBXGPUPackedTermResults") && flag(input,"MBXGPUWaterTrimers")) enable({"MBXGPUWaterConcurrentPIP"});
    }
  }
};
