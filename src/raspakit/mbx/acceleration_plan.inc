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
  // The switches of the dedicated route that the plan left off, under the requirement that did not hold. A switch
  // that the input sets, either way, is not listed.
  struct LeftOff
  {
    std::string why;
    std::vector<std::string> switches;
  };
  std::vector<LeftOff> leftOff;
  // Why a system that runs on the device has no dedicated route, and why the full device electrostatics are not
  // selected for it.
  std::string routeWhy;
  const char* fullWhy{};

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
    // (three steps for the reason below; the questions and their order are those of one condition)
    const bool guestOnDevice = gpu && probe.environment("MBX_GPU_ELECTROSTATICS");
    const bool hostOnDevice = guestOnDevice && (!framework || probe.environment("MBX_GPU_FRAMEWORK_FIELD"));
    full = hostOnDevice && (!flexible || flag(input, "MBXGPUFlexibleWaterElectrostatics", true));
    if (gpu && !full)
      fullWhy = !guestOnDevice ? "MBX_GPU_ELECTROSTATICS is not 1"
                : !hostOnDevice ? "MBX_GPU_FRAMEWORK_FIELD is not 1"
                                : "the device electrostatics of flexible water are off (MBXGPUFlexibleWaterElectrostatics)";
    if (flexible && !full)
    {
      if (explicitGPU || (strict && gpu)) throw std::invalid_argument("Flexible GPU water requires MBX_GPU_ELECTROSTATICS=1");
      if (gpu)
      {
        notes.emplace_back("MBXDevice Auto kept flexible water on CPU Native MBX: the full CUDA water electrostatics "
                           "needs MBX_GPU_ELECTROSTATICS=1");
        // The reason of the report, as when the plan finds the dedicated route missing later.
        routeWhy = std::string(fullWhy) + " (flexible water then runs on the CPU)";
      }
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


  // ---- The registry of the automatic switches of a dedicated device route ----------------------------------------
  //
  // A row is a switch, the value that the plan gives it, the gate it stands under and its own requirements. A gate
  // is a list of requirements that several rows share, under another gate. A requirement is asked once: those of
  // a gate when the first row under it is reached, those of a row when the row is reached, each list in its
  // order and only as far as the first requirement that does not hold, and never when a gate above does not hold.
  // The questions therefore come in the order of the table, and a switch that needs something of the device asks
  // for it last. A row is written when all of that holds and the input does not set the key. To add a switch, add
  // a row; tools/mbx/audit_acceleration.py reads this table.

  // What a requirement may read.
  struct Facts
  {
    const MBXPlan& plan;
    const Descriptor& d;
    const Probe& probe;
    raspa_mbx::ElectrostaticsCapabilities cap{};
    bool framework{}, flexible{}, frameworkWater{}, variableBulkWater{}, polarization{}, pcg{};
    // Rigid bulk water with a fixed number of molecules and molecular PCG on the device.
    bool rigidBulkWater{};
    // A continuation inherits the pressure estimator and the PCG schedule from the archive. In particular, never
    // inject the earlier two-iteration poll into a saved device loop.
    bool restorePCGSchedule{};
    // The input as the plan has left it so far: a boolean option with the value of an absent one, and whether a
    // key is there.
    std::function<bool(const char*, bool)> option;
    std::function<bool(const char*)> contains;
    // MBXGPUInductionPollInterval, read in the three ways of the presets: absent or equal to 0; present and
    // anything but the integer 0; present and not equal to 0.
    std::function<bool()> pollAbsentOrZero, pollAsked, polling;

    bool on(const char* key) const { return option(key, false); }
    bool unlessOff(const char* key) const { return option(key, true); }
  };

  struct Need
  {
    const char* why;  // for the user, when it does not hold
    bool (*holds)(const Facts&);
    const char* note{};  // a note of the plan as well, when it does not hold
    // The requirement says which species or kind of run a switch is for (water or carbon dioxide, rigid or
    // flexible, PME or ESP). A switch outside its scope is not reported as left off. A scope reads the facts and
    // whether a key is there, never an option or the probe, so it can be asked out of turn.
    bool scope{};
    // The switch that stands in the place of this one. When the plan itself selected it, there is nothing to
    // report; when the input set it, there is.
    const char* rival{};
  };
  static constexpr Need only(const char* what, bool (*holds)(const Facts&)) { return {what, holds, nullptr, true}; }
  static constexpr Need unless(const char* rival, const char* why, bool (*holds)(const Facts&))
  {
    return {why, holds, nullptr, false, rival};
  }

  enum class G : std::size_t
  {
    Always,
    BulkScheduling,
    FreshRigidBulkWater,
    RigidBulkPME,
    ConditionalGraph,
    RigidBulkESP,
    CarbonDioxide,
    BulkWaterPCG,
    FlexibleBulkWater,
    FixedBulkWater,
    Local,
    OwnLedger,
    DimerCache,
    LocalCO2,
    LocalWater,
    WaterTrimers,
    WaterDimerRows,
    Count
  };

  struct Gate
  {
    G gate;
    G above;
    std::vector<Need> needs;
  };

  struct Row
  {
    const char* key;
    int value;  // On, Off, or the interval for MBXGPUInductionPollInterval
    G gate;
    std::vector<Need> needs{};
  };
  static constexpr int On = -1, Off = -2;

  static constexpr const char* continuation = "a binary continuation keeps the choices of its checkpoint";

  static const std::vector<Gate>& gates()
  {
    using F = const Facts&;
    static const char* const hostWater = "not selected automatically for water in a framework";
    static const std::vector<Gate> table = {
        {G::Always, G::Always, {}},
        // The scheduling of the induction solve on the device.
        {G::BulkScheduling, G::Always,
         {{hostWater, [](F f) { return !f.frameworkWater; }},
          {"needs molecular PCG on the device, or the native CG of co2cm590", [](F f) { return f.pcg || f.cap.cm590; }}}},
        // A new run of rigid bulk water with a fixed number of molecules. Its schedules depend on the accepted
        // state or on a known tolerance, so nothing else that changes the solve may be on.
        {G::FreshRigidBulkWater, G::BulkScheduling,
         {only("rigid water", [](F f) { return f.cap.water && !f.flexible; }),
          {"bulk water with a fixed number of molecules and molecular PCG only", [](F f) { return f.rigidBulkWater; }},
          {continuation, [](F f) { return !f.d.binaryRestart; }},
          {"Strict takes the dedicated route without schedules that depend on the state or on a tolerance",
           [](F f) { return !f.plan.strict; }},
          {"not with an external field", [](F f) { return !f.d.externalField; }},
          {"not with an induction block (MBXCBMCBlockLength)", [](F f) { return f.d.blockLength == 0; }},
          {"not with MBXBlockGuestEwald", [](F f) { return !f.on("MBXBlockGuestEwald"); }},
          {"not with MBXGPUFP32DefectCorrection", [](F f) { return !f.on("MBXGPUFP32DefectCorrection"); }},
          {"not with MBXGPUHylleraasEnergy", [](F f) { return !f.on("MBXGPUHylleraasEnergy"); }}}},
        {G::RigidBulkPME, G::FreshRigidBulkWater,
         {only("PME electrostatics: ESP has its own schedule", [](F f) { return !f.plan.esp; })}},
        {G::ConditionalGraph, G::RigidBulkPME,
         {{"needs MBXGPUInductionGraph", [](F f) { return f.on("MBXGPUInductionGraph"); }},
          {"MBXGPUInductionConditionalGraph is off in the input",
           [](F f) { return f.unlessOff("MBXGPUInductionConditionalGraph"); }},
          {"MBXGPUInductionDeviceConvergence is off in the input",
           [](F f) { return f.unlessOff("MBXGPUInductionDeviceConvergence"); }},
          unless("MBXGPUInductionBatchedChecks", "not with MBXGPUInductionBatchedChecks",
                 [](F f) { return !f.on("MBXGPUInductionBatchedChecks"); }),
          unless("MBXGPUInductionPollInterval", "not with a fixed MBXGPUInductionPollInterval",
                 [](F f) { return f.pollAbsentOrZero(); }),
          {"not while MBX_PROFILE_INDUCTION_STREAMS profiles the streams",
           [](F f) { return !f.probe.environment("MBX_PROFILE_INDUCTION_STREAMS"); }},
          {"the device library has no conditional water graph", [](F f) { return f.probe.conditionalWaterGraph(); }}}},
        {G::RigidBulkESP, G::FreshRigidBulkWater,
         {only("ESP electrostatics", [](F f) { return f.plan.esp; }),
          unless("MBXGPUInductionPollInterval", "not with a fixed MBXGPUInductionPollInterval",
                 [](F f) { return !f.pollAsked(); }),
          unless("MBXGPUInductionBatchedChecks", "not with MBXGPUInductionBatchedChecks",
                 [](F f) { return !f.on("MBXGPUInductionBatchedChecks"); }),
          {"MBXGPUInductionDeviceConvergence is off in the input",
           [](F f) { return f.unlessOff("MBXGPUInductionDeviceConvergence"); }}}},
        {G::CarbonDioxide, G::Always, {only("carbon dioxide", [](F f) { return f.cap.carbonDioxide(); })}},
        // The solver of bulk water.
        {G::BulkWaterPCG, G::Always,
         {only("water", [](F f) { return f.cap.water; }),
          {hostWater, [](F f) { return !f.frameworkWater; }},
          {"needs molecular PCG on the device", [](F f) { return f.pcg; }}}},
        {G::FlexibleBulkWater, G::BulkWaterPCG, {only("flexible water", [](F f) { return f.flexible; })}},
        // Fixed-population rigid water uses the same GPU field and PCG kernels.
        {G::FixedBulkWater, G::BulkWaterPCG,
         {{"bulk water with a fixed number of molecules only: no swap moves, no transition matrix",
           [](F f) { return !f.variableBulkWater; }},
          {"not with MBXBlockGuestEwald", [](F f) { return !f.on("MBXBlockGuestEwald"); }}}},
        // The local updates of the clusters.
        {G::Local, G::Always,
         {{"local updates are off (MBXLocalUpdates, or MBXCache Off)", [](F f) { return f.plan.local; }}}},
        {G::OwnLedger, G::Local,
         {{"water in a framework has the device ledger to itself: not with MBXMixtureClusterCache or "
           "MBXGPUGeneratedPIPs",
           [](F f) { return !f.frameworkWater || !(f.on("MBXMixtureClusterCache") || f.on("MBXGPUGeneratedPIPs")); }}}},
        {G::DimerCache, G::OwnLedger,
         {{"needs MBXGPUAcceptedDimerCache", [](F f) { return f.on("MBXGPUAcceptedDimerCache"); }}}},
        {G::LocalCO2, G::OwnLedger, {only("carbon dioxide", [](F f) { return f.cap.carbonDioxide(); })}},
        {G::LocalWater, G::OwnLedger, {only("water", [](F f) { return !f.cap.carbonDioxide(); })}},
        {G::WaterTrimers, G::LocalWater,
         {{"needs MBXGPUWaterTrimers", [](F f) { return f.on("MBXGPUWaterTrimers"); }}}},
        {G::WaterDimerRows, G::LocalWater,
         {{hostWater, [](F f) { return !f.frameworkWater; }},
          {"needs molecular PCG on the device", [](F f) { return f.pcg; }},
          {"needs MBXGPUFusedDimerRows", [](F f) { return f.on("MBXGPUFusedDimerRows"); }}}},
    };
    return table;
  }

  static const std::vector<Row>& rows()
  {
    using F = const Facts&;
    // Requirements that several rows have.
    static const Need cache = {"the caches are off (MBXCache Off)", [](F f) { return f.plan.cache; }};
    static const Need reuse = {"needs MBXReuseStateEnergy", [](F f) { return f.on("MBXReuseStateEnergy"); }};
    // At loose residual thresholds the accepted-state guess can affect the converged energy. Only opt in
    // automatically for a known tight solve.
    static const Need tight = {"needs a dipole_tolerance of 1e-22 or tighter in the MBX settings",
                               [](F f) { return f.d.tightDipoleTolerance; }};
    static const Need pcg = {"needs molecular PCG on the device", [](F f) { return f.pcg; }};
    static const Need rigid = only("rigid molecules", [](F f) { return !f.flexible; });
    static const Need flexible = only("flexible water", [](F f) { return f.flexible; });
    static const Need withESP = only("ESP electrostatics", [](F f) { return f.plan.esp; });
    static const Need notHostWater = {"not selected automatically for water in a framework",
                                      [](F f) { return !f.frameworkWater; }};
    static const Need freshSchedule = {continuation, [](F f) { return !f.restorePCGSchedule; }};
    static const Need fresh = {continuation, [](F f) { return !f.d.binaryRestart; }};
    static const Need noPolling = unless("MBXGPUInductionPollInterval", "not with a fixed MBXGPUInductionPollInterval",
                                         [](F f) { return !f.polling(); });
    static const Need noBatchedChecks = unless("MBXGPUInductionBatchedChecks", "not with MBXGPUInductionBatchedChecks",
                                               [](F f) { return !f.on("MBXGPUInductionBatchedChecks"); });
    static const Need noDeviceConvergence =
        unless("MBXGPUInductionDeviceConvergence", "not with MBXGPUInductionDeviceConvergence",
               [](F f) { return !f.on("MBXGPUInductionDeviceConvergence"); });
    static const Need noConditionalGraph =
        unless("MBXGPUInductionConditionalGraph", "not with MBXGPUInductionConditionalGraph",
               [](F f) { return !f.on("MBXGPUInductionConditionalGraph"); });
    static const Need fusedRows = {"needs MBXGPUFusedDimerRows", [](F f) { return f.on("MBXGPUFusedDimerRows"); }};
    static const Need realDispersion = {"needs MBXGPULocalRealSpaceDispersion",
                                        [](F f) { return f.on("MBXGPULocalRealSpaceDispersion"); }};
    static const Need reciprocalDispersion = {"needs MBXGPUReciprocalDispersion",
                                              [](F f) { return f.on("MBXGPUReciprocalDispersion"); }};
    static const char* const hostWaterDispersion =
        "water in a framework: only a new Auto run with a rigid framework and without a host topology takes the "
        "dispersion delta of the device";
    static const std::vector<Row> table = {
        // The scheduling of the induction solve.
        {"MBXGPUInductionStreamOverlap", On, G::BulkScheduling},
        {"MBXGPUInductionGraph", On, G::BulkScheduling},
        {"MBXGPUInductionWarmStart", On, G::FreshRigidBulkWater, {cache, reuse, tight}},
        {"MBXGPURigidWaterPressureVirial", On, G::RigidBulkPME,
         {{"not with anisotropic volume moves", [](F f) { return !f.d.anisotropicVolumeMoves; }}}},
        {"MBXGPUInductionConditionalGraph", On, G::ConditionalGraph},
        {"MBXGPUInductionDeviceConvergence", On, G::ConditionalGraph},
        {"MBXGPUInductionPollInterval", 0, G::ConditionalGraph},
        {"MBXGPUInductionBatchedChecks", Off, G::ConditionalGraph},
        {"MBXGPUInductionDeviceConvergence", On, G::RigidBulkESP},
        {"MBXGPUInductionPollInterval", 0, G::RigidBulkESP},
        {"MBXGPUInductionPollInterval", 2, G::BulkScheduling,
         {pcg, rigid, noBatchedChecks, freshSchedule, noDeviceConvergence, noConditionalGraph}},
        {"MBXGPUInductionGraphReuse", On, G::BulkScheduling,
         {only("a framework, or bulk carbon dioxide", [](F f) { return f.framework || f.cap.bulkCO2; }),
          {"needs MBXGPUInductionGraph", [](F f) { return f.on("MBXGPUInductionGraph"); }}}},
        // Carbon dioxide. The permanent charge kernel uses the same three-site Thole damping table.
        {"MBXGPUCO2DampingTable", On, G::CarbonDioxide},
        {"MBXGPUCO2SplineReuse", On, G::CarbonDioxide,
         {only("permanent electrostatics (MBXPolarization false)", [](F f) { return !f.polarization; })}},
        {"MBXGPUCO2PCGFusion", On, G::CarbonDioxide, {pcg}},
        // The solver of bulk water.
        {"MBXGPUInductionGeometryGuess", On, G::BulkWaterPCG},
        {"MBXGPUWaterDampingTable", On, G::BulkWaterPCG},
        {"MBXGPUPrelayoutInfluence", On, G::BulkWaterPCG},
        {"MBXGPUWaterPairTensorReuse", On, G::BulkWaterPCG, {cache}},
        {"MBXGPUFlexibleWaterPressureVirial", On, G::FlexibleBulkWater, {withESP}},
        // As for rigid water: only a fresh run with a known tight dipole tolerance opts in. Strict selects the
        // dedicated device route, not a tolerance-dependent initial iterate. A continuation inherits the archived
        // choice instead of a new automatic request (see MBXRestart).
        {"MBXGPUInductionWarmStart", On, G::FlexibleBulkWater,
         {cache, fresh, reuse, tight}},
        {"MBXGPUInductionDeviceConvergence", On, G::FlexibleBulkWater, {freshSchedule, noPolling, noBatchedChecks}},
        {"MBXGPUInductionBatchedChecks", On, G::BulkWaterPCG,
         {freshSchedule, noPolling, noDeviceConvergence, noConditionalGraph}},
        {"MBXGPUWaterPMEFirst", On, G::FixedBulkWater,
         {{"needs MBXGPUInductionStreamOverlap", [](F f) { return f.on("MBXGPUInductionStreamOverlap"); }}}},
        {"MBXGPUWaterPolarizableSitesOnly", On, G::FixedBulkWater},
        {"MBXGPUWaterPCGFusion", On, G::FixedBulkWater},
        {"MBXGPUOptimizedPMEInterpolation", On, G::FixedBulkWater},
        {"MBXGPUWaterPermanentPairReuse", On, G::FixedBulkWater,
         {cache,
          {"needs MBXGPUWaterPairTensorReuse", [](F f) { return f.on("MBXGPUWaterPairTensorReuse"); }}}},
        {"MBXGPUWaterIncrementalField", On, G::FixedBulkWater,
         {cache,
          {"needs MBXGPUWaterPermanentPairReuse", [](F f) { return f.on("MBXGPUWaterPermanentPairReuse"); }}}},
        // The local updates.
        {"MBXLocalMonomerEnergy", On, G::OwnLedger, {notHostWater}},
        {"MBXGPUAcceptedDimerCache", On, G::OwnLedger},
        // Only the dispersion delta is selected for new rigid-framework water runs. Keep archived choices on
        // restart. Tensor and cell-list reuse remain opt-in.
        {"MBXGPULocalRealSpaceDispersion", On, G::OwnLedger,
         {{hostWaterDispersion, [](F f) { return !f.frameworkWater || !f.plan.strict; }},
          {hostWaterDispersion, [](F f) { return !f.frameworkWater || !f.plan.tune; }},
          {hostWaterDispersion, [](F f) { return !f.frameworkWater || !f.d.binaryRestart; }},
          {hostWaterDispersion, [](F f) { return !f.frameworkWater || !f.flexible; }},
          {hostWaterDispersion, [](F f) { return !f.frameworkWater || !f.contains("MBXFrameworkTopology"); }},
          {"the device library has no dispersion base",
           [](F f) { return !f.frameworkWater || f.probe.dispersionBase(); }}}},
        {"MBXGPUDimerList", On, G::DimerCache},
        {"MBXDimerLinearSearch", On, G::DimerCache, {rigid}},
        {"MBXGPUFusedDimerRows", On, G::DimerCache,
         {{"needs MBXGPUDimerList", [](F f) { return f.on("MBXGPUDimerList"); }},
          {"not with MBXGPUIncrementalDimerSum", [](F f) { return !f.on("MBXGPUIncrementalDimerSum"); }},
          {"not with MBXGPUCompactDimerList", [](F f) { return !f.on("MBXGPUCompactDimerList"); }}}},
        {"MBXLocalCO2Clusters", On, G::LocalCO2},
        // co2cm590 has no 3B polynomial. Standard CO2 returns 3B through the device trimer ledger.
        {"MBXGPUCO2Trimers", On, G::LocalCO2,
         {only("the standard co2 model: co2cm590 has no three-body polynomial", [](F f) { return f.cap.co2; }),
          {"needs MBXLocalCO2Clusters", [](F f) { return f.on("MBXLocalCO2Clusters"); }}}},
        {"MBXGPUPackedTermResults", On, G::LocalCO2,
         {fusedRows, realDispersion, reciprocalDispersion,
          {"needs MBXLocalMonomerEnergy", [](F f) { return f.on("MBXLocalMonomerEnergy"); }},
          {"needs MBXGPUCO2Trimers for the standard co2 model",
           [](F f) { return f.cap.cm590 || f.on("MBXGPUCO2Trimers"); }}}},
        {"MBXDimerModelCutoff", On, G::LocalWater,
         {rigid, {"needs MBXGPUAcceptedDimerCache", [](F f) { return f.on("MBXGPUAcceptedDimerCache"); }}}},
        // (not with an external field, as for the options above: the input refuses the rebuilds with one, and set
        // here without the test a run with a field that asked for nothing of the kind stopped at its configuration)
        {"MBXGPURigidWaterDispersionRebuilds", On, G::LocalWater,
         {only("rigid water", [](F f) { return f.cap.water && !f.flexible; }),
          {"bulk water with a fixed number of molecules and molecular PCG only", [](F f) { return f.rigidBulkWater; }},
          fresh, withESP,
          {"not with an external field", [](F f) { return !f.d.externalField; }},
          realDispersion,
          only("not set in the input", [](F f) { return !f.contains("MBXGPURigidWaterDispersionRebuilds"); }),
          {"the device library has no dispersion base of the whole state for these settings or this cell",
           [](F f) { return f.probe.waterDispersionBase(); },
           "MBXGPURigidWaterDispersionRebuilds kept false in Auto: full-state GPU dispersion base is unavailable "
           "for this companion or cell"}}},
        {"MBXAcceptedDimerCache", On, G::LocalWater, {flexible}},
        {"MBXLocalRealSpaceDispersion", On, G::LocalWater, {flexible}},
        {"MBXLocalWaterClusters", On, G::LocalWater},
        {"MBXWaterTrimerCache", On, G::LocalWater,
         {{"needs MBXLocalWaterClusters", [](F f) { return f.on("MBXLocalWaterClusters"); }}}},
        {"MBXGPUWaterTrimers", On, G::LocalWater,
         {{"needs MBXWaterTrimerCache", [](F f) { return f.on("MBXWaterTrimerCache"); }}}},
        {"MBXWaterTrimerIncidentList", On, G::WaterTrimers},
        {"MBXGPUWaterTrimerParallelPIP", On, G::WaterTrimers},
        {"MBXGPUPackedTermResults", On, G::WaterTrimers,
         {notHostWater, fusedRows, realDispersion, reciprocalDispersion}},
        {"MBXGPUWaterDimerWarps", On, G::WaterDimerRows},
        {"MBXGPUWaterConcurrentPIP", On, G::WaterDimerRows,
         {{"needs MBXGPUPackedTermResults", [](F f) { return f.on("MBXGPUPackedTermResults"); }},
          {"needs MBXGPUWaterTrimers", [](F f) { return f.on("MBXGPUWaterTrimers"); }}}},
    };
    return table;
  }

  // How far a list of requirements held.
  struct Asked
  {
    bool holds;
    const Need* failed;  // the requirement that did not hold
    std::size_t passed;  // requirements that held, those of the gates above included
  };

  Asked ask(const std::vector<Need>& needs, const Facts& facts, Asked sofar)
  {
    for (const Need& need : needs)
    {
      if (!need.holds(facts))
      {
        if (need.note) notes.emplace_back(need.note);
        return {false, &need, sofar.passed};
      }
      ++sofar.passed;
    }
    return sofar;
  }

  // Go through the registry: write the rows whose requirements hold, and keep for the others the requirement that
  // did not.
  void selectDedicated(auto& input, const Facts& facts)
  {
    const auto& gateTable = gates();
    if (gateTable.size() != static_cast<std::size_t>(G::Count)) throw std::logic_error("MBX switch registry: gates");
    std::vector<std::optional<Asked>> asked(gateTable.size());
    const auto gate = [&](this const auto& self, G id) -> Asked
    {
      const auto index = static_cast<std::size_t>(id);
      if (asked[index]) return *asked[index];
      const Gate& entry = gateTable[index];
      if (entry.gate != id) throw std::logic_error("MBX switch registry: the gates are out of order");
      Asked result{true, nullptr, 0};
      if (entry.above != id) result = self(entry.above);
      if (result.holds) result = ask(entry.needs, facts, result);
      asked[index] = result;
      return result;
    };
    // Whether a row is for this kind of system: every scope of the row and of its gates holds.
    const auto inScope = [&](const Row& row)
    {
      const auto all = [&](const std::vector<Need>& needs)
      {
        return std::ranges::all_of(needs, [&](const Need& need) { return !need.scope || need.holds(facts); });
      };
      if (!all(row.needs)) return false;
      for (G id = row.gate;; id = gateTable[static_cast<std::size_t>(id)].above)
      {
        const Gate& entry = gateTable[static_cast<std::size_t>(id)];
        if (!all(entry.needs)) return false;
        if (entry.above == id) return true;
      }
    };
    // For a switch that no row wrote: among its rows for this kind of system, the one that came closest, and the
    // later one of two that came as close.
    std::vector<std::pair<const char*, Asked>> missed;
    for (const Row& row : rows())
    {
      Asked result = gate(row.gate);
      if (result.holds) result = ask(row.needs, facts, result);
      if (result.holds)
      {
        if (row.value == On || row.value == Off)
          set(input, row.key, row.value == On);
        else
          set(input, row.key, row.value);
        continue;
      }
      // Only a switch that the plan would have turned on is reported, and only for this kind of system.
      if (row.value != On || result.failed->scope || !inScope(row)) continue;
      const auto known = std::ranges::find_if(
          missed, [&](const auto& entry) { return std::string_view(entry.first) == row.key; });
      if (known == missed.end())
        missed.emplace_back(row.key, result);
      else if (result.passed >= known->second.passed)
        known->second = result;
    }
    for (const auto& [key, result] : missed)
    {
      if (input.contains(key)) continue;  // written by another row, or set in the input
      const Need& failed = *result.failed;
      if (failed.rival && std::ranges::find(automatic, failed.rival) != automatic.end()) continue;
      const auto group =
          std::ranges::find_if(leftOff, [&](const LeftOff& entry) { return entry.why == failed.why; });
      if (group == leftOff.end())
        leftOff.push_back({failed.why, {key}});
      else
        group->switches.emplace_back(key);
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
    if (gpu && !exactGPU)
    {
      // (the order of the conditions of exactGPU; an option is read again only where those conditions read it,
      // and the probe is not asked again)
      routeWhy =
          flag(input, "MBXMolecularPCG") ? "MBXMolecularPCG selects the molecular PCG of the native MBX operator"
          : !solverGPU ? (fullWhy ? fullWhy : "the full device electrostatics are not selected")
          : !compatible
              ? (!single ? "more than one component: a dedicated route takes one species"
                 : framework && !d.frameworkRigid ? "the framework is flexible"
                 : framework && !flag(input, "MBXCacheFrameworkField")
                     ? "the field of the framework is not cached (MBXCacheFrameworkField, or MBXCache Off)"
                 : !d.guestRigid && !flexible ? "the molecule is flexible and MBXFlexibleWater is not set"
                                              : "MBXMutualInduction is off")
          : variableBulkWater ? "bulk water with a variable number of molecules (swap moves or a transition matrix)"
          : !(cap.water || cap.carbonDioxide())
              ? (!model.known() ? "the species has no device model: h2o, co2 and co2cm590 have one"
                 : model.carbonDioxide() && !framework && !wantBulkCO2
                     ? "bulk carbon dioxide takes the device route only with MBXGPUBulkCO2Electrostatics"
                     : "the number of molecules is outside the range of the device kernels")
              : "the device library declines these MBX settings or this cell";
    }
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
      // The reason stays: it is why a run that had the device is on the CPU.
      routeWhy += " (flexible water then runs on the CPU)";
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
    set(input,"MBXGPUInductionMolecularPCG",pcg);
    const Facts facts{
        .plan = *this,
        .d = d,
        .probe = probe,
        .cap = cap,
        .framework = framework,
        .flexible = flexible,
        .frameworkWater = frameworkWater,
        .variableBulkWater = variableBulkWater,
        .polarization = polarization,
        .pcg = pcg,
        .rigidBulkWater = cap.water && !framework && !flexible && !variableBulkWater && pcg,
        .restorePCGSchedule = binaryRestart && pcg,
        .option = [&](const char* key, bool fallback) { return flag(input, key, fallback); },
        .contains = [&](const char* key) { return input.contains(key); },
        .pollAbsentOrZero =
            [&]
            {
              return !input.contains("MBXGPUInductionPollInterval") || input.at("MBXGPUInductionPollInterval") == 0;
            },
        .pollAsked =
            [&]
            {
              if (!input.contains("MBXGPUInductionPollInterval")) return false;
              const auto& interval = input.at("MBXGPUInductionPollInterval");
              return !interval.is_number_integer() || interval.is_boolean() || interval.template get<int>() != 0;
            },
        .polling =
            [&]
            {
              return input.contains("MBXGPUInductionPollInterval") && input.at("MBXGPUInductionPollInterval") != 0;
            }};
    selectDedicated(input, facts);
  }
};
