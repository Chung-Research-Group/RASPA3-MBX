// Included in mbx_input.cpp after mbx/acceleration_plan.inc: what the acceleration plan needs of a System.
// The description of the system ('describeMBXSystem', with the kind of run and the trials added) and the probe
// that asks the engine and the environment are made here, and the checks of the trial force field that belong
// with the plan. The plan itself reads none of these types.
struct MBXPlanSystem
{
  // A missing pair and a deliberately disabled pair both become Type::None.
  // Check the original declarations once for every CBMC guest, even at N=0.
  static bool usesCBMC(const Component& c)
  {
    for (auto m : {Move::Types::SwapCBMC, Move::Types::ReinsertionCBMC, Move::Types::PartialReinsertionCBMC,
                   Move::Types::SwapMultiTrialCBMC, Move::Types::ReinsertionMultiTrialCBMC,
                   Move::Types::FractionalReinsertionCBMC,
                   Move::Types::GibbsSwapCBMC, Move::Types::PairSwapCBMC, Move::Types::GroupSwapCBMC, Move::Types::Widom})
      if (c.mc_moves_probabilities.getProbability(m) > 0) return true;
    return false;
  }

  static void checkProposalParameters(const System& system, const Component& c, bool requireHostCharges)
  {
    const auto& ff = system.forceField;
    // A non-regrown guest still contributes to the trial's real-space Coulomb energy.
    // Component-level charges override the pseudoatom defaults.
    auto requireCharge = [&](const Component& partner)
    {
      if (ff.useCharge && partner.missingChargeType)
        throw std::invalid_argument("CBMC requires a charge on " + ff.pseudoAtoms.at(*partner.missingChargeType).name +
                                    " in force_field.json or the component, including explicit zero (component " +
                                    partner.name + ", trial " + c.name + ")");
    };
    if (ff.omitInterInteractions) requireCharge(c);
    else
      for (const auto& partner : system.components) requireCharge(partner);
    if (requireHostCharges && ff.useCharge && !ff.declaredCharge.empty())
      for (const auto& site : system.spanOfFrameworkAtoms())
        if (!ff.declaredCharge.at(site.type))
          throw std::invalid_argument("CBMC requires a charge on " + ff.pseudoAtoms.at(site.type).name +
                                      " in force_field.json, including explicit zero (framework, trial " + c.name + ")");
    if (ff.declaredVDW.empty()) return;  // Programmatically constructed table.
    const auto n = ff.numberOfPseudoAtoms;
    std::set<std::size_t> sources, partners;
    for (const auto& site : c.atoms) sources.insert(site.type);
    if (!ff.omitInterInteractions)
      for (const auto& other : system.components)
        for (const auto& site : other.atoms) partners.insert(site.type);
    for (const auto& site : system.spanOfFrameworkAtoms()) partners.insert(site.type);
    for (auto i : sources)
      for (auto j : partners)
        if (!ff.declaredVDW.at(i * n + j))
          throw std::invalid_argument("Missing CBMC pair " + ff.pseudoAtoms.at(i).name + " / " +
            ff.pseudoAtoms.at(j).name + " for " + c.name + " in force_field.json. Provide self interactions and mixing, "
            "or explicit BinaryInteractions (type none and parameters [] to disable a pair).");
  }

  // The description is made when the plan asks: the reader still changes the system between the choice of the host
  // integrator and the resolution of the plan (the host topology is read in between). The plan adds what a System
  // does not know: the kind of run, and the trials of the scoring backend.
  static raspa_mbx::SystemDescriptor describe(const System& system, bool tmmc, bool binaryRestart)
  {
    raspa_mbx::SystemDescriptor d = describeMBXSystem(system);
    d.transitionMatrix = tmmc;
    d.binaryRestart = binaryRestart;
    d.trials.reserve(system.components.size());
    for (const auto& c : system.components)
    {
      raspa_mbx::TrialDescriptor trial;
      trial.deviceCompatible = CBMC::rigidTrialGPUCompatible(system.forceField, c, system.simulationBox);
      trial.gridded = std::ranges::any_of(c.atoms,
                                          [&](const auto& site)
                                          {
                                            return site.type < system.interpolationGrids.size() &&
                                                   system.interpolationGrids[site.type].has_value();
                                          });
      trial.usesCBMC = usesCBMC(c);
      trial.rigidCO2 = CBMC::rigidCO2Composition(system.forceField, c);
      d.trials.push_back(trial);
    }
    return d;
  }

  // The engine and the environment answer. Before the system is built only the questions of MBXPlan::prepare are
  // asked, and those need no system.
  struct EngineProbe final : raspa_mbx::AccelerationProbe
  {
    const System* system{};

    EngineProbe() = default;
    explicit EngineProbe(const System& of) : system(&of) {}

    void requestCUDA() const override { MBXEngine::requestCUDADevice(); }
    void requireDevice() const override { MBXEngine::requireGPUPME(); }
    bool environment(const char* name) const override
    {
      const char* value = std::getenv(name);
      return value && std::string_view(value) == "1";
    }
    bool hostIntegrator() const override { return System::uffCudaAvailable(); }
    bool dedicatedElectrostatics(bool framework, bool nativeCG, bool frameworkWater, bool bulkCO2) const override
    {
      return MBXEngine::supportsClusterDefault(of().mbx.settings, of().mbxHost(), framework, nativeCG, frameworkWater,
                                               bulkCO2);
    }
    bool reciprocalDispersion() const override { return MBXEngine::supportsReciprocalDispersion(); }
    bool conditionalWaterGraph() const override { return MBXEngine::supportsConditionalWaterGraph(); }
    bool dispersionBase() const override { return MBXEngine::supportsGPUDispersionBase(); }
    bool waterDispersionBase() const override
    {
      return MBXEngine::supportsWaterDispersionBase(of().mbx.settings, of().mbxHost());
    }

   private:
    const System& of() const
    {
      if (!system) throw std::logic_error("The acceleration plan asked about a system before it was built");
      return *system;
    }
  };

  static void selectFramework(MBXPlan& plan, auto& input, const System& system, bool tmmc, bool binaryRestart,
                              bool doMD)
  {
    // (as before the description: nothing of the system is read when the plan is off or the host moves by local MC)
    if (!plan.enabled || !doMD) return;
    plan.selectFramework(input, describe(system, tmmc, binaryRestart), EngineProbe(system), doMD);
  }

  static void resolve(MBXPlan& plan, auto& input, System& system, bool tmmc, CIFReader::UseChargesFrom charges,
                      bool binaryRestart)
  {
    // TMMC collects transition probabilities even for rejected trials. Check
    // the proposal force field also when individual options bypass Auto.
    if (plan.enabled || tmmc)
      for (const auto& component : system.components)
        if (usesCBMC(component))
          checkProposalParameters(system, component, tmmc && charges == CIFReader::UseChargesFrom::PseudoAtoms);
    if (!plan.enabled) return;
    // The system that was built follows a plan that moved flexible water back to the CPU, also when the plan
    // then refuses the input.
    const auto follow = [&]
    {
      if (plan.flexibleWaterOnCPU) system.mbx.useGPUPME = system.mbx.gpuFlexibleWaterElectrostatics = false;
    };
    try
    {
      plan.resolve(input, describe(system, tmmc, binaryRestart), EngineProbe(system));
    }
    catch (...)
    {
      follow();
      throw;
    }
    follow();
  }
};
