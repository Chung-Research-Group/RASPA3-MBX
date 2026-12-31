// Optional fixed-population water runs. The framework and cell moves occur after the
// guest sweep and do not contribute fictitious visits to the collection matrix.
using WaterRun = MonteCarloTransitionMatrix;
using WaterStage = WaterRun::SimulationStage;

void checkWaterWindow(const WaterRun& run)
{
  if (run.systems.size() != 1 || !run.numberOfProductionCycles || !run.writeBinaryRestartEvery ||
      run.numberOfPreInitializationCycles || run.numberOfInitializationCycles)
    throw std::invalid_argument("Water windows require a single box, zero initialization, production and checkpoints");
  const auto& sys = run.systems.front();
  const auto& tm = sys.tmmc;
  if (!sys.usesMBX() || !sys.framework || sys.components.size() != 1 || !sys.components.front().rigid ||
      sys.components.front().name != "h2o" || !tm.doTMMC || tm.joint || tm.lambdaChain() || !tm.rejectOutOfBound ||
      tm.minMacrostate != tm.maxMacrostate || tm.minMacrostate != sys.numberOfIntegerMolecules() || tm.useBias ||
      tm.useWangLandau)
    throw std::invalid_argument("Water windows require one rigid MBX water species and a fixed, unbiased scalar N");
}

template <class T>
std::optional<T> waterLimit(const char* name)
{
  const char* value = std::getenv(name);
  if (!value) return std::nullopt;
  const char* end = value + std::string_view(value).size();
  T limit{};
  const auto result = std::from_chars(value, end, limit);
  if (result.ec != std::errc{} || result.ptr != end || limit <= 0)
    throw std::invalid_argument(std::format("{} must be a positive integer", name));
  return limit;
}

// Record the external model selection even for an empty window, where an
// energy replay alone cannot distinguish two host-water Hamiltonians.
nlohmann::json waterWindowModel()
{
  nlohmann::json model;
  for (const char* key : {"RASPA_MOF303_CROSS_LJ_CUTOFF", "RASPA_MOF_TMMC_CELL_STRAIN", "RASPA_MBX_HOST_THOLE_CD"})
  {
    const auto* value = std::getenv(key);
    model[key] = value ? value : "";
  }
  if (model["RASPA_MBX_HOST_THOLE_CD"] == "1")
  {
    const auto* file = std::getenv("RASPA_MBX_HOST_THOLE_SITES");
    if (!file) throw std::invalid_argument("Missing Thole donor file");
    std::ifstream sites(file);
    if (!sites) throw std::invalid_argument("Could not read Thole donor file");
    model["donors"] = std::string(std::istreambuf_iterator<char>(sites), std::istreambuf_iterator<char>());
    if (sites.bad()) throw std::runtime_error("Could not read Thole donor file");
  }
  return model;
}

void resumeWaterWindow(WaterRun& run, const std::string& path)
{
  // Recreate bonded connectivity from the original topology, not from thermally displaced atoms.
  const auto eq = run.numberOfEquilibrationCycles;
  const auto prod = run.numberOfProductionCycles;
  const auto every = run.writeBinaryRestartEvery;
  const auto input = std::move(run.systems);
  const auto& src = input.front();
  const MBXRestart options(std::span<const System>(input), false, true);
  if (std::filesystem::exists(path + ".prev"))
    throw std::runtime_error("An immutable water checkpoint must not have an ambiguous fallback");
  readBinaryRestartFile(run, path);
  checkWaterWindow(run);
  auto& sys = run.systems.front();
  const auto& tm = sys.tmmc;
  const bool production = run.simulationStage == WaterStage::Production;
  if ((!production && run.simulationStage != WaterStage::Equilibration) || run.numberOfEquilibrationCycles != eq ||
      run.numberOfProductionCycles != prod || run.currentCycle >= (production ? prod : eq) ||
      tm.minMacrostate != src.tmmc.minMacrostate || sys.temperature != src.temperature ||
      sys.input_pressure != src.input_pressure || sys.mbx.settings != src.mbx.settings ||
      sys.forceField.tailCorrections != src.forceField.tailCorrections ||
      sys.forceField.cutOffFrameworkVDW != src.forceField.cutOffFrameworkVDW || run.outputJsons.size() != 1 ||
      !run.outputJsons.front().contains("waterWindowModel") ||
      run.outputJsons.front().at("waterWindowModel") != waterWindowModel())
    throw std::runtime_error("Water checkpoint does not belong to this window or schedule");

  std::ifstream marker(path + ".ok");
  std::size_t stage{}, cycles{}, steps{}, population{}, lower{}, upper{}, total{};
  if (!(marker >> stage >> cycles >> steps >> population >> lower >> upper >> total) ||
      stage != std::size_t(production) || cycles != run.currentCycle + 1 || steps != tm.numberOfSteps ||
      population != sys.numberOfIntegerMolecules() || lower != tm.minMacrostate || upper != tm.maxMacrostate ||
      total != cycles + (production ? eq : 0uz))
    throw std::runtime_error("Water checkpoint is missing its commit marker or the counters disagree");

  options.apply(run.systems);
  sys.cbmcDevice = src.cbmcDevice;
  sys.uffGPUIntegrate = src.uffGPUIntegrate;
  sys.uffReuseEnergy = src.uffReuseEnergy;
  sys.uffRollback = src.uffRollback;
  sys.uffDeferEwald = src.uffDeferEwald;
  sys.uffDeferBare = src.uffDeferBare;
  sys.uffGPUHostGuest = src.uffGPUHostGuest;
  sys.uffKeepSlots = src.uffKeepSlots;
  auto host = std::make_shared<System::UffHost>(*src.uffHost);
  const auto& cell = sys.simulationBox.cell;
  host->box = {cell.ax, cell.by, cell.cz, cell.bx, cell.cx, cell.cy};
  sys.uffHost = host;
  sys.framework->simulationBox = sys.simulationBox;
  const auto atoms = sys.spanOfFrameworkAtoms();
  if (atoms.size() != sys.framework->atoms.size() || host->map.size() != atoms.size())
    throw std::runtime_error("Invalid water checkpoint framework dimensions");
  for (const auto j : host->map)
  {
    if (j >= atoms.size() || j >= src.framework->atoms.size() || atoms[j].type != src.framework->atoms[j].type ||
        atoms[j].charge != src.framework->atoms[j].charge)
      throw std::runtime_error("Water checkpoint framework sites changed");
    sys.framework->atoms[j].position = atoms[j].position;
  }
  sys.forceField.initializeAutomaticCutOff(sys.simulationBox);
  sys.forceField.initializeEwaldParameters(sys.simulationBox);
  sys.invalidateCellList();
  sys.invalidateFrameworkCellList();
  sys.precomputeTotalRigidEnergy();
  sys.refreshMBXFrameworkEnergy();
  bool overlap = false;
  const auto energy = sys.computeMBXEnergies(&overlap);
  const double drift =
      std::abs((energy.potentialEnergy() - sys.runningEnergies.potentialEnergy()) * Units::EnergyToKCalPerMol);
  if (overlap || !(drift < 1.e-6))
    throw std::runtime_error(std::format("Water restart energy mismatch ({} kcal/mol)", drift));
  run.writeBinaryRestartEvery = every;
  run.createOutputFiles(true);
  run.createInterpolationGrids();
}

void prepareWaterWindow(WaterRun& run)
{
  const char* save = std::getenv("RASPA_WT_SAVE");
  const char* resume = std::getenv("RASPA_WT_RESUME");
  const bool requested = save && std::string_view(save) == "1";
  if (run.simulationStage != WaterStage::Uninitialized && !run.outputJsons.empty() &&
      run.outputJsons.front().contains("waterWindowModel"))
    throw std::invalid_argument("Use RASPA_WT_RESUME for a water window instead of an ordinary binary restart");
  if (!requested && !resume && std::ranges::none_of(run.systems, [](const System& s) { return bool(s.uffHost); }))
    return;
  if (!requested || run.simulationStage != WaterStage::Uninitialized)
    throw std::invalid_argument("Fixed water windows require RASPA_WT_SAVE=1 and a fresh input");
  checkWaterWindow(run);
  const auto& host = run.systems.front().uffHost;
  if (!host || !host->mdSteps) throw std::invalid_argument("Water windows require a framework HMC topology");
  auto& w = run.waterWindow.emplace();
  w.stopAfter = waterLimit<std::size_t>("RASPA_WT_STOP_AFTER");
  w.deadline = waterLimit<std::time_t>("RASPA_WT_DEADLINE");
  if (resume) resumeWaterWindow(run, resume);
  w.model = waterWindowModel();

  // Every segment has its own working directory. Never truncate a previous segment's samples.
  for (const auto* name : {"water-tmmc.csv", "matrix-blocks.csv", "exchanges.csv", "uff-hmc.csv", "uff-cell.csv"})
    if (std::filesystem::exists(name))
      throw std::runtime_error(std::format("Use a fresh water window directory ({} already exists)", name));
  w.samples.open("water-tmmc.csv");
  w.blocks.open("matrix-blocks.csv");
  w.exchanges.open("exchanges.csv");
  w.samples << "phase,cycle,N,volume_A3,U_kcal_mol,host_kcal_mol,hgLJ_kcal_mol,MBX_kcal_mol,"
               "tail_kcal_mol,wwLJ_kcal_mol,charge_kcal_mol,"
               "MBX_1B_kcal_mol,MBX_2B_kcal_mol,MBX_3B_kcal_mol,MBX_4B_kcal_mol,MBX_disp_kcal_mol,"
               "MBX_perm_kcal_mol,MBX_ind_kcal_mol,MBX_residual_kcal_mol,"
               "MBX_perm_hw_kcal_mol,MBX_perm_ww_kcal_mol,MBX_ind_host_field_kcal_mol,"
               "MBX_ind_water_field_kcal_mol,MBX_ind_solver_kcal_mol,field_split_valid\n";
  w.blocks << "phase,cycle,N,down,stay,up,hist,bias\n";
  w.exchanges << "cycle,step,old_N,new_N\n";
  if (!w.samples || !w.blocks || !w.exchanges) throw std::runtime_error("Cannot open water window logs");
}

void sampleWaterWindow(WaterRun& run)
{
  auto& sys = run.systems.front();
  auto& w = *run.waterWindow;
  const auto& tm = sys.tmmc;
  const auto n = tm.minMacrostate;
  const bool prod = run.simulationStage == WaterStage::Production;
  const char* phase = prod ? "prod" : "eq";
  const auto cycle = run.currentCycle + 1;
  if (sys.numberOfIntegerMolecules() != n) throw std::runtime_error("Water population changed during guest sweep");
  sys.sampleUFFHost(run.random, cycle, prod);
  if (sys.numberOfIntegerMolecules() != n) throw std::runtime_error("Water population changed during host sweep");

  // A fixed-N trajectory has just one initial occupancy record. Only virtual exchanges
  // contribute to the off-diagonal entries, and the matrix below is cumulative per stage.
  if (prod && cycle == 1) w.exchanges << "1,1," << n << ',' << n << '\n';
  const auto& e = sys.runningEnergies;
  const auto charge =
      e.frameworkMoleculeCharge + e.moleculeMoleculeCharge + e.ewald_fourier + e.ewald_self + e.ewald_exclusion;
  const double cv = Units::EnergyToKCalPerMol;
  // Rejected exchanges, HMC trajectories and strains can leave a trial as the last
  // MBX evaluation. Query the retained coordinates and cell, never the last trial.
  // Terms already use kcal/mol. Rigid windows omit the constant monomer energy.
  MBXEngine::Terms terms{};
  MBXEngine::FieldSplit fields{};
  if (n == 0)
    fields.valid = true;
  else
    (void)sys.mbxEnergyPrepared(0, {}, {}, &terms, false, nullptr, nullptr, nullptr, &fields);
  terms[MBXEngine::OneBody] = 0.0;
  const double residual = e.mbxEnergy * cv - MBXEngine::retainedEnergy(terms);
  if (!std::isfinite(residual)) throw std::runtime_error("Nonfinite retained MBX water energy");

  w.samples << std::setprecision(16) << phase << ',' << cycle << ',' << n << ',' << sys.simulationBox.volume << ','
            << e.potentialEnergy() * cv << ',' << e.frameworkInternal * cv << ',' << e.frameworkMoleculeVDW * cv << ','
            << e.mbxEnergy * cv << ',' << e.tail * cv << ',' << e.moleculeMoleculeVDW * cv << ',' << charge * cv;
  for (const double value : terms) w.samples << ',' << value;
  w.samples << ',' << residual;
  if (fields.valid)
  {
    w.samples << ',' << fields.permanentHostGuest << ','
              << terms[MBXEngine::PermanentElectrostatics] - fields.permanentHostGuest << ','
              << fields.inducedByHostField << ','
              << terms[MBXEngine::InducedElectrostatics] - fields.inducedByHostField - fields.solverCorrection << ','
              << fields.solverCorrection << ",1\n";
  }
  else
    w.samples << ",,,,,,0\n";  // Backend without field attribution. All seven terms are still available.
  if (cycle == 1 || cycle % 100 == 0 ||
      cycle == (prod ? run.numberOfProductionCycles : run.numberOfEquilibrationCycles))
  {
    const auto& row = tm.cmatrix.at(0);
    w.blocks << std::setprecision(17) << phase << ',' << cycle << ',' << n << ',' << row.x << ',' << row.y << ','
             << row.z << ',' << tm.histogram.at(0) << ',' << tm.bias.at(0) << '\n';
  }
  if (!w.samples || !w.blocks || !w.exchanges) throw std::runtime_error("Water window log write failed");
}

void checkpointWaterWindow(WaterRun& run, std::size_t cycle)
{
  auto& w = *run.waterWindow;
  const bool prod = run.simulationStage == WaterStage::Production;
  const auto total = cycle + (prod ? run.numberOfEquilibrationCycles : 0uz);
  const bool last = cycle == (prod ? run.numberOfProductionCycles : run.numberOfEquilibrationCycles);
  const bool pause = !(prod && last) && (GracefulShutdown::requested() || (w.stopAfter && total >= *w.stopAfter) ||
                                         (w.deadline && std::time(nullptr) >= *w.deadline));
  if (!pause && !last && cycle % run.writeBinaryRestartEvery != 0) return;
  auto& sys = run.systems.front();
  for (auto& out : run.streams) out.flush();
  sys.flushEnergyTermsLog();
  auto& log = sys.energyTermsLogSink;
  for (auto* out :
       {&w.samples, &w.blocks, &w.exchanges, log.uffTraceStream.get(), log.uffXyzStream.get(), log.uffPerfStream.get()})
    if (out && !out->flush()) throw std::runtime_error("Water checkpoint log flush failed");

  // The archive writer keeps its previous restart on an I/O failure. A fresh
  // numbered filename makes it possible to distinguish that case from success.
  const std::string file = std::format("window-{:012}.bin", total);
  if (std::filesystem::exists(file) || std::filesystem::exists(file + ".ok"))
    throw std::runtime_error("Refusing to overwrite a water checkpoint");
  run.outputJsons.at(0)["waterWindowModel"] = w.model;
  writeBinaryRestartFile(run, file);
  if (!std::filesystem::is_regular_file(file) || std::filesystem::file_size(file) < 128)
    throw std::runtime_error("Water checkpoint write failed");
  const auto& tm = sys.tmmc;
  std::ofstream mark(file + ".part");
  mark << int(prod) << ' ' << cycle << ' ' << tm.numberOfSteps << ' ' << sys.numberOfIntegerMolecules() << ' '
       << tm.minMacrostate << ' ' << tm.maxMacrostate << ' ' << total << '\n';
  mark.close();
  if (!mark) throw std::runtime_error("Water checkpoint marker write failed");
  std::filesystem::rename(file + ".part", file + ".ok");

  w.checkpoints.push_back(file);
  if (w.checkpoints.size() > 2)
  {
    std::filesystem::remove(w.checkpoints.front() + ".ok");
    std::filesystem::remove(w.checkpoints.front());
    w.checkpoints.erase(w.checkpoints.begin());
  }
  if (pause) std::exit(75);  // The batch runner continues only from a committed checkpoint.
}
