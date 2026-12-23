// Internal to the parallel_tmmc module. Process workers isolate MBX and CUDA state.
#ifdef __linux__
#include "joint_tmmc_io.inc"
namespace
{
// Each worker enters a fresh directory so independent simulations cannot overwrite one another.
void writeJointInput(const std::filesystem::path& dir, const nlohmann::basic_json<nlohmann::raspa_map>& input)
{
  namespace fs = std::filesystem;
  for (const auto& file : fs::directory_iterator("."))
  {
    const auto name = file.path().filename();
    if (name == "simulation.json" || !file.is_regular_file()) continue;
    const auto ext = name.extension();
    if (ext == ".json" || ext == ".cif" || ext == ".dat" || ext == ".def") fs::copy_file(file.path(), dir / name);
  }
  std::ofstream config(dir / "simulation.json");
  config.exceptions(std::ios::failbit | std::ios::badbit);
  config << input.dump(2) << '\n';
  config.close();
}

struct JointWorker
{
  int socket{-1};
  pid_t pid{-1};

  JointWorker() = default;
  JointWorker(const JointWorker&) = delete;
  JointWorker& operator=(const JointWorker&) = delete;
  ~JointWorker()
  {
    if (socket != -1) ::close(socket);
    if (pid > 0)
    {
      ::kill(pid, SIGTERM);
      while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR)
      {
      }
    }
  }
  void start(const std::filesystem::path& dir, const std::string& device, bool useChannel = true)
  {
    int fds[2]{-1, -1};
    if (useChannel && ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds))
      throw std::runtime_error("Cannot create joint TMMC socket");
    socket = fds[0];
    struct Peer
    {
      int fd;
      ~Peer()
      {
        if (fd >= 0) ::close(fd);
      }
    } peer{fds[1]};
    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions)) throw std::runtime_error("Cannot initialize walker actions");
    struct Actions
    {
      posix_spawn_file_actions_t* a;
      ~Actions() { ::posix_spawn_file_actions_destroy(a); }
    } guard{&actions};
    const int channel = peer.fd == 3 ? 4 : 3;
    if ((useChannel && ::posix_spawn_file_actions_adddup2(&actions, peer.fd, channel)) ||
        ::posix_spawn_file_actions_addopen(&actions, 1, "walker.log", O_WRONLY | O_CREAT | O_EXCL, 0644) ||
        ::posix_spawn_file_actions_adddup2(&actions, 1, 2))
      throw std::runtime_error("Cannot configure joint TMMC walker");
    std::string signal = std::format("RASPA_JOINT_TMMC_SOCKET={}", channel);
    std::string cuda = "CUDA_VISIBLE_DEVICES=" + device;
    std::vector<char*> env;
    for (auto p = ::environ; *p; ++p)
    {
      std::string_view variable(*p);
      if (variable.starts_with("RASPA_JOINT_TMMC_SOCKET=") ||
          (!device.empty() && variable.starts_with("CUDA_VISIBLE_DEVICES=")))
        continue;
      env.push_back(*p);
    }
    if (useChannel) env.push_back(signal.data());
    if (!device.empty()) env.push_back(cuda.data());
    env.push_back(nullptr);
    char name[] = "raspa3";
    char* arguments[] = {name, nullptr};
    // The dispatcher has not started a thread pool. Restore the launch directory before checking status.
    const auto launchDirectory = std::filesystem::current_path();
    std::filesystem::current_path(dir);
    const int status = ::posix_spawn(&pid, "/proc/self/exe", &actions, nullptr, arguments, env.data());
    std::filesystem::current_path(launchDirectory);
    if (status)
    {
      pid = -1;
      throw std::runtime_error(std::format("Joint ParallelTMMC could not start walker (error {})", status));
    }
  }
  void join()
  {
    int status{};
    pid_t result;
    do
    {
      result = ::waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    pid = -1;
    if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status))
      throw std::runtime_error("Joint ParallelTMMC worker failed. See walker.log");
  }
  bool finished(int& code)
  {
    int status{};
    const auto rc = ::waitpid(pid, &status, WNOHANG);
    if (rc == 0 || (rc < 0 && errno == EINTR)) return false;
    if (rc < 0) throw std::runtime_error("Cannot inspect the joint window process");
    pid = -1;
    code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return true;
  }
  void expect(std::size_t cycle)
  {
    std::size_t tag{};
    jointIO(socket, &tag, sizeof(tag), false);
    if (tag != cycle) throw std::runtime_error("Joint TMMC walkers reached different synchronization cycles");
  }
};

template <typename T>
void addFromWorker(int socket, std::vector<T>& target)
{
  std::vector<T> values(target.size());
  jointVector(socket, values, false);
  for (std::size_t i = 0; i < target.size(); ++i) target[i] += values[i];
}
}  // namespace

#include "joint_tmmc_grid.inc"
#endif

void ParallelTMMC::runJoint(InputReader& reader)
{
#ifndef __linux__
  throw std::runtime_error("Joint ParallelTMMC currently requires Linux");
#else
  namespace fs = std::filesystem;
  if (!fs::equivalent(reader.inputDirectory, fs::current_path()))
    throw std::invalid_argument("Run Joint ParallelTMMC from the directory containing simulation.json");
  const fs::path root("joint-tmmc");
  if (!fs::create_directory(root)) throw std::runtime_error("Joint ParallelTMMC requires a fresh joint-tmmc directory");
  auto& matrix = *reader.systems.front().tmmc.joint;
  const auto count = reader.jointTMMCWalkers;
  const std::uint64_t seed = reader.randomSeed.value_or(std::random_device{}());
  // Only the command-line driver can replicate a self-contained input directory.
  std::ifstream source("simulation.json");
  nlohmann::basic_json<nlohmann::raspa_map> input = nlohmann::json::parse(source);
  if (dispatchJointGrid(reader, input, root, seed)) return;
  input.erase("JointTMMCWalkers");
  input["SimulationType"] = "MonteCarloTransitionMatrix";
  input["NumberOfThreads"] = 1;
  input["WriteBinaryRestartEvery"] = 0;
  std::vector<std::string> devices;
  if (const char* visible = std::getenv("CUDA_VISIBLE_DEVICES"); visible && *visible)
  {
    std::istringstream values(visible);
    for (std::string d; std::getline(values, d, ',');)
      if (!d.empty()) devices.push_back(d);
  }
  std::vector<JointWorker> workers(count);
  nlohmann::json report;
  report["seed"] = seed;
  report["equilibration_cycles"] = reader.numberOfEquilibrationCycles;
  report["production_cycles_per_walker"] = reader.numberOfProductionCycles;
  report["equilibrium_established"] = false;
  report["states"] = matrix.totalNumberOfStates;
  report["lower"] = matrix.minMacrostate;
  report["upper"] = matrix.maxMacrostate;
  report["axes"] = matrix.componentIds;
  report["estimator"] = "visits times exp(-bias), normalized on visited support";
  report["component_names"] = {reader.systems.front().components[0].name, reader.systems.front().components[1].name};
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < count; ++i)
  {
    const auto dir = root / std::format("walker-{}", i);
    if (!fs::create_directory(dir)) throw std::runtime_error("Walker directory already exists");
    const auto streamSeed = i == 0 ? seed : walkerSeed(seed, i);
    input["RandomSeed"] = streamSeed;
    writeJointInput(dir, input);
    const std::string device = devices.empty() ? "" : devices[i % devices.size()];
    workers[i].start(dir, device);
    report["walkers"].push_back({{"index", i}, {"pid", workers[i].pid}, {"seed", streamSeed}, {"device", device}});
    std::cout << std::format("Joint ParallelTMMC walker {} pid {} seed {}\n", i, workers[i].pid, streamSeed)
              << std::flush;
  }
  // Sum fresh interval counts before any non-linear update. Each walker and the coordinator
  // run the same ND update once. Never average walker log probabilities or adaptive weights.
  for (std::size_t round = 1; round <= reader.numberOfEquilibrationCycles / matrix.sampleTMMCEvery; ++round)
  {
    const auto cycle = round * matrix.sampleTMMCEvery;
    for (auto& walker : workers)
    {
      walker.expect(cycle);
      addFromWorker(walker.socket, matrix.histogram);
    }
    report["equilibration_interval_visits"].push_back(
        std::accumulate(matrix.histogram.begin(), matrix.histogram.end(), std::size_t{0}));
    for (auto& walker : workers) jointVector(walker.socket, matrix.histogram, true);
    matrix.adjustBias(cycle);
    std::cout << "Joint bias synchronized at cycle " << cycle << std::endl;
  }
  matrix.startProduction();
  for (std::size_t i = 0; i < count; ++i)
  {
    auto& worker = workers[i];
    worker.expect(0);
    std::size_t steps{};
    jointIO(worker.socket, &steps, sizeof(steps), false);
    std::vector<double> bias(matrix.bias.size());
    jointVector(worker.socket, bias, false);
    if (bias != matrix.bias || !steps) throw std::runtime_error("Missing production or inconsistent frozen bias");
    addFromWorker(worker.socket, matrix.overallHistogram);
    addFromWorker(worker.socket, matrix.cmatrix);
    addFromWorker(worker.socket, matrix.sumPotentialEnergy);
    matrix.numberOfUpdates += steps;
    report["walkers"][i]["visits"] = steps;
  }
  for (auto& worker : workers) worker.join();
  const auto visits = std::accumulate(matrix.overallHistogram.begin(), matrix.overallHistogram.end(), std::size_t{0});
  if (visits != matrix.numberOfUpdates || visits == 0) throw std::runtime_error("Joint ParallelTMMC lost visits");
  matrix.recomputeProductionLnPi();
  report["visits"] = visits;
  // Coverage is a diagnostic only. Nothing here asserts that unvisited phases have zero probability.
  for (std::size_t k = 0; k < matrix.numberOfComponents; ++k)
  {
    auto lo = matrix.maxMacrostate[k], hi = matrix.minMacrostate[k];
    std::size_t lowerVisits = 0, upperVisits = 0;
    double conditionalMean = 0.0;
    for (std::size_t state = 0; state < matrix.totalNumberOfStates; ++state)
    {
      const auto n = matrix.overallHistogram[state];
      if (!n) continue;
      const auto value = matrix.minMacrostate[k] + (state / matrix.strides[k]) % matrix.numberOfStates[k];
      lo = std::min(lo, value);
      hi = std::max(hi, value);
      if (value == matrix.minMacrostate[k]) lowerVisits += n;
      if (value == matrix.maxMacrostate[k]) upperVisits += n;
      conditionalMean += static_cast<double>(value) * std::exp(matrix.lnpi[state]);
    }
    report["coverage"].push_back({{"min_seen", lo},
                                  {"max_seen", hi},
                                  {"lower_visits", lowerVisits},
                                  {"upper_visits", upperVisits},
                                  {"mean_on_visited_support", conditionalMean}});
  }
  report["visited_states"] = std::ranges::count_if(matrix.overallHistogram, [](auto n) { return n != 0; });
  report["bias_updates"] = matrix.numberOfComputes;
  report["wall_seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  matrix.writeStatistics((root / "matrix.tmp").string());
  fs::rename(root / "matrix.tmp", root / "tmmc_statistics.txt");
  std::ofstream result(root / "summary.tmp");
  result.exceptions(std::ios::failbit | std::ios::badbit);
  result << report.dump(2) << '\n';
  result.close();
  fs::rename(root / "summary.tmp", root / "summary.json");
  std::cout << "Joint ParallelTMMC complete, pooled visits " << visits << std::endl;
#endif
}
