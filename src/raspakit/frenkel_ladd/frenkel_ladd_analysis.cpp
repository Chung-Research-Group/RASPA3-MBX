module;

module frenkel_ladd_analysis;

import std;

import double3;
import finite_value;
import json;
import units;

namespace FrenkelLadd
{
namespace
{
constexpr std::array<std::uint32_t, 64> sha256RoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32u - n)); }

struct Sha256Context
{
  std::array<std::uint32_t, 8> state = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::array<std::uint8_t, 64> block{};
  std::size_t blockLength{0};
  std::uint64_t totalBits{0};

  void transform(const std::uint8_t* chunk)
  {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i)
    {
      w[i] = (static_cast<std::uint32_t>(chunk[4 * i]) << 24u) | (static_cast<std::uint32_t>(chunk[4 * i + 1]) << 16u) |
             (static_cast<std::uint32_t>(chunk[4 * i + 2]) << 8u) | static_cast<std::uint32_t>(chunk[4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i)
    {
      const std::uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
      const std::uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    std::uint32_t a = state[0];
    std::uint32_t b = state[1];
    std::uint32_t c = state[2];
    std::uint32_t d = state[3];
    std::uint32_t e = state[4];
    std::uint32_t f = state[5];
    std::uint32_t g = state[6];
    std::uint32_t h = state[7];

    for (std::size_t i = 0; i < 64; ++i)
    {
      const std::uint32_t sum1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + sum1 + ch + sha256RoundConstants[i] + w[i];
      const std::uint32_t sum0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = sum0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }

  void update(const std::uint8_t* data, std::size_t length)
  {
    for (std::size_t i = 0; i < length; ++i)
    {
      block[blockLength++] = data[i];
      if (blockLength == 64)
      {
        transform(block.data());
        totalBits += 512u;
        blockLength = 0;
      }
    }
  }

  [[nodiscard]] std::string finishHex()
  {
    totalBits += static_cast<std::uint64_t>(blockLength) * 8u;
    block[blockLength++] = 0x80u;
    if (blockLength > 56)
    {
      while (blockLength < 64) block[blockLength++] = 0u;
      transform(block.data());
      blockLength = 0;
    }
    while (blockLength < 56) block[blockLength++] = 0u;
    for (std::size_t i = 0; i < 8; ++i)
    {
      block[63 - i] = static_cast<std::uint8_t>((totalBits >> (8u * i)) & 0xFFu);
    }
    transform(block.data());

    std::string hex;
    hex.reserve(64);
    for (std::uint32_t word : state)
    {
      std::format_to(std::back_inserter(hex), "{:08x}", word);
    }
    return hex;
  }
};

std::string stripHashComment(std::string_view line)
{
  const std::size_t hashPos = line.find('#');
  const std::string_view clean = (hashPos == std::string_view::npos) ? line : line.substr(0, hashPos);
  const std::size_t first = clean.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const std::size_t last = clean.find_last_not_of(" \t\r\n");
  return std::string(clean.substr(first, last - first + 1));
}

bool parseStrictDouble(const std::string& token, double& out)
{
  if (token.empty()) return false;
  const char* begin = token.data();
  const char* end = token.data() + token.size();
  if (*begin == '+')
  {
    ++begin;
    if (begin == end || *begin == '+' || *begin == '-') return false;
  }
  double val = 0.0;
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ptr != end) return false;
  if (ec == std::errc::result_out_of_range)
  {
    // Subnormal/underflow rounds to +/-0.0 (finite with |val| <= 1.0); overflow yields +/-HUGE_VAL (non-finite).
    if (!isFiniteValue(val) || std::abs(val) > 1.0) return false;
  }
  else if (ec != std::errc{})
  {
    return false;
  }
  if (!isFiniteValue(val)) return false;
  out = val;
  return true;
}

bool parseStrictUnsignedSize(const std::string& token, std::size_t& out)
{
  if (token.empty() || token.front() == '-' || token.front() == '+')
  {
    if (token.empty() || token.front() == '-') return false;
  }
  std::size_t parsed = 0;
  const char* begin = token.data() + (token.front() == '+' ? 1 : 0);
  const char* end = token.data() + token.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end)
  {
    double asFloat = 0.0;
    if (!parseStrictDouble(token, asFloat) || asFloat < 0.0 || asFloat > 9007199254740992.0 ||
        std::floor(asFloat) != asFloat)
    {
      return false;
    }
    parsed = static_cast<std::size_t>(asFloat);
  }
  out = parsed;
  return true;
}

std::vector<std::string> splitWhitespace(const std::string& text)
{
  std::vector<std::string> words;
  std::istringstream iss(text);
  std::string word;
  while (iss >> word)
  {
    words.push_back(std::move(word));
  }
  return words;
}

struct StreamingIntegratorState
{
  bool forward{true};
  double directionSign{1.0};
  double expectedStart{0.0};
  double expectedStop{1.0};
  bool hasPrevious{false};
  SwitchingSample previous{};
  SwitchingSample first{};
  std::size_t sampleCount{0};
  bool leadingDuplicateLambda{false};
  double firstIntervalArea{0.0};
  ExactAccumulator area{};
  ExactAccumulator areaWithoutFirst{};

  explicit StreamingIntegratorState(bool isForward)
      : forward(isForward),
        directionSign(isForward ? 1.0 : -1.0),
        expectedStart(isForward ? 0.0 : 1.0),
        expectedStop(isForward ? 1.0 : 0.0)
  {
  }

  void push(double dEnergy, double lambda, std::string_view context)
  {
    if (!isFiniteValue(dEnergy) || !isFiniteValue(lambda) || lambda < -1.0e-9 || lambda > 1.0 + 1.0e-9)
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: non-finite or out-of-range switching sample in {}", context));
    }
    if (!hasPrevious)
    {
      if (std::abs(lambda - expectedStart) > 1.0e-5)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd]: switching start lambda {:.17g} differs from expected {:.1f} in {}", lambda,
                        expectedStart, context));
      }
      first = {dEnergy, lambda};
      previous = first;
      hasPrevious = true;
      sampleCount = 1;
      return;
    }

    const double dl = lambda - previous.lambda;
    if (directionSign * dl < -1.0e-10)
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: non-monotonic lambda step {:.17g} -> {:.17g} in {}",
                                              previous.lambda, lambda, context));
    }
    const double trapezoid = 0.5 * (previous.dEnergyKcalMol + dEnergy) * dl;
    area.add(trapezoid);
    if (sampleCount == 1)
    {
      leadingDuplicateLambda = (dl == 0.0);
      firstIntervalArea = trapezoid;
    }
    else
    {
      areaWithoutFirst.add(trapezoid);
    }
    previous = {dEnergy, lambda};
    ++sampleCount;
  }

  [[nodiscard]] SwitchingPathIntegral finalize(std::optional<std::size_t> expectedSwitchSteps,
                                               std::string_view context) const
  {
    if (sampleCount < 3)
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: switching path has only {} sample(s) (need >= 3) in {}", sampleCount, context));
    }
    if (std::abs(previous.lambda - expectedStop) > 1.0e-5)
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: switching end lambda {:.17g} differs from expected {:.1f} in {}", previous.lambda,
                      expectedStop, context));
    }
    const double totalArea = area.total();
    if (expectedSwitchSteps.has_value())
    {
      const std::size_t steps = *expectedSwitchSteps;
      const bool exactCount = (sampleCount == steps + 1);
      const bool extraDuplicateCount = (sampleCount == steps + 2 && leadingDuplicateLambda);
      if (!exactCount && !extraDuplicateCount)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd]: expected {} (or {} with leading zero-width lambda) samples, got {} in {}",
                        steps + 1, steps + 2, sampleCount, context));
      }
      if (extraDuplicateCount)
      {
        const double cleanArea = areaWithoutFirst.total();
        if (std::abs(totalArea - cleanArea) >= 1.0e-7 || std::abs(firstIntervalArea) >= 1.0e-7)
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd]: leading extra sample contributes non-zero work {:.17g} kcal/mol in {}",
                          totalArea - cleanArea, context));
        }
      }
    }
    return SwitchingPathIntegral{totalArea, sampleCount, leadingDuplicateLambda, first.lambda, previous.lambda};
  }
};
}  // namespace

ExactAccumulator::ExactAccumulator() = default;
ExactAccumulator::~ExactAccumulator() = default;

namespace
{
inline double strictFpAdd(double a, double b)
{
  volatile double sum = a + b;
  return sum;
}

inline double strictFpSub(double a, double b)
{
  volatile double diff = a - b;
  return diff;
}
}  // namespace

void ExactAccumulator::add(double value)
{
  double x = value;
  std::size_t writeIndex = 0;
  for (double y : this->partials)
  {
    const double hi = strictFpAdd(x, y);
    double lo = 0.0;
    if (std::abs(x) < std::abs(y))
    {
      lo = strictFpSub(x, strictFpSub(hi, y));
    }
    else
    {
      lo = strictFpSub(y, strictFpSub(hi, x));
    }
    if (lo != 0.0)
    {
      this->partials[writeIndex++] = lo;
    }
    x = hi;
  }
  this->partials.resize(writeIndex);
  if (x != 0.0)
  {
    this->partials.push_back(x);
  }
}

double ExactAccumulator::total() const
{
  const std::size_t count = this->partials.size();
  if (count == 0) return 0.0;
  std::size_t idx = count - 1;
  double sum = this->partials[idx];
  while (idx > 0)
  {
    --idx;
    const double y = this->partials[idx];
    const double hi = strictFpAdd(sum, y);
    const double lo = strictFpSub(y, strictFpSub(hi, sum));
    sum = hi;
    if (lo != 0.0)
    {
      if (idx > 0 && ((lo < 0.0 && this->partials[idx - 1] < 0.0) || (lo > 0.0 && this->partials[idx - 1] > 0.0)))
      {
        const double next = lo * 2.0;
        const double candidate = strictFpAdd(sum, next);
        if (next == strictFpSub(candidate, sum))
        {
          sum = candidate;
        }
      }
      break;
    }
  }
  return sum;
}

std::string sha256HexBytes(std::span<const std::uint8_t> bytes)
{
  Sha256Context ctx{};
  ctx.update(bytes.data(), bytes.size());
  return ctx.finishHex();
}

std::string sha256HexString(std::string_view text)
{
  return sha256HexBytes(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

std::string sha256HexFile(const std::filesystem::path& path)
{
  std::ifstream file(path, std::ios::binary);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open file '{}' for SHA-256", path.string()));
  }
  Sha256Context ctx{};
  std::vector<std::uint8_t> buffer(1u << 16u);
  while (file)
  {
    file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize got = file.gcount();
    if (got > 0)
    {
      ctx.update(buffer.data(), static_cast<std::size_t>(got));
    }
  }
  if (!file.eof() && file.fail())
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: I/O error reading '{}' for SHA-256", path.string()));
  }
  return ctx.finishHex();
}

double kcalPerMolToRaspaEnergy(double energyKcalMol) { return energyKcalMol * Units::KCalPerMolToEnergy; }

double raspaEnergyToKcalPerMol(double raspaEnergy) { return raspaEnergy * Units::EnergyToKCalPerMol; }

double kcalPerMolAngstromToRaspaGradient(double forceComponentKcalMolA)
{
  return -forceComponentKcalMolA * Units::KCalPerMolToEnergy;
}

double raspaGradientToForceKcalMolAngstrom(double raspaGradientComponent)
{
  return -raspaGradientComponent * Units::EnergyToKCalPerMol;
}

double switchingSchedule(double normalizedTime)
{
  const double t = normalizedTime;
  const double t2 = t * t;
  const double t3 = t2 * t;
  const double t4 = t2 * t2;
  const double t5 = t4 * t;
  return (70.0 * t4 - 315.0 * t3 + 540.0 * t2 - 420.0 * t + 126.0) * t5;
}

double lambdaAtStep(std::size_t step, std::size_t eqSteps, std::size_t switchSteps)
{
  if (switchSteps == 0)
  {
    throw std::invalid_argument("[FrenkelLadd]: switchSteps must be positive");
  }
  const std::size_t totalSteps = 2 * (eqSteps + switchSteps);
  if (step > totalSteps)
  {
    throw std::invalid_argument("[FrenkelLadd]: step exceeds bidirectional schedule length");
  }
  if (step <= eqSteps)
  {
    return 0.0;
  }
  if (step <= eqSteps + switchSteps)
  {
    const double t = static_cast<double>(step - eqSteps) / static_cast<double>(switchSteps);
    return switchingSchedule(t);
  }
  if (step <= 2 * eqSteps + switchSteps)
  {
    return 1.0;
  }
  const double t = static_cast<double>(step - 2 * eqSteps - switchSteps) / static_cast<double>(switchSteps);
  return switchingSchedule(1.0 - t);
}

std::pair<double, bool> springFromMSD(double msdA2, double temperatureK)
{
  if (!isFiniteValue(msdA2) || !(msdA2 > 0.0) || !isFiniteValue(temperatureK) || !(temperatureK > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: MSD and temperature must be finite and strictly positive");
  }
  const double rawSpring = (3.0 * Constants::MSD::R_msd * temperatureK) / msdA2;
  if (rawSpring < Constants::MSD::minimumSpring)
  {
    return {Constants::MSD::minimumSpring, true};
  }
  return {rawSpring, false};
}

std::vector<double3> projectForcesMassWeighted(std::span<const double3> rawForces, std::span<const double> masses)
{
  if (rawForces.size() != masses.size() || rawForces.empty())
  {
    throw std::invalid_argument("[FrenkelLadd]: rawForces and masses must be non-empty and equal in length");
  }
  ExactAccumulator sumFx{};
  ExactAccumulator sumFy{};
  ExactAccumulator sumFz{};
  ExactAccumulator sumMass{};
  for (std::size_t i = 0; i < rawForces.size(); ++i)
  {
    if (!isFiniteValue(masses[i]) || !(masses[i] > 0.0) || !isFiniteValue(rawForces[i].x) ||
        !isFiniteValue(rawForces[i].y) || !isFiniteValue(rawForces[i].z))
    {
      throw std::invalid_argument("[FrenkelLadd]: non-finite mass or force in projectForcesMassWeighted");
    }
    sumMass.add(masses[i]);
    sumFx.add(rawForces[i].x);
    sumFy.add(rawForces[i].y);
    sumFz.add(rawForces[i].z);
  }
  const double totalMass = sumMass.total();
  const double3 netForce(sumFx.total(), sumFy.total(), sumFz.total());

  std::vector<double3> projected(rawForces.size());
  for (std::size_t i = 0; i < rawForces.size(); ++i)
  {
    const double weight = masses[i] / totalMass;
    projected[i] = rawForces[i] - weight * netForce;
  }
  return projected;
}

SwitchingPathIntegral integrateSwitchingSamples(std::span<const SwitchingSample> samples, bool forward,
                                                std::optional<std::size_t> expectedSwitchSteps)
{
  StreamingIntegratorState state(forward);
  for (std::size_t i = 0; i < samples.size(); ++i)
  {
    state.push(samples[i].dEnergyKcalMol, samples[i].lambda, std::format("samples[{}]", i));
  }
  return state.finalize(expectedSwitchSteps, "samples");
}

SwitchingPathIntegral integrateSwitchingStream(std::istream& input, bool forward,
                                               std::optional<std::size_t> expectedSwitchSteps,
                                               std::string_view streamLabel)
{
  StreamingIntegratorState state(forward);
  std::string rawLine;
  std::size_t lineNumber = 0;
  while (std::getline(input, rawLine))
  {
    ++lineNumber;
    const std::string clean = stripHashComment(rawLine);
    if (clean.empty()) continue;
    const std::vector<std::string> words = splitWhitespace(clean);
    double dEnergy = 0.0;
    double lambda = 0.0;
    if (words.size() != 2 || !parseStrictDouble(words[0], dEnergy) || !parseStrictDouble(words[1], lambda))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: invalid (D, lambda) row at {}:{}", streamLabel, lineNumber));
    }
    state.push(dEnergy, lambda, std::format("{}:{}", streamLabel, lineNumber));
  }
  return state.finalize(expectedSwitchSteps, streamLabel);
}

SwitchingPathIntegral integrateTimestampedSwitchingStream(std::istream& input, bool forward,
                                                          std::size_t expectedStartStep,
                                                          std::size_t expectedSwitchSteps, std::string_view streamLabel)
{
  StreamingIntegratorState state(forward);
  std::string rawLine;
  std::size_t lineNumber = 0;
  std::optional<std::size_t> previousStep{};
  while (std::getline(input, rawLine))
  {
    ++lineNumber;
    const std::string clean = stripHashComment(rawLine);
    if (clean.empty()) continue;
    const std::vector<std::string> words = splitWhitespace(clean);
    std::size_t step = 0;
    double dEnergy = 0.0;
    double lambda = 0.0;
    if (words.size() != 3 || !parseStrictUnsignedSize(words[0], step) || !parseStrictDouble(words[1], dEnergy) ||
        !parseStrictDouble(words[2], lambda))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: invalid (step, D, lambda) row at {}:{}", streamLabel, lineNumber));
    }
    if (!previousStep.has_value())
    {
      if (step != expectedStartStep && !(step + 1 == expectedStartStep))
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: unexpected start step {} (expected {}) at {}:{}", step,
                                                expectedStartStep, streamLabel, lineNumber));
      }
    }
    else if (step != *previousStep + 1)
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: non-consecutive step {} -> {} at {}:{}", *previousStep,
                                              step, streamLabel, lineNumber));
    }
    previousStep = step;
    state.push(dEnergy, lambda, std::format("{}:{}", streamLabel, lineNumber));
  }
  return state.finalize(expectedSwitchSteps, streamLabel);
}

EinsteinReferenceResult computeEinsteinReference(std::span<const EinsteinTypeEntry> types, double volumeA3,
                                                 double temperatureK, std::size_t nrep)
{
  if (!isFiniteValue(volumeA3) || !(volumeA3 > 0.0) || !isFiniteValue(temperatureK) || !(temperatureK > 0.0) ||
      nrep < 1)
  {
    throw std::invalid_argument("[FrenkelLadd]: volumeA3, temperatureK, and nrep must be positive and finite");
  }
  if (types.empty())
  {
    throw std::invalid_argument("[FrenkelLadd]: type table must not be empty");
  }

  std::set<std::size_t> seenTypes;
  std::size_t totalAtoms = 0;
  ExactAccumulator totalMassAcc{};
  ExactAccumulator sumA{};
  double minSpring = std::numeric_limits<double>::max();
  std::vector<double> termA(types.size());
  std::vector<double> omega(types.size());

  for (std::size_t i = 0; i < types.size(); ++i)
  {
    const EinsteinTypeEntry& entry = types[i];
    if (entry.typeId < 1 || entry.count < 1 || !isFiniteValue(entry.massU) || !(entry.massU > 0.0) ||
        !isFiniteValue(entry.springKcalMolA2) || !(entry.springKcalMolA2 > 0.0) || !isFiniteValue(entry.msdA2) ||
        entry.msdA2 < 0.0)
    {
      throw std::invalid_argument("[FrenkelLadd]: invalid entry in force_k type table");
    }
    if (!seenTypes.insert(entry.typeId).second)
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: duplicate atom type {} in force_k table", entry.typeId));
    }
    totalAtoms += entry.count;
    totalMassAcc.add(static_cast<double>(entry.count) * entry.massU);
    const double aVal = (static_cast<double>(entry.count) * entry.massU * entry.massU) / entry.springKcalMolA2;
    termA[i] = aVal;
    sumA.add(aVal);
    minSpring = std::min(minSpring, entry.springKcalMolA2);

    const double kSI = entry.springKcalMolA2 * (4184.0 / Constants::SI::NA) * Constants::SI::angstromPerMeterSquared;
    const double mSI = entry.massU * Constants::SI::amu;
    omega[i] = std::sqrt(kSI / mSI);
  }

  const double totalMassU = totalMassAcc.total();
  const double totalA = sumA.total();
  const double complianceS = totalA / (totalMassU * totalMassU);
  const double kT = Constants::SI::R_kcal * temperatureK;

  ExactAccumulator logSum{};
  for (std::size_t i = 0; i < types.size(); ++i)
  {
    const double ratio = (Constants::SI::hbar * omega[i]) / (Constants::SI::kB * temperatureK);
    logSum.add(static_cast<double>(types[i].count) * std::log(ratio));
  }
  const double fEC = 3.0 * kT * logSum.total();
  const double comArg =
      (static_cast<double>(nrep) / volumeA3) * std::pow(2.0 * std::numbers::pi * kT * complianceS, 1.5);
  const double fCOM = kT * std::log(comArg);

  std::vector<double> endpointTargets(types.size());
  ExactAccumulator targetSum{};
  for (std::size_t i = 0; i < types.size(); ++i)
  {
    endpointTargets[i] = 1.5 * kT * (static_cast<double>(types[i].count) - (termA[i] / totalA));
    targetSum.add(endpointTargets[i]);
  }
  const double expectedTotalTarget = 1.5 * kT * static_cast<double>(totalAtoms - 1);
  if (std::abs(targetSum.total() - expectedTotalTarget) > 1.0e-8)
  {
    throw std::runtime_error("[FrenkelLadd]: internal constrained equipartition sum mismatch");
  }

  return EinsteinReferenceResult{
      totalAtoms, nrep, totalMassU, complianceS, minSpring, std::move(omega), fEC, fCOM, std::move(endpointTargets)};
}

std::vector<EinsteinTypeEntry> readForceKFile(const std::filesystem::path& path)
{
  std::ifstream file(path);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open force_k file '{}'", path.string()));
  }
  std::vector<EinsteinTypeEntry> entries;
  std::string rawLine;
  std::size_t lineNumber = 0;
  while (std::getline(file, rawLine))
  {
    ++lineNumber;
    const std::string clean = stripHashComment(rawLine);
    if (clean.empty()) continue;
    const std::vector<std::string> words = splitWhitespace(clean);
    std::size_t typeId = 0;
    std::size_t count = 0;
    double massU = 0.0;
    double spring = 0.0;
    double msd = 0.0;
    if (words.size() != 5 || !parseStrictUnsignedSize(words[0], typeId) || !parseStrictUnsignedSize(words[1], count) ||
        !parseStrictDouble(words[2], massU) || !parseStrictDouble(words[3], spring) ||
        !parseStrictDouble(words[4], msd))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: invalid row in '{}' at line {}", path.string(), lineNumber));
    }
    entries.push_back(EinsteinTypeEntry{typeId, count, massU, spring, msd});
  }
  if (entries.empty())
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: empty force_k file '{}'", path.string()));
  }
  return entries;
}

double readVolumeFile(const std::filesystem::path& path)
{
  std::ifstream file(path);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open volume file '{}'", path.string()));
  }
  std::vector<double> values;
  std::string rawLine;
  std::size_t lineNumber = 0;
  while (std::getline(file, rawLine))
  {
    ++lineNumber;
    const std::string clean = stripHashComment(rawLine);
    if (clean.empty()) continue;
    const std::vector<std::string> words = splitWhitespace(clean);
    double volume = 0.0;
    if (words.size() != 1 || !parseStrictDouble(words[0], volume) || !(volume > 0.0))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: invalid volume entry in '{}' at line {}", path.string(), lineNumber));
    }
    values.push_back(volume);
  }
  if (values.size() != 1)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: expected exactly 1 volume row in '{}', got {}", path.string(), values.size()));
  }
  return values.front();
}

PairAnalysisResult analyzePairStreams(std::istream& forwardStream, std::istream& backwardStream,
                                      std::span<const EinsteinTypeEntry> types, double volumeA3, double temperatureK,
                                      std::size_t nrep, std::optional<std::size_t> expectedSwitchSteps,
                                      std::optional<std::size_t> inputNodeCount, double externalPressureAtm)
{
  const EinsteinReferenceResult ec = computeEinsteinReference(types, volumeA3, temperatureK, nrep);
  const SwitchingPathIntegral forwardIntegral =
      integrateSwitchingStream(forwardStream, true, expectedSwitchSteps, "forward.dat");
  const SwitchingPathIntegral backwardIntegral =
      integrateSwitchingStream(backwardStream, false, expectedSwitchSteps, "backward.dat");

  const double workKcalMol = 0.5 * (forwardIntegral.integralKcalMol - backwardIntegral.integralKcalMol);
  const double dissipationKcalMol = -0.5 * (forwardIntegral.integralKcalMol + backwardIntegral.integralKcalMol);
  const double fRawTotalKcalMol = ec.fECTotalKcalMol + workKcalMol;
  const double fCellTotalKcalMol = fRawTotalKcalMol + ec.fCOMTotalKcalMol;
  const double invN = 1.0 / static_cast<double>(ec.totalAtoms);

  PairAnalysisResult result{};
  result.totalAtoms = ec.totalAtoms;
  result.nrep = ec.nrep;
  result.totalMassU = ec.totalMassU;
  result.massWeightedComplianceA2MolPerKcal = ec.massWeightedComplianceA2MolPerKcal;
  result.minimumSpringKcalMolA2 = ec.minimumSpringKcalMolA2;
  result.omegaRadPerSec = ec.omegaRadPerSec;
  result.endpointTargetKcalMol = ec.endpointTargetKcalMol;
  result.temperatureK = temperatureK;
  result.externalPressureAtm = externalPressureAtm;
  result.volumeA3 = volumeA3;
  result.fECTotalKcalMol = ec.fECTotalKcalMol;
  result.fCOMTotalKcalMol = ec.fCOMTotalKcalMol;
  result.iForwardTotalKcalMol = forwardIntegral.integralKcalMol;
  result.iReverseTotalKcalMol = backwardIntegral.integralKcalMol;
  result.wRealMinusECTotalKcalMol = workKcalMol;
  result.qSignedTotalKcalMol = dissipationKcalMol;
  result.fRawKcalMolAtom = fRawTotalKcalMol * invN;
  result.fRawKJMolAtom = fRawTotalKcalMol * Constants::SI::kcalToKJ * invN;
  result.fCOMKJMolAtom = ec.fCOMTotalKcalMol * Constants::SI::kcalToKJ * invN;
  result.fCorrectedKJMolAtom = fCellTotalKcalMol * Constants::SI::kcalToKJ * invN;
  result.pvKJMolAtom = (externalPressureAtm * volumeA3 * Constants::SI::atmA3ToKJMol) * invN;
  result.gCorrectedKJMolAtom = result.fCorrectedKJMolAtom + result.pvKJMolAtom;
  result.absDissipationKJMolAtom = std::abs(dissipationKcalMol) * Constants::SI::kcalToKJ * invN;
  if (inputNodeCount.has_value() && *inputNodeCount > 0)
  {
    result.inputNodeCount = *inputNodeCount;
    const double totalNodes = static_cast<double>((*inputNodeCount) * nrep);
    result.fCorrectedKJMolNode = (fCellTotalKcalMol * Constants::SI::kcalToKJ) / totalNodes;
  }
  result.switchSamplesForward = forwardIntegral.sampleCount;
  result.switchSamplesReverse = backwardIntegral.sampleCount;
  result.validatedF = false;
  return result;
}

PairAnalysisResult analyzePairDirectory(const std::filesystem::path& pairDirectory, bool strictConditions,
                                        std::optional<double> overrideTemperatureK,
                                        std::optional<std::size_t> overrideNrep)
{
  const std::filesystem::path conditionsPath = pairDirectory / "conditions.json";
  const std::filesystem::path forceKPath = pairDirectory / "force_k.dat";
  const std::filesystem::path volumePath = pairDirectory / "volume.dat";
  const std::filesystem::path forwardPath = pairDirectory / "forward.dat";
  const std::filesystem::path backwardPath = pairDirectory / "backward.dat";

  double temperatureK = overrideTemperatureK.value_or(300.0);
  double externalPressureAtm = 0.0;
  std::size_t nrep = overrideNrep.value_or(0);
  std::optional<std::size_t> expectedSwitchSteps{};
  std::optional<std::size_t> expectedEqSteps{};
  std::optional<std::size_t> expectedAtoms{};
  std::optional<std::uint64_t> seed{};
  std::string model{};
  std::vector<std::tuple<std::size_t, std::size_t, double>> expectedTypes;

  if (std::filesystem::exists(conditionsPath))
  {
    std::ifstream condStream(conditionsPath);
    if (!condStream)
    {
      throw std::runtime_error(std::format("[FrenkelLadd]: cannot open '{}'", conditionsPath.string()));
    }
    const nlohmann::json cond = nlohmann::json::parse(condStream);
    if (cond.contains("model") && cond["model"].is_string())
    {
      model = cond["model"].get<std::string>();
    }
    if (cond.contains("settings") && cond["settings"].is_object())
    {
      const nlohmann::json& cfg = cond["settings"];
      if (!overrideTemperatureK.has_value() && cfg.contains("temperature_K"))
      {
        temperatureK = cfg.at("temperature_K").get<double>();
      }
      if (cfg.contains("external_pressure_atm") && cfg["external_pressure_atm"].is_number())
      {
        externalPressureAtm = cfg.at("external_pressure_atm").get<double>();
      }
      if (cfg.contains("seed") && cfg["seed"].is_number_integer())
      {
        seed = cfg["seed"].get<std::uint64_t>();
      }
      if (cfg.contains("switch_ps_each") && cfg.contains("dt_fs"))
      {
        const double stepsReal = (1000.0 * cfg.at("switch_ps_each").get<double>()) / cfg.at("dt_fs").get<double>();
        if (std::abs(stepsReal - std::round(stepsReal)) > 1.0e-8 || stepsReal < 1.0)
        {
          throw std::invalid_argument("[FrenkelLadd]: switch_ps_each / dt_fs is not an integer step count");
        }
        expectedSwitchSteps = static_cast<std::size_t>(std::llround(stepsReal));
      }
      if (cfg.contains("endpoint_eq_ps") && cfg.contains("dt_fs"))
      {
        const double eqReal = (1000.0 * cfg.at("endpoint_eq_ps").get<double>()) / cfg.at("dt_fs").get<double>();
        if (std::abs(eqReal - std::round(eqReal)) > 1.0e-8 || eqReal < 1.0)
        {
          throw std::invalid_argument("[FrenkelLadd]: endpoint_eq_ps / dt_fs is not an integer step count");
        }
        expectedEqSteps = static_cast<std::size_t>(std::llround(eqReal));
      }
    }
    if (cond.contains("replication") && cond["replication"].is_object())
    {
      const nlohmann::json& rep = cond["replication"];
      if (!overrideNrep.has_value() && rep.contains("nrep"))
      {
        const double nr = rep.at("nrep").get<double>();
        if (!isFiniteValue(nr) || nr < 1.0 || std::floor(nr) != nr)
        {
          throw std::invalid_argument("[FrenkelLadd]: replication.nrep must be a positive integer");
        }
        nrep = static_cast<std::size_t>(nr);
      }
      if (rep.contains("N"))
      {
        expectedAtoms = rep.at("N").get<std::size_t>();
      }
      if (rep.contains("types") && rep["types"].is_array())
      {
        for (const nlohmann::json& row : rep["types"])
        {
          if (!row.is_array() || row.size() < 3)
          {
            throw std::invalid_argument("[FrenkelLadd]: replication.types entry must have [type, count, mass]");
          }
          expectedTypes.emplace_back(row[0].get<std::size_t>(), row[1].get<std::size_t>(), row[2].get<double>());
        }
      }
    }
  }
  else if (strictConditions)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: missing required '{}'", conditionsPath.string()));
  }

  if (nrep == 0)
  {
    throw std::invalid_argument("[FrenkelLadd]: nrep must be specified via conditions.json or overrideNrep");
  }

  const std::vector<EinsteinTypeEntry> types = readForceKFile(forceKPath);
  if (strictConditions)
  {
    if (!expectedTypes.empty())
    {
      if (expectedTypes.size() != types.size())
      {
        throw std::invalid_argument("[FrenkelLadd]: force_k.dat type count mismatch with conditions.json");
      }
      for (std::size_t i = 0; i < types.size(); ++i)
      {
        const auto [expType, expCount, expMass] = expectedTypes[i];
        if (types[i].typeId != expType || types[i].count != expCount || std::abs(types[i].massU - expMass) > 1.0e-8)
        {
          throw std::invalid_argument("[FrenkelLadd]: force_k.dat type/count/mass mismatch with conditions.json");
        }
      }
    }
    for (const EinsteinTypeEntry& entry : types)
    {
      const auto [expectedSpring, floored] = springFromMSD(entry.msdA2, temperatureK);
      (void)floored;
      if (std::abs(entry.springKcalMolA2 - expectedSpring) > 1.0e-8)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd]: spring constant {:.17g} does not match MSD {:.17g} for type {}",
                        entry.springKcalMolA2, entry.msdA2, entry.typeId));
      }
    }
  }

  const double volumeA3 = readVolumeFile(volumePath);
  std::ifstream forwardStream(forwardPath);
  if (!forwardStream)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open '{}'", forwardPath.string()));
  }
  std::ifstream backwardStream(backwardPath);
  if (!backwardStream)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open '{}'", backwardPath.string()));
  }

  PairAnalysisResult result = analyzePairStreams(forwardStream, backwardStream, types, volumeA3, temperatureK, nrep,
                                                 expectedSwitchSteps, std::nullopt, externalPressureAtm);
  if (strictConditions && expectedAtoms.has_value() && result.totalAtoms != *expectedAtoms)
  {
    throw std::invalid_argument("[FrenkelLadd]: total atom count in force_k.dat does not match conditions.json");
  }

  result.seed = seed;
  result.model = model;
  result.inputSha256["force_k.dat"] = sha256HexFile(forceKPath);
  result.inputSha256["volume.dat"] = sha256HexFile(volumePath);
  result.inputSha256["forward.dat"] = sha256HexFile(forwardPath);
  result.inputSha256["backward.dat"] = sha256HexFile(backwardPath);
  if (std::filesystem::exists(conditionsPath))
  {
    result.inputSha256["conditions.json"] = sha256HexFile(conditionsPath);
  }

  // Optional lambda=1 second-half constrained equipartition diagnostic from com_springs.dat (Sec. 12.2-12.3).
  const std::filesystem::path comSpringsPath = pairDirectory / "com_springs.dat";
  if (std::filesystem::exists(comSpringsPath) && expectedSwitchSteps.has_value() && expectedEqSteps.has_value())
  {
    result.inputSha256["com_springs.dat"] = sha256HexFile(comSpringsPath);
    const std::size_t eq = *expectedEqSteps;
    const std::size_t sw = *expectedSwitchSteps;
    const double lowerStep = static_cast<double>(eq + sw) + 0.5 * static_cast<double>(eq);
    const double upperStep = static_cast<double>(2 * eq + sw);

    std::ifstream diagStream(comSpringsPath);
    std::string rawLine;
    const std::size_t nTypes = types.size();
    std::vector<ExactAccumulator> typeSums(nTypes);
    std::size_t windowSamples = 0;
    while (std::getline(diagStream, rawLine))
    {
      const std::string clean = stripHashComment(rawLine);
      if (clean.empty()) continue;
      const std::vector<std::string> words = splitWhitespace(clean);
      if (words.size() != 5 + nTypes)
      {
        throw std::invalid_argument("[FrenkelLadd]: com_springs.dat column count mismatch");
      }
      double stepVal = 0.0;
      double lamVal = 0.0;
      if (!parseStrictDouble(words[0], stepVal) || !parseStrictDouble(words[1], lamVal))
      {
        throw std::invalid_argument("[FrenkelLadd]: invalid numeric value in com_springs.dat");
      }
      if (stepVal > lowerStep && stepVal < upperStep && std::abs(lamVal - 1.0) < 1.0e-10)
      {
        for (std::size_t k = 0; k < nTypes; ++k)
        {
          double eType = 0.0;
          if (!parseStrictDouble(words[5 + k], eType))
          {
            throw std::invalid_argument("[FrenkelLadd]: invalid spring energy in com_springs.dat");
          }
          typeSums[k].add(eType);
        }
        ++windowSamples;
      }
    }
    if (windowSamples > 0)
    {
      EndpointEquipartitionReport report{};
      report.sampleCount = windowSamples;
      report.targetEnergyKcalMol = result.endpointTargetKcalMol;
      ExactAccumulator totalMean{};
      ExactAccumulator totalTarget{};
      for (std::size_t k = 0; k < nTypes; ++k)
      {
        report.typeIds.push_back(types[k].typeId);
        const double meanE = typeSums[k].total() / static_cast<double>(windowSamples);
        report.meanEnergyKcalMol.push_back(meanE);
        report.byTypeRatio.push_back(meanE / result.endpointTargetKcalMol[k]);
        totalMean.add(meanE);
        totalTarget.add(result.endpointTargetKcalMol[k]);
      }
      report.totalRatio = totalMean.total() / totalTarget.total();
      result.lambda1Endpoint = std::move(report);
    }
  }

  // Optional second-NPT-segment mean PE diagnostic from npt_blocks.dat (Sec. 5.2).
  const std::filesystem::path nptBlocksPath = pairDirectory / "npt_blocks.dat";
  if (std::filesystem::exists(nptBlocksPath))
  {
    result.inputSha256["npt_blocks.dat"] = sha256HexFile(nptBlocksPath);
    std::ifstream nptStream(nptBlocksPath);
    std::string rawLine;
    ExactAccumulator peSum{};
    std::size_t blockRows = 0;
    while (std::getline(nptStream, rawLine))
    {
      const std::string clean = stripHashComment(rawLine);
      if (clean.empty()) continue;
      const std::vector<std::string> words = splitWhitespace(clean);
      double peVal = 0.0;
      if (words.size() == 10 && parseStrictDouble(words[1], peVal))
      {
        peSum.add(peVal);
        ++blockRows;
      }
    }
    if (blockRows > 0)
    {
      result.nptMeanPEKJMolAtom = (peSum.total() * Constants::SI::kcalToKJ) /
                                  (static_cast<double>(blockRows) * static_cast<double>(result.totalAtoms));
    }
  }

  result.validatedF = false;
  return result;
}

MultiPairSummary summarizeIndependentPairs(std::span<const PairAnalysisResult> pairs, bool sharesCellAndSprings)
{
  if (pairs.empty())
  {
    throw std::invalid_argument("[FrenkelLadd]: summarizeIndependentPairs requires at least one pair");
  }
  MultiPairSummary summary{};
  summary.pairCount = pairs.size();
  summary.sharesCellAndSprings = sharesCellAndSprings;
  summary.validatedF = false;

  ExactAccumulator sumAcc{};
  ExactAccumulator sumGAcc{};
  ExactAccumulator sumQAcc{};
  double maxQ = 0.0;
  for (const PairAnalysisResult& pair : pairs)
  {
    const double gVal = (pair.gCorrectedKJMolAtom != 0.0 || pair.externalPressureAtm != 0.0) ? pair.gCorrectedKJMolAtom
                                                                                             : pair.fCorrectedKJMolAtom;
    summary.pairValuesKJMolAtom.push_back(pair.fCorrectedKJMolAtom);
    summary.pairGValuesKJMolAtom.push_back(gVal);
    summary.pairAbsDissipationKJMolAtom.push_back(pair.absDissipationKJMolAtom);
    if (pair.seed.has_value()) summary.pairSeeds.push_back(*pair.seed);
    sumAcc.add(pair.fCorrectedKJMolAtom);
    sumGAcc.add(gVal);
    sumQAcc.add(pair.absDissipationKJMolAtom);
    maxQ = std::max(maxQ, pair.absDissipationKJMolAtom);
  }
  const double invCount = 1.0 / static_cast<double>(pairs.size());
  const double mean = sumAcc.total() * invCount;
  const double meanG = sumGAcc.total() * invCount;
  summary.meanFCorrectedKJMolAtom = mean;
  summary.meanGCorrectedKJMolAtom = meanG;
  summary.meanAbsDissipationKJMolAtom = sumQAcc.total() * invCount;
  summary.maxAbsDissipationKJMolAtom = maxQ;

  if (pairs.size() >= 2)
  {
    ExactAccumulator varAcc{};
    ExactAccumulator varGAcc{};
    for (std::size_t i = 0; i < pairs.size(); ++i)
    {
      const double diff = summary.pairValuesKJMolAtom[i] - mean;
      const double diffG = summary.pairGValuesKJMolAtom[i] - meanG;
      varAcc.add(diff * diff);
      varGAcc.add(diffG * diffG);
    }
    const double sampleVar = varAcc.total() / static_cast<double>(pairs.size() - 1);
    const double sampleVarG = varGAcc.total() / static_cast<double>(pairs.size() - 1);
    summary.standardErrorKJMolAtom = std::sqrt(sampleVar * invCount);
    summary.standardErrorGKJMolAtom = std::sqrt(sampleVarG * invCount);
  }
  return summary;
}

nlohmann::json PairAnalysisResult::toJson() const
{
  nlohmann::json out = {
      {"N_atoms", this->totalAtoms},
      {"nrep", this->nrep},
      {"M_u", this->totalMassU},
      {"S_A2_mol_kcal", this->massWeightedComplianceA2MolPerKcal},
      {"minimum_spring_kcal_mol_A2", this->minimumSpringKcalMolA2},
      {"omega_rad_s", this->omegaRadPerSec},
      {"endpoint_target_kcal_mol", this->endpointTargetKcalMol},
      {"T_K", this->temperatureK},
      {"P_ext_atm", this->externalPressureAtm},
      {"V_A3", this->volumeA3},
      {"F_EC_total_kcal_mol", this->fECTotalKcalMol},
      {"F_COM_total_kcal_mol", this->fCOMTotalKcalMol},
      {"I_forward_total_kcal_mol", this->iForwardTotalKcalMol},
      {"I_reverse_total_kcal_mol", this->iReverseTotalKcalMol},
      {"W_real_minus_EC_total_kcal_mol", this->wRealMinusECTotalKcalMol},
      {"Q_signed_total_kcal_mol", this->qSignedTotalKcalMol},
      {"F_raw_kcal_mol_atom", this->fRawKcalMolAtom},
      {"F_raw_kJ_mol_atom", this->fRawKJMolAtom},
      {"F_COM_kJ_mol_atom", this->fCOMKJMolAtom},
      {"F_COM_corrected_kJ_mol_atom", this->fCorrectedKJMolAtom},
      {"PV_kJ_mol_atom", this->pvKJMolAtom},
      {"G_COM_corrected_kJ_mol_atom", (this->gCorrectedKJMolAtom != 0.0 || this->externalPressureAtm != 0.0)
                                          ? this->gCorrectedKJMolAtom
                                          : this->fCorrectedKJMolAtom},
      {"abs_dissipation_kJ_mol_atom", this->absDissipationKJMolAtom},
      {"switch_samples_forward", this->switchSamplesForward},
      {"switch_samples_reverse", this->switchSamplesReverse},
      {"status", this->status},
      {"validated_F", this->validatedF},
      {"normalization", "kJ per mol of framework atoms"},
      {"input_sha256", this->inputSha256}};
  if (this->seed.has_value())
  {
    out["seed"] = *this->seed;
  }
  if (!this->model.empty())
  {
    out["model"] = this->model;
  }
  if (this->inputNodeCount.has_value() && this->fCorrectedKJMolNode.has_value())
  {
    out["input_node_count"] = *this->inputNodeCount;
    out["F_COM_corrected_kJ_mol_node"] = *this->fCorrectedKJMolNode;
  }
  if (this->lambda1Endpoint.has_value())
  {
    out["einstein_endpoint"] = {{"samples", this->lambda1Endpoint->sampleCount},
                                {"type_ids", this->lambda1Endpoint->typeIds},
                                {"target_kcal_mol", this->lambda1Endpoint->targetEnergyKcalMol},
                                {"by_type_ratio", this->lambda1Endpoint->byTypeRatio},
                                {"total_ratio", this->lambda1Endpoint->totalRatio}};
  }
  if (this->nptMeanPEKJMolAtom.has_value())
  {
    out["NPT_PE_kJ_mol_atom"] = *this->nptMeanPEKJMolAtom;
  }
  return out;
}

nlohmann::json MultiPairSummary::toJson() const
{
  nlohmann::json out = {{"pair_count", this->pairCount},
                        {"mean_F_COM_corrected_kJ_mol_atom", this->meanFCorrectedKJMolAtom},
                        {"pair_values_kJ_mol_atom", this->pairValuesKJMolAtom},
                        {"mean_G_COM_corrected_kJ_mol_atom", this->meanGCorrectedKJMolAtom},
                        {"pair_G_values_kJ_mol_atom", this->pairGValuesKJMolAtom},
                        {"mean_abs_dissipation_kJ_mol_atom", this->meanAbsDissipationKJMolAtom},
                        {"max_abs_dissipation_kJ_mol_atom", this->maxAbsDissipationKJMolAtom},
                        {"pair_abs_dissipation_kJ_mol_atom", this->pairAbsDissipationKJMolAtom},
                        {"shares_cell_and_springs", this->sharesCellAndSprings},
                        {"validated_F", this->validatedF}};
  if (!this->pairSeeds.empty())
  {
    out["pair_seeds"] = this->pairSeeds;
  }
  out["SE_kJ_mol_atom"] = this->standardErrorKJMolAtom.has_value() ? nlohmann::json(*this->standardErrorKJMolAtom)
                                                                   : nlohmann::json(nullptr);
  out["SE_G_kJ_mol_atom"] = this->standardErrorGKJMolAtom.has_value() ? nlohmann::json(*this->standardErrorGKJMolAtom)
                                                                      : nlohmann::json(nullptr);
  return out;
}
}  // namespace FrenkelLadd
