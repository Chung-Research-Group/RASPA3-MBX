module;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>
#define RASPA_FL_MD_X86_AVX2 1
#else
#define RASPA_FL_MD_X86_AVX2 0
#endif

module frenkel_ladd_md;

import std;

import double3;
import finite_value;
import frenkel_ladd_analysis;
import frenkel_ladd_cuda;
import frenkel_ladd_forcefield;
import int3;
import json;
import randomnumbers;

namespace FrenkelLadd
{
namespace
{
double sampleStandardGammaMarsagliaTsang(RandomNumber& rng, double alpha)
{
  if (!(alpha > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: Gamma shape parameter must be positive");
  }
  if (alpha < 1.0)
  {
    double u = rng.uniform();
    while (!(u > 0.0)) u = rng.uniform();
    return sampleStandardGammaMarsagliaTsang(rng, alpha + 1.0) * std::pow(u, 1.0 / alpha);
  }
  const double d = alpha - (1.0 / 3.0);
  const double c = 1.0 / std::sqrt(9.0 * d);
  for (;;)
  {
    double x = 0.0;
    double v = 0.0;
    do
    {
      x = rng.Gaussian();
      v = 1.0 + c * x;
    } while (!(v > 0.0));
    v = v * v * v;
    double u = rng.uniform();
    while (!(u > 0.0)) u = rng.uniform();
    const double x2 = x * x;
    if (u < 1.0 - 0.0331 * x2 * x2)
    {
      return d * v;
    }
    if (std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v)))
    {
      return d * v;
    }
  }
}

double3 computeComVelocity(const FLState& state)
{
  ExactAccumulator px{};
  ExactAccumulator py{};
  ExactAccumulator pz{};
  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    const double m = state.massesBySlot[slot];
    const double3& v = state.atoms[slot].velocity;
    px.add(m * v.x);
    py.add(m * v.y);
    pz.add(m * v.z);
  }
  return double3(px.total() / state.totalMassU, py.total() / state.totalMassU, pz.total() / state.totalMassU);
}

double computeTotalKineticEnergyKcalMol(const FLState& state)
{
  ExactAccumulator sumMv2{};
  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    const double m = state.massesBySlot[slot];
    const double3& v = state.atoms[slot].velocity;
    sumMv2.add(m * v.length_squared());
  }
  return 0.5 * Constants::MD::mvv2e * sumMv2.total();
}

void writeFailureJson(const std::filesystem::path& outputDir, const FLFailureRecord& record)
{
  std::error_code ec;
  std::filesystem::create_directories(outputDir, ec);
  std::ofstream out(outputDir / "failure.json");
  if (out)
  {
    out << record.toJson().dump(2) << '\n';
  }
}
}  // namespace

FLEinsteinAnchor::FLEinsteinAnchor() = default;
FLEinsteinAnchor::~FLEinsteinAnchor() = default;

FLEinsteinAnchor FLEinsteinAnchor::fromStateAndTypeTable(const FLState& referenceState,
                                                         std::span<const EinsteinTypeEntry> types, std::size_t nrepVal,
                                                         double volumeA3, std::string digest)
{
  if (referenceState.atoms.empty() || types.empty())
  {
    throw std::invalid_argument("[FrenkelLadd]: empty reference state or type table");
  }
  // Validate type table, nrep, and volume via computeEinsteinReference.
  const EinsteinReferenceResult ecRef = computeEinsteinReference(types, volumeA3, 300.0, nrepVal);
  if (ecRef.totalAtoms != referenceState.atoms.size())
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: force_k atom count ({}) does not match reference state atom count ({})",
                    ecRef.totalAtoms, referenceState.atoms.size()));
  }

  FLEinsteinAnchor anchor{};
  anchor.nrep = nrepVal;
  anchor.referenceVolumeA3 = volumeA3;
  anchor.typeTable.assign(types.begin(), types.end());
  anchor.referenceDigest = std::move(digest);

  std::size_t maxType = 0;
  for (const EinsteinTypeEntry& entry : types)
  {
    maxType = std::max(maxType, entry.typeId);
  }
  anchor.springByType.assign(maxType + 1, -1.0);
  std::vector<std::size_t> expectedTypeCounts(maxType + 1, 0);
  for (const EinsteinTypeEntry& entry : types)
  {
    anchor.springByType[entry.typeId] = entry.springKcalMolA2;
    expectedTypeCounts[entry.typeId] = entry.count;
  }

  anchor.x0UnwrappedById.assign(referenceState.atoms.size() + 1, double3(0.0, 0.0, 0.0));
  std::vector<std::size_t> observedCounts(maxType + 1, 0);
  for (std::size_t slot = 0; slot < referenceState.atoms.size(); ++slot)
  {
    const FLAtomRecord& atom = referenceState.atoms[slot];
    if (atom.type > maxType || !(anchor.springByType[atom.type] > 0.0))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: atom ID {} has type {} missing from force_k table", atom.id, atom.type));
    }
    observedCounts[atom.type] += 1;
    anchor.x0UnwrappedById[atom.id] = referenceState.unwrappedPositionBySlot(slot);
  }

  for (const EinsteinTypeEntry& entry : types)
  {
    if (observedCounts[entry.typeId] != expectedTypeCounts[entry.typeId])
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: observed count {} for type {} differs from force_k count {}",
                      observedCounts[entry.typeId], entry.typeId, expectedTypeCounts[entry.typeId]));
    }
  }
  anchor.referenceCOM = referenceState.computeUnwrappedCOM();
  return anchor;
}

FLEinsteinEvaluation evaluateEinsteinCrystal(const FLState& state, const FLEinsteinAnchor& anchor)
{
  if (state.atoms.size() + 1 != anchor.x0UnwrappedById.size())
  {
    throw std::invalid_argument("[FrenkelLadd]: state size does not match Einstein anchor size");
  }

  std::vector<std::size_t> typeToTableIndex(anchor.springByType.size(), std::numeric_limits<std::size_t>::max());
  for (std::size_t idx = 0; idx < anchor.typeTable.size(); ++idx)
  {
    typeToTableIndex[anchor.typeTable[idx].typeId] = idx;
  }

  FLEinsteinEvaluation out{};
  out.forcesBySlot.resize(state.atoms.size());
  out.energyByTypeIndex.assign(anchor.typeTable.size(), 0.0);
  std::vector<ExactAccumulator> typeAccumulators(anchor.typeTable.size());
  ExactAccumulator totalAcc{};

  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    const FLAtomRecord& atom = state.atoms[slot];
    if (atom.id < 1 || atom.id >= anchor.x0UnwrappedById.size() || atom.type >= anchor.springByType.size())
    {
      throw std::invalid_argument("[FrenkelLadd]: invalid atom ID or type in evaluateEinsteinCrystal");
    }
    const double kSpring = anchor.springByType[atom.type];
    if (!(kSpring > 0.0))
    {
      throw std::invalid_argument("[FrenkelLadd]: missing spring constant for atom type");
    }
    // Continuous unwrapped displacement relative to ID-indexed anchor (Sec. 2.2 & 7.1).
    const double3 u = state.unwrappedPositionBySlot(slot) - anchor.x0UnwrappedById[atom.id];
    const double termE = 0.5 * kSpring * u.length_squared();
    totalAcc.add(termE);
    typeAccumulators[typeToTableIndex[atom.type]].add(termE);
    out.forcesBySlot[slot] = -kSpring * u;
  }

  out.totalEnergyKcalMol = totalAcc.total();
  for (std::size_t idx = 0; idx < anchor.typeTable.size(); ++idx)
  {
    out.energyByTypeIndex[idx] = typeAccumulators[idx].total();
  }
  return out;
}

FLMixedForceResult computeMixedAndProjectedForces(const FLState& state, double uRealKcalMol,
                                                  std::span<const double3> realForcesBySlot,
                                                  const FLEinsteinEvaluation& ecEval, double lambda)
{
  const std::size_t n = state.atoms.size();
  if (realForcesBySlot.size() != n || ecEval.forcesBySlot.size() != n || n == 0)
  {
    throw std::invalid_argument("[FrenkelLadd]: force array size mismatch in computeMixedAndProjectedForces");
  }
  if (!isFiniteValue(lambda) || !isFiniteValue(uRealKcalMol) || !isFiniteValue(ecEval.totalEnergyKcalMol))
  {
    throw std::invalid_argument("[FrenkelLadd]: non-finite energy or lambda in computeMixedAndProjectedForces");
  }

  FLMixedForceResult out{};
  out.lambda = lambda;
  out.uRealKcalMol = uRealKcalMol;
  out.uECKcalMol = ecEval.totalEnergyKcalMol;
  out.dEnergyKcalMol = uRealKcalMol - ecEval.totalEnergyKcalMol;
  out.mixedForcesBeforeProjection.resize(n);

  const double wReal = 1.0 - lambda;
  ExactAccumulator gx{};
  ExactAccumulator gy{};
  ExactAccumulator gz{};
  for (std::size_t slot = 0; slot < n; ++slot)
  {
    const double3 g = wReal * realForcesBySlot[slot] + lambda * ecEval.forcesBySlot[slot];
    if (!isFiniteValue(g.x) || !isFiniteValue(g.y) || !isFiniteValue(g.z))
    {
      throw std::runtime_error("[FrenkelLadd]: non-finite mixed force encountered");
    }
    out.mixedForcesBeforeProjection[slot] = g;
    gx.add(g.x);
    gy.add(g.y);
    gz.add(g.z);
  }
  out.netForceBeforeProjection = double3(gx.total(), gy.total(), gz.total());
  out.projectedForcesBySlot = projectForcesMassWeighted(out.mixedForcesBeforeProjection, state.massesBySlot);

  ExactAccumulator rx{};
  ExactAccumulator ry{};
  ExactAccumulator rz{};
  for (const double3& f : out.projectedForcesBySlot)
  {
    rx.add(f.x);
    ry.add(f.y);
    rz.add(f.z);
  }
  out.netForceAfterProjection = double3(rx.total(), ry.total(), rz.total());
  return out;
}

double sampleChiSquared(RandomNumber& rng, std::size_t degreesOfFreedom)
{
  if (degreesOfFreedom == 0)
  {
    throw std::invalid_argument("[FrenkelLadd]: chi-squared degreesOfFreedom must be >= 1");
  }
  if (degreesOfFreedom == 1)
  {
    const double z = rng.Gaussian();
    return z * z;
  }
  const std::size_t pairs = degreesOfFreedom / 2;
  double sum = 2.0 * sampleStandardGammaMarsagliaTsang(rng, static_cast<double>(pairs));
  if ((degreesOfFreedom % 2) == 1)
  {
    const double z = rng.Gaussian();
    sum += z * z;
  }
  return sum;
}

std::pair<double, double> computeComRelativeKineticEnergyAndTemp(const FLState& state)
{
  if (state.atoms.size() < 2)
  {
    throw std::invalid_argument("[FrenkelLadd]: COM-relative temperature requires at least 2 atoms");
  }
  const double3 vCom = computeComVelocity(state);
  ExactAccumulator sumMv2{};
  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    const double3 dv = state.atoms[slot].velocity - vCom;
    sumMv2.add(state.massesBySlot[slot] * dv.length_squared());
  }
  const double keKcalMol = 0.5 * Constants::MD::mvv2e * sumMv2.total();
  const double nu = static_cast<double>(3 * state.atoms.size() - 3);
  const double tempK = (2.0 * keKcalMol) / (nu * Constants::MD::boltz);
  return {keKcalMol, tempK};
}

void initializeGaussianVelocities(FLState& state, double temperatureK, RandomNumber& rng)
{
  if (state.atoms.size() < 2 || !isFiniteValue(temperatureK) || !(temperatureK > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: initializeGaussianVelocities requires N >= 2 and T > 0");
  }

  // Draw in canonical immutable atom ID order (1..N) so storage-slot permutations produce identical trajectories.
  for (std::size_t id = 1; id <= state.atoms.size(); ++id)
  {
    const std::size_t slot = state.slotForAtomId(id);
    const double mass = state.massesBySlot[slot];
    const double sigma = std::sqrt((Constants::MD::boltz * temperatureK) / (Constants::MD::mvv2e * mass));
    const double vx = rng.Gaussian() * sigma;
    const double vy = rng.Gaussian() * sigma;
    const double vz = rng.Gaussian() * sigma;
    state.atoms[slot].velocity = double3(vx, vy, vz);
  }

  // Remove linear momentum and rescale to exact target temperature on nu = 3N - 3 degrees of freedom.
  const double3 vCom = computeComVelocity(state);
  for (FLAtomRecord& atom : state.atoms)
  {
    atom.velocity -= vCom;
  }
  const auto [keCurrent, tempCurrent] = computeComRelativeKineticEnergyAndTemp(state);
  (void)tempCurrent;
  if (!(keCurrent > 0.0))
  {
    throw std::runtime_error("[FrenkelLadd]: degenerate zero kinetic energy after velocity draw");
  }
  const double nu = static_cast<double>(3 * state.atoms.size() - 3);
  const double keTarget = 0.5 * nu * Constants::MD::boltz * temperatureK;
  const double scale = std::sqrt(keTarget / keCurrent);
  for (FLAtomRecord& atom : state.atoms)
  {
    atom.velocity *= scale;
  }
}

void removeLinearMomentumRescale(FLState& state)
{
  if (state.atoms.empty()) return;
  const double keBefore = computeTotalKineticEnergyKcalMol(state);
  const double3 vCom = computeComVelocity(state);
  for (FLAtomRecord& atom : state.atoms)
  {
    atom.velocity -= vCom;
  }
  const double keAfter = computeTotalKineticEnergyKcalMol(state);
  if (keBefore > 0.0 && keAfter > 0.0)
  {
    const double scale = std::sqrt(keBefore / keAfter);
    for (FLAtomRecord& atom : state.atoms)
    {
      atom.velocity *= scale;
    }
  }
}

double applyGlobalCSVR(FLState& state, double targetTemperatureK, double tauFs, double dtFs, RandomNumber& rng)
{
  if (state.atoms.size() < 2)
  {
    throw std::invalid_argument("[FrenkelLadd]: global CSVR requires at least 2 atoms");
  }
  if (!isFiniteValue(targetTemperatureK) || !(targetTemperatureK > 0.0) || !isFiniteValue(tauFs) || !(tauFs > 0.0) ||
      !isFiniteValue(dtFs) || !(dtFs >= 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid temperature, tau, or dt in applyGlobalCSVR");
  }

  const double3 vCom = computeComVelocity(state);
  const auto [kineticK, currentTempK] = computeComRelativeKineticEnergyAndTemp(state);
  (void)currentTempK;
  if (!isFiniteValue(kineticK) || !(kineticK > 0.0))
  {
    throw std::runtime_error("[FrenkelLadd]: CSVR encountered zero or non-finite COM-relative kinetic energy");
  }

  const std::size_t nu = 3 * state.atoms.size() - 3;
  const double nuReal = static_cast<double>(nu);
  const double targetK = 0.5 * nuReal * Constants::MD::boltz * targetTemperatureK;
  const double a = std::exp(-dtFs / tauFs);
  const double b = ((1.0 - a) * targetK) / (nuReal * kineticK);
  const double z = rng.Gaussian();
  const double y = sampleChiSquared(rng, nu - 1);
  const double alphaSq = std::max(0.0, a + b * (z * z + y) + 2.0 * z * std::sqrt(a * b));
  const double gamma = std::sqrt(alphaSq);

  for (FLAtomRecord& atom : state.atoms)
  {
    atom.velocity = vCom + gamma * (atom.velocity - vCom);
  }
  return gamma;
}

namespace
{
void philox4x32_10(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2, std::uint32_t c3, std::uint32_t k0,
                   std::uint32_t k1, std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2,
                   std::uint32_t& r3) noexcept
{
  for (int round = 0; round < 10; ++round)
  {
    const std::uint64_t p0 = static_cast<std::uint64_t>(0xD2511F53u) * static_cast<std::uint64_t>(c0);
    const std::uint64_t p1 = static_cast<std::uint64_t>(0xCD9E8D57u) * static_cast<std::uint64_t>(c2);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32u);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32u);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  r0 = c0;
  r1 = c1;
  r2 = c2;
  r3 = c3;
}

double uniformOpen53(std::uint32_t a, std::uint32_t b) noexcept
{
  const std::uint64_t bits = (static_cast<std::uint64_t>(a) << 21u) | (static_cast<std::uint64_t>(b) >> 11u);
  return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
}
}  // namespace

double3 philoxBaoabGaussian3(std::uint64_t seed, std::uint64_t step, std::uint32_t atomId) noexcept
{
  const auto k0 = static_cast<std::uint32_t>(seed);
  const auto k1 = static_cast<std::uint32_t>(seed >> 32u);
  const auto sLo = static_cast<std::uint32_t>(step);
  const auto sHi = static_cast<std::uint32_t>(step >> 32u);
  constexpr double kTwoPi = 6.283185307179586476925286766559;

  std::uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  philox4x32_10(sLo, sHi, atomId, 0x4C414E47u, k0, k1, r0, r1, r2, r3);
  const double u0 = uniformOpen53(r0, r1);
  const double u1 = uniformOpen53(r2, r3);
  const double mag0 = std::sqrt(-2.0 * std::log(u0));
  const double ang0 = kTwoPi * u1;

  std::uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
  philox4x32_10(sLo, sHi, atomId, 0x42414F41u, k0, k1, t0, t1, t2, t3);
  const double u2 = uniformOpen53(t0, t1);
  const double u3 = uniformOpen53(t2, t3);
  const double mag1 = std::sqrt(-2.0 * std::log(u2));
  const double ang1 = kTwoPi * u3;

  return double3(mag0 * std::cos(ang0), mag0 * std::sin(ang0), mag1 * std::cos(ang1));
}

void applyProjectedLangevinOU(FLState& state, double targetTemperatureK, double tauFs, double dtFs, std::uint64_t seed,
                              std::size_t stepIndex)
{
  if (state.atoms.size() < 2)
  {
    throw std::invalid_argument("[FrenkelLadd]: COM-projected Langevin requires at least 2 atoms");
  }
  if (!isFiniteValue(targetTemperatureK) || !(targetTemperatureK > 0.0) || !isFiniteValue(tauFs) || !(tauFs > 0.0) ||
      !isFiniteValue(dtFs) || !(dtFs >= 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid temperature, tau, or dt in applyProjectedLangevinOU");
  }

  const double c1 = std::exp(-dtFs / tauFs);
  const double c2 =
      std::sqrt(std::max(0.0, 1.0 - c1 * c1) * (Constants::MD::boltz * targetTemperatureK) / Constants::MD::mvv2e);

  ExactAccumulator px{};
  ExactAccumulator py{};
  ExactAccumulator pz{};
  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    FLAtomRecord& atom = state.atoms[slot];
    const double m = state.massesBySlot[slot];
    const double3 xi =
        philoxBaoabGaussian3(seed, static_cast<std::uint64_t>(stepIndex), static_cast<std::uint32_t>(atom.id));
    atom.velocity = c1 * atom.velocity + (c2 / std::sqrt(m)) * xi;
    px.add(m * atom.velocity.x);
    py.add(m * atom.velocity.y);
    pz.add(m * atom.velocity.z);
  }
  const double3 vCom(px.total() / state.totalMassU, py.total() / state.totalMassU, pz.total() / state.totalMassU);
  for (FLAtomRecord& atom : state.atoms)
  {
    atom.velocity -= vCom;
  }
}

nlohmann::json FLMinimizationSummary::toJson() const
{
  return {{"optimizer", this->optimizer},
          {"iterations", this->iterations},
          {"evaluations", this->evaluations},
          {"initial_PE_kcal_mol", this->initialPEKcalMol},
          {"final_PE_kcal_mol", this->finalPEKcalMol},
          {"max_F_kcal_mol_A", this->maxAtomForceNormKcalMolA},
          {"max_abs_pressure_atm", this->maxAbsPressureAtm},
          {"wall_seconds", this->wallSeconds},
          {"converged", this->converged}};
}

FLMinimizationSummary minimizeFixedCellFIRE(FLState& state, FLForceFieldEvaluator& evaluator, double etolRel,
                                            double ftolKcalMolA, double dmaxA, std::size_t maxIterations,
                                            std::size_t maxEvaluations)
{
  if (!(dmaxA > 0.0) || etolRel < 0.0 || ftolKcalMolA < 0.0)
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid FIRE minimization tolerances");
  }
  if (evaluator.deviceBackend != nullptr)
  {
    return runFixedCellFIREGpuResident(state, evaluator, etolRel, ftolKcalMolA, dmaxA, maxIterations, maxEvaluations);
  }

  const auto fireStart = std::chrono::steady_clock::now();
  const std::size_t n = state.atoms.size();

  auto maxAtomForceNorm = [](std::span<const double3> forces) -> double
  {
    double maxNormSq = 0.0;
    for (const double3& f : forces)
    {
      maxNormSq = std::max(maxNormSq, f.length_squared());
    }
    return std::sqrt(maxNormSq);
  };
  auto maxAbsPress = [](const std::array<double, 6>& p) -> double
  {
    double m = 0.0;
    for (double v : p) m = std::max(m, std::abs(v));
    return m;
  };

  FLEvaluationResult eval{};
  eval.forcesBySlot.resize(n);
  evaluator.evaluateInto(state, eval, false, true);

  FLMinimizationSummary summary{};
  summary.optimizer = "fire_cpu";
  summary.evaluations = 1;
  summary.initialPEKcalMol = eval.energy.pe;
  summary.finalPEKcalMol = eval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(eval.forcesBySlot);

  if (summary.maxAtomForceNormKcalMolA <= ftolKcalMolA && ftolKcalMolA > 0.0)
  {
    evaluator.evaluateInto(state, eval, true, true);
    summary.maxAbsPressureAtm = maxAbsPress(eval.pressureAtm);
    summary.converged = true;
    summary.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fireStart).count();
    return summary;
  }

  // Standard Bitzek et al. (2006) / LAMMPS FIRE parameters in real units (fs).
  constexpr std::size_t nMin = 5;
  constexpr double fInc = 1.1;
  constexpr double fDec = 0.5;
  constexpr double alphaStart = 0.1;
  constexpr double fAlpha = 0.99;
  double dt = 1.0;
  const double dtMax = 10.0;
  const double dtMin = 0.02;
  double alpha = alphaStart;
  std::size_t positiveSteps = 0;

  std::vector<double3> vel(n, double3(0.0, 0.0, 0.0));
  std::vector<double> accelBySlot(n);
  for (std::size_t s = 0; s < n; ++s)
  {
    accelBySlot[s] = Constants::MD::ftm2v / state.massesBySlot[s];
  }
  const FLCell cell = state.cell;

  for (std::size_t iter = 1; iter <= maxIterations && summary.evaluations < maxEvaluations; ++iter)
  {
    summary.iterations = iter;
    double power = 0.0;
    double vNormSq = 0.0;
    double fNormSq = 0.0;
    for (std::size_t slot = 0; slot < n; ++slot)
    {
      const double3& v = vel[slot];
      const double3& f = eval.forcesBySlot[slot];
      power += double3::dot(v, f);
      vNormSq += v.length_squared();
      fNormSq += f.length_squared();
    }

    bool zeroVel = false;
    double mixAlpha = 0.0;
    double mixScale = 0.0;
    if (power > 0.0)
    {
      mixAlpha = alpha;
      mixScale = (fNormSq > 0.0) ? std::sqrt(vNormSq / fNormSq) : 0.0;
      ++positiveSteps;
      if (positiveSteps > nMin)
      {
        dt = std::min(dt * fInc, dtMax);
        alpha *= fAlpha;
      }
    }
    else
    {
      zeroVel = true;
      alpha = alphaStart;
      dt = std::max(dt * fDec, dtMin);
      positiveSteps = 0;
    }

    double maxComponentStep = 0.0;
    const double oneMinusA = 1.0 - mixAlpha;
    const double aScale = mixAlpha * mixScale;
    for (std::size_t slot = 0; slot < n; ++slot)
    {
      const double3& f = eval.forcesBySlot[slot];
      double3 v = zeroVel ? double3(0.0, 0.0, 0.0) : (oneMinusA * vel[slot] + aScale * f);
      v += (dt * accelBySlot[slot]) * f;
      vel[slot] = v;
      const double3 step = dt * v;
      maxComponentStep = std::max({maxComponentStep, std::abs(step.x), std::abs(step.y), std::abs(step.z)});
    }
    const double stepDt = ((maxComponentStep > dmaxA) ? (dmaxA / maxComponentStep) : 1.0) * dt;

    struct FireStepWrapCtx
    {
      FLCell cell{};
      FLAtomRecord* atoms{};
      const double3* vel{};
      double* rx{};
      double* ry{};
      double* rz{};
      double stepDt{};
    } swCtx{cell,
            state.atoms.data(),
            vel.data(),
            evaluator.evalRx.data(),
            evaluator.evalRy.data(),
            evaluator.evalRz.data(),
            stepDt};

    evaluator.parallelFor(
        n, 256uz,
        [](std::size_t beg, std::size_t end, std::size_t, void* p)
        {
          auto& c = *static_cast<FireStepWrapCtx*>(p);
          for (std::size_t s = beg; s < end; ++s)
          {
            FLAtomRecord& a = c.atoms[s];
            a.position += c.stepDt * c.vel[s];
            c.cell.wrapPositionAndUpdateImage(a.position, a.image);
            const double3 ru = c.cell.unwrapPosition(a.position, a.image);
            c.rx[s] = ru.x;
            c.ry[s] = ru.y;
            c.rz[s] = ru.z;
          }
        },
        &swCtx);

    const double prevPE = eval.energy.pe;
    evaluator.evaluatePreUnwrappedInto(cell, eval, false, true);
    ++summary.evaluations;
    summary.finalPEKcalMol = eval.energy.pe;
    summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(eval.forcesBySlot);

    if (ftolKcalMolA > 0.0 && summary.maxAtomForceNormKcalMolA <= ftolKcalMolA)
    {
      summary.converged = true;
      break;
    }
    if (etolRel > 0.0 && iter > 5)
    {
      const double denom = 0.5 * (std::abs(prevPE) + std::abs(eval.energy.pe)) + 1.0e-12;
      if (std::abs(eval.energy.pe - prevPE) <= etolRel * denom && power >= 0.0)
      {
        summary.converged = true;
        break;
      }
    }
  }
  evaluator.evaluateInto(state, eval, true, true);
  summary.finalPEKcalMol = eval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(eval.forcesBySlot);
  summary.maxAbsPressureAtm = maxAbsPress(eval.pressureAtm);
  summary.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fireStart).count();
  return summary;
}

FLMinimizationSummary minimizeFixedCellLBFGS(FLState& state, FLForceFieldEvaluator& evaluator, double etolRel,
                                             double ftolKcalMolA, double dmaxA, std::size_t maxIterations,
                                             std::size_t maxEvaluations)
{
  if (!(dmaxA > 0.0) || etolRel < 0.0 || ftolKcalMolA < 0.0)
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid L-BFGS minimization tolerances");
  }

  const auto optStart = std::chrono::steady_clock::now();
  const std::size_t n = state.atoms.size();
  const bool onGpu = (evaluator.deviceBackend != nullptr);
  const FLCell cell = state.cell;

  auto maxAtomForceNorm = [](std::span<const double3> forces) -> double
  {
    double maxNormSq = 0.0;
    for (const double3& f : forces) maxNormSq = std::max(maxNormSq, f.length_squared());
    return std::sqrt(maxNormSq);
  };
  auto maxAbsPress = [](const std::array<double, 6>& p) -> double
  {
    double m = 0.0;
    for (double v : p) m = std::max(m, std::abs(v));
    return m;
  };

  // Continuous unwrapped coordinates [x0..x_{N-1}, y0..y_{N-1}, z0..z_{N-1}] so PBC crossings never jump s_k.
  std::vector<double> curX(n), curY(n), curZ(n);
  for (std::size_t s = 0; s < n; ++s)
  {
    const double3 ru = state.unwrappedPositionBySlot(s);
    curX[s] = ru.x;
    curY[s] = ru.y;
    curZ[s] = ru.z;
  }

  auto syncUnwrappedToState =
      [&](const std::vector<double>& ux, const std::vector<double>& uy, const std::vector<double>& uz)
  {
    for (std::size_t s = 0; s < n; ++s)
    {
      state.atoms[s].image = int3(0, 0, 0);
      state.atoms[s].position = double3(ux[s], uy[s], uz[s]);
      cell.wrapPositionAndUpdateImage(state.atoms[s].position, state.atoms[s].image);
    }
  };

  auto evalUnwrapped = [&](const std::vector<double>& ux, const std::vector<double>& uy, const std::vector<double>& uz,
                           FLEvaluationResult& dst)
  {
    if (onGpu)
    {
      syncUnwrappedToState(ux, uy, uz);
      evaluator.evaluateInto(state, dst, false, true);
    }
    else
    {
      std::memcpy(evaluator.evalRx.data(), ux.data(), n * sizeof(double));
      std::memcpy(evaluator.evalRy.data(), uy.data(), n * sizeof(double));
      std::memcpy(evaluator.evalRz.data(), uz.data(), n * sizeof(double));
      evaluator.evaluatePreUnwrappedInto(cell, dst, false, true);
    }
  };

  FLEvaluationResult curEval{};
  curEval.forcesBySlot.resize(n);
  evalUnwrapped(curX, curY, curZ, curEval);

  FLMinimizationSummary summary{};
  summary.optimizer = onGpu ? "lbfgs_cuda_gpu" : "lbfgs_cpu";
  summary.evaluations = 1;
  summary.initialPEKcalMol = curEval.energy.pe;
  summary.finalPEKcalMol = curEval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(curEval.forcesBySlot);

  if (ftolKcalMolA > 0.0 && summary.maxAtomForceNormKcalMolA <= ftolKcalMolA)
  {
    syncUnwrappedToState(curX, curY, curZ);
    evaluator.evaluateInto(state, curEval, true, true);
    summary.maxAbsPressureAtm = maxAbsPress(curEval.pressureAtm);
    summary.converged = true;
    summary.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - optStart).count();
    return summary;
  }

  constexpr std::size_t kHistoryM = 8;
  struct LbfgsPair
  {
    std::vector<double> sx, sy, sz;
    std::vector<double> yx, yy, yz;
    double rho{0.0};
    double yyDot{0.0};
  };
  std::deque<LbfgsPair> history;

  std::vector<double> dirX(n), dirY(n), dirZ(n);
  std::vector<double> trialX(n), trialY(n), trialZ(n);
  FLEvaluationResult candEval{};
  candEval.forcesBySlot.resize(n);

  auto dot3 = [&](const std::vector<double>& ax, const std::vector<double>& ay, const std::vector<double>& az,
                  const std::vector<double>& bx, const std::vector<double>& by, const std::vector<double>& bz) -> double
  {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      sum += ax[i] * bx[i] + ay[i] * by[i] + az[i] * bz[i];
    }
    return sum;
  };

  for (std::size_t iter = 1; iter <= maxIterations && summary.evaluations < maxEvaluations; ++iter)
  {
    summary.iterations = iter;

    // Two-loop L-BFGS recursion on gradient g = -F -> compute search direction p = -H_k g (so F . p > 0)
    for (std::size_t i = 0; i < n; ++i)
    {
      const double3& f = curEval.forcesBySlot[i];
      dirX[i] = -f.x;
      dirY[i] = -f.y;
      dirZ[i] = -f.z;
    }

    const std::size_t hCount = history.size();
    std::array<double, kHistoryM> alphas{};
    for (std::size_t k = hCount; k > 0; --k)
    {
      const LbfgsPair& hp = history[k - 1];
      const double a = hp.rho * dot3(hp.sx, hp.sy, hp.sz, dirX, dirY, dirZ);
      alphas[k - 1] = a;
      for (std::size_t i = 0; i < n; ++i)
      {
        dirX[i] -= a * hp.yx[i];
        dirY[i] -= a * hp.yy[i];
        dirZ[i] -= a * hp.yz[i];
      }
    }

    double gamma = 1.0e-3;
    if (hCount > 0)
    {
      const LbfgsPair& last = history.back();
      if (last.rho > 0.0 && last.yyDot > 0.0)
      {
        gamma = std::clamp(1.0 / (last.rho * last.yyDot), 1.0e-6, 100.0);
      }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
      dirX[i] *= gamma;
      dirY[i] *= gamma;
      dirZ[i] *= gamma;
    }

    for (std::size_t k = 0; k < hCount; ++k)
    {
      const LbfgsPair& hp = history[k];
      const double beta = hp.rho * dot3(hp.yx, hp.yy, hp.yz, dirX, dirY, dirZ);
      const double diff = alphas[k] - beta;
      for (std::size_t i = 0; i < n; ++i)
      {
        dirX[i] += diff * hp.sx[i];
        dirY[i] += diff * hp.sy[i];
        dirZ[i] += diff * hp.sz[i];
      }
    }

    // Descent direction p = -dir
    double fDotP = 0.0;
    double maxDirComp = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      dirX[i] = -dirX[i];
      dirY[i] = -dirY[i];
      dirZ[i] = -dirZ[i];
      const double3& f = curEval.forcesBySlot[i];
      fDotP += f.x * dirX[i] + f.y * dirY[i] + f.z * dirZ[i];
      maxDirComp = std::max({maxDirComp, std::abs(dirX[i]), std::abs(dirY[i]), std::abs(dirZ[i])});
    }

    if (!(fDotP > 0.0) || !(maxDirComp > 0.0))
    {
      history.clear();
      fDotP = 0.0;
      maxDirComp = 0.0;
      for (std::size_t i = 0; i < n; ++i)
      {
        const double3& f = curEval.forcesBySlot[i];
        dirX[i] = 1.0e-3 * f.x;
        dirY[i] = 1.0e-3 * f.y;
        dirZ[i] = 1.0e-3 * f.z;
        fDotP += f.x * dirX[i] + f.y * dirY[i] + f.z * dirZ[i];
        maxDirComp = std::max({maxDirComp, std::abs(dirX[i]), std::abs(dirY[i]), std::abs(dirZ[i])});
      }
    }
    if (!(maxDirComp > 0.0)) break;

    const double basePE = curEval.energy.pe;
    const double maxAlphaAllowed = dmaxA / maxDirComp;
    double alpha = std::min(1.0, maxAlphaAllowed);
    bool accepted = false;

    for (std::size_t ls = 0; ls < 16 && summary.evaluations < maxEvaluations; ++ls)
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        trialX[i] = curX[i] + alpha * dirX[i];
        trialY[i] = curY[i] + alpha * dirY[i];
        trialZ[i] = curZ[i] + alpha * dirZ[i];
      }
      evalUnwrapped(trialX, trialY, trialZ, candEval);
      ++summary.evaluations;
      if (isFiniteValue(candEval.energy.pe) &&
          (candEval.energy.pe <= basePE - 1.0e-4 * alpha * fDotP || (candEval.energy.pe < basePE && ls >= 4)))
      {
        accepted = true;
        break;
      }
      alpha *= 0.4;
    }

    if (!accepted)
    {
      if (!history.empty())
      {
        history.clear();
        continue;
      }
      break;
    }

    // Update L-BFGS curvature pair (s_k, y_k = g_{k+1} - g_k = F_k - F_{k+1})
    LbfgsPair pair{};
    pair.sx.resize(n);
    pair.sy.resize(n);
    pair.sz.resize(n);
    pair.yx.resize(n);
    pair.yy.resize(n);
    pair.yz.resize(n);
    double syDot = 0.0;
    double sNormSq = 0.0;
    double yNormSq = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      const double sx = trialX[i] - curX[i];
      const double sy = trialY[i] - curY[i];
      const double sz = trialZ[i] - curZ[i];
      const double3& fOld = curEval.forcesBySlot[i];
      const double3& fNew = candEval.forcesBySlot[i];
      const double yx = fOld.x - fNew.x;
      const double yy = fOld.y - fNew.y;
      const double yz = fOld.z - fNew.z;
      pair.sx[i] = sx;
      pair.sy[i] = sy;
      pair.sz[i] = sz;
      pair.yx[i] = yx;
      pair.yy[i] = yy;
      pair.yz[i] = yz;
      syDot += sx * yx + sy * yy + sz * yz;
      sNormSq += sx * sx + sy * sy + sz * sz;
      yNormSq += yx * yx + yy * yy + yz * yz;
    }
    if (syDot > 1.0e-14 * std::sqrt(sNormSq * yNormSq))
    {
      pair.rho = 1.0 / syDot;
      pair.yyDot = yNormSq;
      if (history.size() >= kHistoryM) history.pop_front();
      history.push_back(std::move(pair));
    }

    const double actualMaxStep = alpha * maxDirComp;
    curX.swap(trialX);
    curY.swap(trialY);
    curZ.swap(trialZ);
    std::swap(curEval, candEval);
    summary.finalPEKcalMol = curEval.energy.pe;
    summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(curEval.forcesBySlot);

    if (ftolKcalMolA > 0.0 && summary.maxAtomForceNormKcalMolA <= ftolKcalMolA)
    {
      summary.converged = true;
      break;
    }
    if (etolRel > 0.0 && iter > 3 && actualMaxStep < 0.5 * dmaxA)
    {
      const double denom = 0.5 * (std::abs(basePE) + std::abs(curEval.energy.pe)) + 1.0e-12;
      if (std::abs(curEval.energy.pe - basePE) <= etolRel * denom)
      {
        summary.converged = true;
        break;
      }
    }
  }

  syncUnwrappedToState(curX, curY, curZ);
  evaluator.evaluateInto(state, curEval, true, true);
  summary.finalPEKcalMol = curEval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceNorm(curEval.forcesBySlot);
  summary.maxAbsPressureAtm = maxAbsPress(curEval.pressureAtm);
  summary.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - optStart).count();
  return summary;
}

FLMinimizationSummary minimizeFixedCellStructure(FLState& state, FLForceFieldEvaluator& evaluator,
                                                 FLOptimizerKind optimizer, double etolRel, double ftolKcalMolA,
                                                 double dmaxA, std::size_t maxIterations, std::size_t maxEvaluations)
{
  if (optimizer == FLOptimizerKind::LBFGS)
  {
    return minimizeFixedCellLBFGS(state, evaluator, etolRel, ftolKcalMolA, dmaxA, maxIterations, maxEvaluations);
  }
  return minimizeFixedCellFIRE(state, evaluator, etolRel, ftolKcalMolA, dmaxA, maxIterations, maxEvaluations);
}

nlohmann::json FLCOMCheckSummary::toJson() const
{
  return {{"COM_every_step_max_A", this->maxEveryStepCOMDriftA},
          {"force_residual_max_kcal_mol_A", this->maxResidualForceNormKcalMolA},
          {"checked_steps", this->checkedSteps},
          {"reference_A", {this->referenceCOM.x, this->referenceCOM.y, this->referenceCOM.z}},
          {"pass_COM", this->passCOM},
          {"model", this->modelDescription}};
}

nlohmann::json FLFailureRecord::toJson() const
{
  return {{"status", "failed"},           {"stage", this->stage},
          {"direction", this->direction}, {"last_completed_step", this->lastCompletedStep},
          {"seed", this->seed},           {"error", this->errorMessage}};
}

FLSwitchingSession::FLSwitchingSession(const FLEinsteinAnchor& anchor, const FLSwitchingSettings& settings,
                                       const double3& initialCOM, const std::optional<std::filesystem::path>& outputDir)
    : anchor_(anchor),
      settings_(settings),
      initialCOM_(initialCOM),
      outputDir_(outputDir),
      eq_(settings.endpointEquilibrationSteps),
      sw_(settings.switchStepsEach),
      nTypes_(anchor.typeTable.size()),
      lowerEndpointStep_(static_cast<double>(eq_ + sw_) + 0.5 * static_cast<double>(eq_)),
      upperEndpointStep_(static_cast<double>(2 * eq_ + sw_)),
      endpointTypeSums_(nTypes_)
{
  if (settings.switchStepsEach < 2 || !(settings.dtFs > 0.0) || !(settings.temperatureK > 0.0) ||
      !(settings.tauThermostatFs > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid FLSwitchingSettings");
  }
  if (settings.thermostat == FLThermostatKind::GlobalCSVR && settings.model == kProjectedLangevinModelId)
  {
    throw std::invalid_argument("[FrenkelLadd]: GlobalCSVR cannot use the ProjectedLangevin method ID");
  }
  if (settings.thermostat == FLThermostatKind::ProjectedLangevin &&
      (settings.model.empty() || settings.model == kBaselineCsvrModelId))
  {
    throw std::invalid_argument(
        "[FrenkelLadd]: ProjectedLangevin thermostat requires a separate method ID (cannot use baseline "
        "'R2-P-v1-cp01')");
  }

  if (this->outputDir_.has_value())
  {
    std::filesystem::create_directories(*this->outputDir_);
    if (std::filesystem::exists(*this->outputDir_ / "forward.dat") ||
        std::filesystem::exists(*this->outputDir_ / "numerical.json"))
    {
      throw std::runtime_error(std::format("[FrenkelLadd]: refusing to overwrite existing switching records in '{}'",
                                           this->outputDir_->string()));
    }
    this->forwardOut_.open(*this->outputDir_ / "forward.dat");
    this->backwardOut_.open(*this->outputDir_ / "backward.dat");
    this->comSpringsOut_.open(*this->outputDir_ / "com_springs.dat");
    this->comForceOut_.open(*this->outputDir_ / "com_force.dat");
    std::print(this->forwardOut_, "# Ureal_minus_UEC lambda\n");
    std::print(this->backwardOut_, "# Ureal_minus_UEC lambda\n");
    std::print(this->comSpringsOut_, "# step lambda xcm ycm zcm U_EC_by_type...\n");
    std::print(this->comForceOut_, "# step xcm ycm zcm Fx Fy Fz\n");
  }

  this->output_.forwardSamples.reserve(this->sw_ + 1);
  this->output_.backwardSamples.reserve(this->sw_ + 1);
  this->output_.forwardTimestamped.reserve(this->sw_ + 1);
  this->output_.backwardTimestamped.reserve(this->sw_ + 1);
  this->output_.comCheck.referenceCOM = this->initialCOM_;
  this->output_.comCheck.modelDescription = (settings.thermostat == FLThermostatKind::ProjectedLangevin)
                                                ? "R2-P-v1 mass projection, COM-projected Langevin (BAOAB)"
                                                : "R2-P-v1 mass projection, CSVR unchanged";
}

std::string FLSwitchingSession::directionForStep(std::size_t step, std::size_t eqSteps, std::size_t swSteps)
{
  if (step == 0 || step < eqSteps) return "equilibration_lambda0";
  if (step <= eqSteps + swSteps) return "forward_switching";
  if (step < 2 * eqSteps + swSteps) return "equilibration_lambda1";
  return "backward_switching";
}

bool FLSwitchingSession::needsTypeEnergies(std::size_t step) const noexcept
{
  return this->settings_.monitorStride > 0 && (step % this->settings_.monitorStride) == 0;
}

void FLSwitchingSession::setActiveStep(std::size_t step)
{
  this->activeStep_ = step;
  this->activeDirection_ = directionForStep(step, this->eq_, this->sw_);
}

void FLSwitchingSession::recordStep(std::size_t step, double lambdaVal, double dEnergyKcalMol, const double3& com,
                                    const double3& residualForce, std::span<const double> typeEnergies)
{
  const double drift = (com - this->initialCOM_).length();
  const double resNorm = residualForce.length();
  if (!isFiniteValue(lambdaVal) || !isFiniteValue(dEnergyKcalMol) || !isFiniteValue(drift) || !isFiniteValue(resNorm))
  {
    throw std::runtime_error("[FrenkelLadd]: non-finite energy, COM, or residual force encountered during switching");
  }

  this->output_.comCheck.maxEveryStepCOMDriftA = std::max(this->output_.comCheck.maxEveryStepCOMDriftA, drift);
  this->output_.comCheck.maxResidualForceNormKcalMolA =
      std::max(this->output_.comCheck.maxResidualForceNormKcalMolA, resNorm);
  ++this->output_.comCheck.checkedSteps;

  if (this->comForceOut_.is_open())
  {
    std::print(this->comForceOut_, "{} {:.17g} {:.17g} {:.17g} {:.9g} {:.9g} {:.9g}\n", step, com.x, com.y, com.z,
               residualForce.x, residualForce.y, residualForce.z);
  }

  if (this->needsTypeEnergies(step))
  {
    if (typeEnergies.size() != this->nTypes_)
    {
      throw std::invalid_argument("[FrenkelLadd]: missing per-type spring energies at monitor step");
    }
    if (this->comSpringsOut_.is_open())
    {
      std::print(this->comSpringsOut_, "{} {:.17g} {:.17g} {:.17g} {:.17g}", step, lambdaVal, com.x, com.y, com.z);
      for (double eType : typeEnergies)
      {
        std::print(this->comSpringsOut_, " {:.17g}", eType);
      }
      std::print(this->comSpringsOut_, "\n");
    }
    const double stepReal = static_cast<double>(step);
    if (stepReal > this->lowerEndpointStep_ && stepReal < this->upperEndpointStep_ &&
        std::abs(lambdaVal - 1.0) < 1.0e-10)
    {
      for (std::size_t k = 0; k < this->nTypes_; ++k)
      {
        this->endpointTypeSums_[k].add(typeEnergies[k]);
      }
      ++this->endpointSamples_;
    }
  }

  const bool recordStep0 = (step == 0 && this->eq_ == 0);
  if ((step >= this->eq_ && step <= this->eq_ + this->sw_) && (step > 0 || recordStep0))
  {
    this->output_.forwardSamples.push_back(SwitchingSample{dEnergyKcalMol, lambdaVal});
    this->output_.forwardTimestamped.push_back(TimestampedSwitchingSample{step, dEnergyKcalMol, lambdaVal});
    if (this->forwardOut_.is_open())
    {
      std::print(this->forwardOut_, "{:.17g} {:.17g}\n", dEnergyKcalMol, lambdaVal);
    }
  }
  if (step >= 2 * this->eq_ + this->sw_ && step <= 2 * this->eq_ + 2 * this->sw_ && step > 0)
  {
    this->output_.backwardSamples.push_back(SwitchingSample{dEnergyKcalMol, lambdaVal});
    this->output_.backwardTimestamped.push_back(TimestampedSwitchingSample{step, dEnergyKcalMol, lambdaVal});
    if (this->backwardOut_.is_open())
    {
      std::print(this->backwardOut_, "{:.17g} {:.17g}\n", dEnergyKcalMol, lambdaVal);
    }
  }
}

FLSwitchingRunOutput FLSwitchingSession::finalize()
{
  this->output_.comCheck.passCOM = (this->output_.comCheck.maxEveryStepCOMDriftA <= 1.0e-5 &&
                                    this->output_.comCheck.maxResidualForceNormKcalMolA <= 1.0e-8);

  const EinsteinReferenceResult ecRef = computeEinsteinReference(
      this->anchor_.typeTable, this->anchor_.referenceVolumeA3, this->settings_.temperatureK, this->anchor_.nrep);
  const SwitchingPathIntegral iFwd = integrateSwitchingSamples(this->output_.forwardSamples, true, this->sw_);
  const SwitchingPathIntegral iRev = integrateSwitchingSamples(this->output_.backwardSamples, false, this->sw_);
  const double workKcalMol = 0.5 * (iFwd.integralKcalMol - iRev.integralKcalMol);
  const double qSignedKcalMol = -0.5 * (iFwd.integralKcalMol + iRev.integralKcalMol);
  const double fRawTotal = ecRef.fECTotalKcalMol + workKcalMol;
  const double fCellTotal = fRawTotal + ecRef.fCOMTotalKcalMol;
  const double invN = 1.0 / static_cast<double>(ecRef.totalAtoms);

  this->output_.analysis.totalAtoms = ecRef.totalAtoms;
  this->output_.analysis.nrep = ecRef.nrep;
  this->output_.analysis.totalMassU = ecRef.totalMassU;
  this->output_.analysis.massWeightedComplianceA2MolPerKcal = ecRef.massWeightedComplianceA2MolPerKcal;
  this->output_.analysis.minimumSpringKcalMolA2 = ecRef.minimumSpringKcalMolA2;
  this->output_.analysis.omegaRadPerSec = ecRef.omegaRadPerSec;
  this->output_.analysis.endpointTargetKcalMol = ecRef.endpointTargetKcalMol;
  this->output_.analysis.temperatureK = this->settings_.temperatureK;
  this->output_.analysis.externalPressureAtm = this->settings_.externalPressureAtm;
  this->output_.analysis.volumeA3 = this->anchor_.referenceVolumeA3;
  this->output_.analysis.fECTotalKcalMol = ecRef.fECTotalKcalMol;
  this->output_.analysis.fCOMTotalKcalMol = ecRef.fCOMTotalKcalMol;
  this->output_.analysis.iForwardTotalKcalMol = iFwd.integralKcalMol;
  this->output_.analysis.iReverseTotalKcalMol = iRev.integralKcalMol;
  this->output_.analysis.wRealMinusECTotalKcalMol = workKcalMol;
  this->output_.analysis.qSignedTotalKcalMol = qSignedKcalMol;
  this->output_.analysis.fRawKcalMolAtom = fRawTotal * invN;
  this->output_.analysis.fRawKJMolAtom = fRawTotal * Constants::SI::kcalToKJ * invN;
  this->output_.analysis.fCOMKJMolAtom = ecRef.fCOMTotalKcalMol * Constants::SI::kcalToKJ * invN;
  this->output_.analysis.fCorrectedKJMolAtom = fCellTotal * Constants::SI::kcalToKJ * invN;
  this->output_.analysis.pvKJMolAtom =
      (this->settings_.externalPressureAtm * this->anchor_.referenceVolumeA3 * Constants::SI::atmA3ToKJMol) * invN;
  this->output_.analysis.gCorrectedKJMolAtom =
      this->output_.analysis.fCorrectedKJMolAtom + this->output_.analysis.pvKJMolAtom;
  this->output_.analysis.absDissipationKJMolAtom = std::abs(qSignedKcalMol) * Constants::SI::kcalToKJ * invN;
  this->output_.analysis.switchSamplesForward = iFwd.sampleCount;
  this->output_.analysis.switchSamplesReverse = iRev.sampleCount;
  this->output_.analysis.seed = this->settings_.seed;
  this->output_.analysis.model = this->settings_.model;
  this->output_.analysis.status = "numerical_only_pending_phase_and_sampling_review";
  this->output_.analysis.validatedF = false;

  if (this->endpointSamples_ > 0)
  {
    EndpointEquipartitionReport ep{};
    ep.sampleCount = this->endpointSamples_;
    ep.targetEnergyKcalMol = ecRef.endpointTargetKcalMol;
    ExactAccumulator totalMean{};
    ExactAccumulator totalTarget{};
    for (std::size_t k = 0; k < this->nTypes_; ++k)
    {
      ep.typeIds.push_back(this->anchor_.typeTable[k].typeId);
      const double meanE = this->endpointTypeSums_[k].total() / static_cast<double>(this->endpointSamples_);
      ep.meanEnergyKcalMol.push_back(meanE);
      ep.byTypeRatio.push_back(meanE / ecRef.endpointTargetKcalMol[k]);
      totalMean.add(meanE);
      totalTarget.add(ecRef.endpointTargetKcalMol[k]);
    }
    ep.totalRatio = totalMean.total() / totalTarget.total();
    this->output_.lambda1Endpoint = ep;
    this->output_.analysis.lambda1Endpoint = ep;
  }

  if (this->outputDir_.has_value())
  {
    this->forwardOut_.close();
    this->backwardOut_.close();
    this->comSpringsOut_.close();
    this->comForceOut_.close();

    {
      std::ofstream volOut(*this->outputDir_ / "volume.dat");
      std::print(volOut, "{:.17g}\n", this->anchor_.referenceVolumeA3);
    }
    {
      std::ofstream fkOut(*this->outputDir_ / "force_k.dat");
      std::print(fkOut, "# type count mass_u k_kcal_mol_A2 mean_MSD_A2\n");
      for (const EinsteinTypeEntry& entry : this->anchor_.typeTable)
      {
        std::print(fkOut, "{} {} {:.17g} {:.17g} {:.17g}\n", entry.typeId, entry.count, entry.massU,
                   entry.springKcalMolA2, entry.msdA2);
      }
    }
    {
      std::ofstream comJsonOut(*this->outputDir_ / "COM_check.json");
      comJsonOut << this->output_.comCheck.toJson().dump(2) << '\n';
    }
    if (this->output_.lambda1Endpoint.has_value())
    {
      std::ofstream epOut(*this->outputDir_ / "einstein_endpoint.json");
      const nlohmann::json epJson = {{"samples", this->output_.lambda1Endpoint->sampleCount},
                                     {"type_ids", this->output_.lambda1Endpoint->typeIds},
                                     {"target_kcal_mol", this->output_.lambda1Endpoint->targetEnergyKcalMol},
                                     {"by_type_ratio", this->output_.lambda1Endpoint->byTypeRatio},
                                     {"total_ratio", this->output_.lambda1Endpoint->totalRatio},
                                     {"interpretation", "descriptive only, no sampling pass or uncertainty assigned"}};
      epOut << epJson.dump(2) << '\n';
    }

    const std::filesystem::path condPath = *this->outputDir_ / "conditions.json";
    if (!std::filesystem::exists(condPath))
    {
      nlohmann::json typesArr = nlohmann::json::array();
      for (const EinsteinTypeEntry& t : this->anchor_.typeTable)
      {
        typesArr.push_back({t.typeId, t.count, t.massU});
      }
      nlohmann::json outCond = {
          {"model", this->settings_.model},
          {"settings",
           {{"temperature_K", this->settings_.temperatureK},
            {"external_pressure_atm", this->settings_.externalPressureAtm},
            {"seed", this->settings_.seed},
            {"dt_fs", this->settings_.dtFs},
            {"endpoint_eq_ps", (static_cast<double>(this->eq_) * this->settings_.dtFs) / 1000.0},
            {"switch_ps_each", (static_cast<double>(this->sw_) * this->settings_.dtFs) / 1000.0}}},
          {"replication", {{"nrep", this->anchor_.nrep}, {"N", ecRef.totalAtoms}, {"types", std::move(typesArr)}}}};
      if (this->settings_.thermostat == FLThermostatKind::ProjectedLangevin)
      {
        outCond["settings"]["thermostat"] = "projected_langevin_baoab";
        outCond["settings"]["tau_thermostat_fs"] = this->settings_.tauThermostatFs;
      }
      std::ofstream condOut(condPath);
      condOut << outCond.dump(2) << '\n';
    }

    this->output_.analysis.inputSha256["forward.dat"] = sha256HexFile(*this->outputDir_ / "forward.dat");
    this->output_.analysis.inputSha256["backward.dat"] = sha256HexFile(*this->outputDir_ / "backward.dat");
    this->output_.analysis.inputSha256["force_k.dat"] = sha256HexFile(*this->outputDir_ / "force_k.dat");
    this->output_.analysis.inputSha256["volume.dat"] = sha256HexFile(*this->outputDir_ / "volume.dat");
    if (std::filesystem::exists(condPath))
    {
      this->output_.analysis.inputSha256["conditions.json"] = sha256HexFile(condPath);
    }
    if (!this->anchor_.referenceDigest.empty())
    {
      this->output_.analysis.inputSha256["spring_reference"] = this->anchor_.referenceDigest;
    }

    nlohmann::json numJson = this->output_.analysis.toJson();
    numJson["COM_every_step"] = this->output_.comCheck.toJson();
    std::ofstream numOut(*this->outputDir_ / "numerical.json");
    numOut << numJson.dump(2) << '\n';
  }

  return std::move(this->output_);
}

void FLSwitchingSession::writeFailureIfOutputDir(std::string_view errorMessage) const
{
  if (this->outputDir_.has_value())
  {
    writeFailureJson(*this->outputDir_,
                     FLFailureRecord{"fixed_cell_switching", this->activeDirection_, this->activeStep_,
                                     this->settings_.seed, std::string(errorMessage)});
  }
}

FLSwitchingRunOutput runFixedCellSwitchingCustomPotential(FLState& state, const FLPotentialCallback& potentialCallback,
                                                          const FLEinsteinAnchor& anchor,
                                                          const FLSwitchingSettings& settings,
                                                          const std::optional<std::filesystem::path>& outputDir)
{
  const double3 initialCOM = state.atoms.empty() ? double3{} : state.computeUnwrappedCOM();
  FLSwitchingSession session(anchor, settings, initialCOM, outputDir);

  try
  {
    // Separate RNG instances seeded with `settings.seed`, matching LAMMPS `velocity create` and `fix temp/csvr`.
    RandomNumber velocityRng(static_cast<std::size_t>(settings.seed));
    RandomNumber csvrRng(static_cast<std::size_t>(settings.seed));
    initializeGaussianVelocities(state, settings.temperatureK, velocityRng);

    const std::size_t eq = settings.endpointEquilibrationSteps;
    const std::size_t sw = settings.switchStepsEach;
    const std::size_t totalSteps = 2 * (eq + sw);

    // Initial force evaluation at j = 0 (lambda = 0).
    session.setActiveStep(0uz);
    auto [uReal0, fReal0] = potentialCallback(state);
    FLEinsteinEvaluation ec0 = evaluateEinsteinCrystal(state, anchor);
    FLMixedForceResult mixed = computeMixedAndProjectedForces(state, uReal0, fReal0, ec0, 0.0);
    session.recordStep(0uz, mixed.lambda, mixed.dEnergyKcalMol, state.computeUnwrappedCOM(),
                       mixed.netForceAfterProjection, ec0.energyByTypeIndex);

    const double halfDtAccel = 0.5 * settings.dtFs * Constants::MD::ftm2v;
    const double halfDtFs = 0.5 * settings.dtFs;
    const auto loopStart = std::chrono::steady_clock::now();

    // Velocity Verlet + COM force projection + thermostat loop (Sec. 8 / Sec. 12.2).
    for (std::size_t j = 1; j <= totalSteps; ++j)
    {
      session.setActiveStep(j);

      if (settings.thermostat == FLThermostatKind::ProjectedLangevin)
      {
        // COM-projected BAOAB: B(dt/2) -> A(dt/2) -> projected O(dt) -> A(dt/2) -> F(lambda) -> B(dt/2)
        for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
        {
          const double invMass = 1.0 / state.massesBySlot[slot];
          state.atoms[slot].velocity += (halfDtAccel * invMass) * mixed.projectedForcesBySlot[slot];
          state.atoms[slot].position += halfDtFs * state.atoms[slot].velocity;
        }
        applyProjectedLangevinOU(state, settings.temperatureK, settings.tauThermostatFs, settings.dtFs, settings.seed,
                                 j);
        for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
        {
          state.atoms[slot].position += halfDtFs * state.atoms[slot].velocity;
        }
        state.wrapAllPositions();

        const double lam = lambdaAtStep(j, eq, sw);
        auto [uReal, fReal] = potentialCallback(state);
        FLEinsteinEvaluation ec = evaluateEinsteinCrystal(state, anchor);
        mixed = computeMixedAndProjectedForces(state, uReal, fReal, ec, lam);

        for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
        {
          const double invMass = 1.0 / state.massesBySlot[slot];
          state.atoms[slot].velocity += (halfDtAccel * invMass) * mixed.projectedForcesBySlot[slot];
        }
        const double3 vComEps = computeComVelocity(state);
        for (FLAtomRecord& atom : state.atoms)
        {
          atom.velocity -= vComEps;
        }
        session.recordStep(j, mixed.lambda, mixed.dEnergyKcalMol, state.computeUnwrappedCOM(),
                           mixed.netForceAfterProjection, ec.energyByTypeIndex);
      }
      else
      {
        // Baseline GlobalCSVR: first half-step velocity kick, full-step position drift, second half-kick, momentum
        // rescale, global CSVR.
        for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
        {
          const double invMass = 1.0 / state.massesBySlot[slot];
          state.atoms[slot].velocity += (halfDtAccel * invMass) * mixed.projectedForcesBySlot[slot];
          state.atoms[slot].position += settings.dtFs * state.atoms[slot].velocity;
        }
        state.wrapAllPositions();

        const double lam = lambdaAtStep(j, eq, sw);
        auto [uReal, fReal] = potentialCallback(state);
        FLEinsteinEvaluation ec = evaluateEinsteinCrystal(state, anchor);
        mixed = computeMixedAndProjectedForces(state, uReal, fReal, ec, lam);

        for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
        {
          const double invMass = 1.0 / state.massesBySlot[slot];
          state.atoms[slot].velocity += (halfDtAccel * invMass) * mixed.projectedForcesBySlot[slot];
        }

        removeLinearMomentumRescale(state);
        (void)applyGlobalCSVR(state, settings.temperatureK, settings.tauThermostatFs, settings.dtFs, csvrRng);

        session.recordStep(j, mixed.lambda, mixed.dEnergyKcalMol, state.computeUnwrappedCOM(),
                           mixed.netForceAfterProjection, ec.energyByTypeIndex);
      }
    }

    const double loopSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - loopStart).count();
    FLSwitchingRunOutput out = session.finalize();
    out.mdLoopWallSeconds = loopSec;
    return out;
  }
  catch (const std::exception& ex)
  {
    session.writeFailureIfOutputDir(ex.what());
    throw;
  }
}

FLSwitchingRunOutput runFixedCellSwitching(FLState& state, FLForceFieldEvaluator& evaluator,
                                           const FLEinsteinAnchor& anchor, const FLSwitchingSettings& settings,
                                           const std::optional<std::filesystem::path>& outputDir,
                                           const FLLammpsDataFile* templateDataForOutput)
{
  auto runCpuZeroAllocFast = [&]() -> FLSwitchingRunOutput
  {
    if (state.atoms.size() != evaluator.atomCount || state.atoms.size() + 1 != anchor.x0UnwrappedById.size())
    {
      throw std::invalid_argument("[FrenkelLadd]: state/evaluator/anchor atom count mismatch");
    }

    FLSwitchingSession session(anchor, settings, state.computeUnwrappedCOM(), outputDir);

    try
    {
      RandomNumber velocityRng(static_cast<std::size_t>(settings.seed));
      RandomNumber csvrRng(static_cast<std::size_t>(settings.seed));
      initializeGaussianVelocities(state, settings.temperatureK, velocityRng);

      const std::size_t n = state.atoms.size();
      const std::size_t nTypes = anchor.typeTable.size();
      const std::size_t eq = settings.endpointEquilibrationSteps;
      const std::size_t sw = settings.switchStepsEach;
      const std::size_t totalSteps = 2 * (eq + sw);

      // Precompute flat slot-indexed Einstein anchor arrays and inverse masses once (zero allocations in MD loop)
      std::vector<std::size_t> typeToTableIndex(anchor.springByType.size(), 0uz);
      for (std::size_t idx = 0; idx < nTypes; ++idx)
      {
        typeToTableIndex[anchor.typeTable[idx].typeId] = idx;
      }
      std::vector<double3> x0BySlot(n);
      std::vector<double> springBySlot(n);
      std::vector<double> invMassBySlot(n);
      std::vector<double> langNoiseScaleBySlot(n);
      std::vector<std::uint32_t> atomIdBySlot(n);
      std::vector<std::uint16_t> typeIdxBySlot(n);
      const bool useProjectedLangevin = (settings.thermostat == FLThermostatKind::ProjectedLangevin);
      const double langC1 = std::exp(-settings.dtFs / settings.tauThermostatFs);
      const double langC2 = std::sqrt(std::max(0.0, 1.0 - langC1 * langC1) *
                                      (Constants::MD::boltz * settings.temperatureK) / Constants::MD::mvv2e);
      for (std::size_t s = 0; s < n; ++s)
      {
        const FLAtomRecord& atom = state.atoms[s];
        x0BySlot[s] = anchor.x0UnwrappedById[atom.id];
        springBySlot[s] = anchor.springByType[atom.type];
        invMassBySlot[s] = 1.0 / state.massesBySlot[s];
        langNoiseScaleBySlot[s] = langC2 / std::sqrt(state.massesBySlot[s]);
        atomIdBySlot[s] = static_cast<std::uint32_t>(atom.id);
        typeIdxBySlot[s] = static_cast<std::uint16_t>(typeToTableIndex[atom.type]);
      }

      FLEvaluationResult evalBuf{};
      evalBuf.forcesBySlot.resize(n);
      std::vector<double3> fUsed(n);
      std::vector<double> typeEnergyScratch(nTypes, 0.0);
      std::vector<ExactAccumulator> typeAccScratch(nTypes);

      const double dtFs = settings.dtFs;
      const double halfDtAccel = 0.5 * settings.dtFs * Constants::MD::ftm2v;
      const double totalMassU = state.totalMassU;
      const double invTotalMass = 1.0 / totalMassU;
      const std::size_t nu = 3 * n - 3;
      const double nuReal = static_cast<double>(nu);
      const double csvrA = std::exp(-settings.dtFs / settings.tauThermostatFs);
      const double csvrTargetK = 0.5 * nuReal * Constants::MD::boltz * settings.temperatureK;

      auto evalMixProjectAndRecord = [&](std::size_t step, double lam, bool doSecondKickAndThermostat)
      {
        const bool needTypeEnergies = session.needsTypeEnergies(step);
        if (needTypeEnergies)
        {
          for (ExactAccumulator& acc : typeAccScratch) acc = ExactAccumulator{};
        }

        const double wReal = 1.0 - lam;
        ExactAccumulator uECAcc{};
        ExactAccumulator gxAcc{};
        ExactAccumulator gyAcc{};
        ExactAccumulator gzAcc{};
        ExactAccumulator comXAcc{};
        ExactAccumulator comYAcc{};
        ExactAccumulator comZAcc{};

        double uECBlk = 0.0;
        double gxBlk = 0.0;
        double gyBlk = 0.0;
        double gzBlk = 0.0;
        double cxBlk = 0.0;
        double cyBlk = 0.0;
        double czBlk = 0.0;

        const double* __restrict rx = evaluator.evalRx.data();
        const double* __restrict ry = evaluator.evalRy.data();
        const double* __restrict rz = evaluator.evalRz.data();
        const double3* __restrict fReal = evalBuf.forcesBySlot.data();
        const double* __restrict masses = state.massesBySlot.data();

        for (std::size_t s = 0; s < n; ++s)
        {
          const double ux = rx[s] - x0BySlot[s].x;
          const double uy = ry[s] - x0BySlot[s].y;
          const double uz = rz[s] - x0BySlot[s].z;
          const double kSpr = springBySlot[s];
          const double termE = 0.5 * kSpr * (ux * ux + uy * uy + uz * uz);
          uECBlk += termE;
          if (needTypeEnergies)
          {
            typeAccScratch[typeIdxBySlot[s]].add(termE);
          }

          const double gx = wReal * fReal[s].x - lam * kSpr * ux;
          const double gy = wReal * fReal[s].y - lam * kSpr * uy;
          const double gz = wReal * fReal[s].z - lam * kSpr * uz;
          fUsed[s] = double3(gx, gy, gz);
          gxBlk += gx;
          gyBlk += gy;
          gzBlk += gz;

          const double m = masses[s];
          cxBlk += m * rx[s];
          cyBlk += m * ry[s];
          czBlk += m * rz[s];

          if (((s + 1) & 15uz) == 0uz)
          {
            uECAcc.add(uECBlk);
            gxAcc.add(gxBlk);
            gyAcc.add(gyBlk);
            gzAcc.add(gzBlk);
            comXAcc.add(cxBlk);
            comYAcc.add(cyBlk);
            comZAcc.add(czBlk);
            uECBlk = 0.0;
            gxBlk = 0.0;
            gyBlk = 0.0;
            gzBlk = 0.0;
            cxBlk = 0.0;
            cyBlk = 0.0;
            czBlk = 0.0;
          }
        }
        if ((n & 15uz) != 0uz)
        {
          uECAcc.add(uECBlk);
          gxAcc.add(gxBlk);
          gyAcc.add(gyBlk);
          gzAcc.add(gzBlk);
          comXAcc.add(cxBlk);
          comYAcc.add(cyBlk);
          comZAcc.add(czBlk);
        }

        const double uReal = evalBuf.energy.pe;
        const double uEC = uECAcc.total();
        const double dEnergy = uReal - uEC;
        if (!isFiniteValue(dEnergy))
        {
          throw std::runtime_error("[FrenkelLadd]: non-finite energy encountered during switching");
        }

        const double3 accelCorr(gxAcc.total() * invTotalMass, gyAcc.total() * invTotalMass,
                                gzAcc.total() * invTotalMass);
        const double3 com(comXAcc.total() * invTotalMass, comYAcc.total() * invTotalMass,
                          comZAcc.total() * invTotalMass);

        ExactAccumulator rfxAcc{};
        ExactAccumulator rfyAcc{};
        ExactAccumulator rfzAcc{};
        double rfxBlk = 0.0;
        double rfyBlk = 0.0;
        double rfzBlk = 0.0;

        if (!doSecondKickAndThermostat)
        {
          for (std::size_t s = 0; s < n; ++s)
          {
            const double3 fu = fUsed[s] - masses[s] * accelCorr;
            fUsed[s] = fu;
            rfxBlk += fu.x;
            rfyBlk += fu.y;
            rfzBlk += fu.z;
            if (((s + 1) & 15uz) == 0uz)
            {
              rfxAcc.add(rfxBlk);
              rfyAcc.add(rfyBlk);
              rfzAcc.add(rfzBlk);
              rfxBlk = 0.0;
              rfyBlk = 0.0;
              rfzBlk = 0.0;
            }
          }
          if ((n & 15uz) != 0uz)
          {
            rfxAcc.add(rfxBlk);
            rfyAcc.add(rfyBlk);
            rfzAcc.add(rfzBlk);
          }
        }
        else if (useProjectedLangevin)
        {
          ExactAccumulator pxAcc{};
          ExactAccumulator pyAcc{};
          ExactAccumulator pzAcc{};
          double pxBlk = 0.0;
          double pyBlk = 0.0;
          double pzBlk = 0.0;

          for (std::size_t s = 0; s < n; ++s)
          {
            const double m = masses[s];
            const double3 fu = fUsed[s] - m * accelCorr;
            fUsed[s] = fu;
            rfxBlk += fu.x;
            rfyBlk += fu.y;
            rfzBlk += fu.z;

            const double3 v = state.atoms[s].velocity + (halfDtAccel * invMassBySlot[s]) * fu;
            state.atoms[s].velocity = v;
            pxBlk += m * v.x;
            pyBlk += m * v.y;
            pzBlk += m * v.z;

            if (((s + 1) & 15uz) == 0uz)
            {
              rfxAcc.add(rfxBlk);
              rfyAcc.add(rfyBlk);
              rfzAcc.add(rfzBlk);
              pxAcc.add(pxBlk);
              pyAcc.add(pyBlk);
              pzAcc.add(pzBlk);
              rfxBlk = 0.0;
              rfyBlk = 0.0;
              rfzBlk = 0.0;
              pxBlk = 0.0;
              pyBlk = 0.0;
              pzBlk = 0.0;
            }
          }
          if ((n & 15uz) != 0uz)
          {
            rfxAcc.add(rfxBlk);
            rfyAcc.add(rfyBlk);
            rfzAcc.add(rfzBlk);
            pxAcc.add(pxBlk);
            pyAcc.add(pyBlk);
            pzAcc.add(pzBlk);
          }

          // Pure zero-momentum rounding cleanup (NO kinetic-energy rescaling!)
          const double3 vComEps(pxAcc.total() * invTotalMass, pyAcc.total() * invTotalMass,
                                pzAcc.total() * invTotalMass);
          for (std::size_t s = 0; s < n; ++s)
          {
            state.atoms[s].velocity -= vComEps;
          }
        }
        else
        {
          ExactAccumulator pxAcc{};
          ExactAccumulator pyAcc{};
          ExactAccumulator pzAcc{};
          ExactAccumulator mv2BefAcc{};
          double pxBlk = 0.0;
          double pyBlk = 0.0;
          double pzBlk = 0.0;
          double mv2BefBlk = 0.0;

          for (std::size_t s = 0; s < n; ++s)
          {
            const double m = masses[s];
            const double3 fu = fUsed[s] - m * accelCorr;
            fUsed[s] = fu;
            rfxBlk += fu.x;
            rfyBlk += fu.y;
            rfzBlk += fu.z;

            double3 v = state.atoms[s].velocity + (halfDtAccel * invMassBySlot[s]) * fu;
            state.atoms[s].velocity = v;
            pxBlk += m * v.x;
            pyBlk += m * v.y;
            pzBlk += m * v.z;
            mv2BefBlk += m * v.length_squared();

            if (((s + 1) & 15uz) == 0uz)
            {
              rfxAcc.add(rfxBlk);
              rfyAcc.add(rfyBlk);
              rfzAcc.add(rfzBlk);
              pxAcc.add(pxBlk);
              pyAcc.add(pyBlk);
              pzAcc.add(pzBlk);
              mv2BefAcc.add(mv2BefBlk);
              rfxBlk = 0.0;
              rfyBlk = 0.0;
              rfzBlk = 0.0;
              pxBlk = 0.0;
              pyBlk = 0.0;
              pzBlk = 0.0;
              mv2BefBlk = 0.0;
            }
          }
          if ((n & 15uz) != 0uz)
          {
            rfxAcc.add(rfxBlk);
            rfyAcc.add(rfyBlk);
            rfzAcc.add(rfzBlk);
            pxAcc.add(pxBlk);
            pyAcc.add(pyBlk);
            pzAcc.add(pzBlk);
            mv2BefAcc.add(mv2BefBlk);
          }

          const double3 vCom(pxAcc.total() * invTotalMass, pyAcc.total() * invTotalMass, pzAcc.total() * invTotalMass);
          const double keBefore = 0.5 * Constants::MD::mvv2e * mv2BefAcc.total();

          ExactAccumulator mv2AftAcc{};
          double mv2AftBlk = 0.0;
          for (std::size_t s = 0; s < n; ++s)
          {
            const double3 dv = state.atoms[s].velocity - vCom;
            state.atoms[s].velocity = dv;
            mv2AftBlk += masses[s] * dv.length_squared();
            if (((s + 1) & 15uz) == 0uz)
            {
              mv2AftAcc.add(mv2AftBlk);
              mv2AftBlk = 0.0;
            }
          }
          if ((n & 15uz) != 0uz) mv2AftAcc.add(mv2AftBlk);

          const double keAfter = 0.5 * Constants::MD::mvv2e * mv2AftAcc.total();
          const double momScale = (keBefore > 0.0 && keAfter > 0.0) ? std::sqrt(keBefore / keAfter) : 1.0;
          const double kineticK = (keBefore > 0.0 && keAfter > 0.0) ? keBefore : keAfter;
          if (!isFiniteValue(kineticK) || !(kineticK > 0.0))
          {
            throw std::runtime_error("[FrenkelLadd]: CSVR encountered zero or non-finite COM-relative kinetic energy");
          }

          const double b = ((1.0 - csvrA) * csvrTargetK) / (nuReal * kineticK);
          const double z = csvrRng.Gaussian();
          const double y = sampleChiSquared(csvrRng, nu - 1);
          const double alphaSq = std::max(0.0, csvrA + b * (z * z + y) + 2.0 * z * std::sqrt(csvrA * b));
          const double totalVelScale = momScale * std::sqrt(alphaSq);
          for (std::size_t s = 0; s < n; ++s)
          {
            state.atoms[s].velocity *= totalVelScale;
          }
        }

        const double3 resF(rfxAcc.total(), rfyAcc.total(), rfzAcc.total());
        if (needTypeEnergies)
        {
          for (std::size_t k = 0; k < nTypes; ++k) typeEnergyScratch[k] = typeAccScratch[k].total();
        }
        session.recordStep(step, lam, dEnergy, com, resF,
                           needTypeEnergies ? std::span<const double>(typeEnergyScratch) : std::span<const double>{});
      };

      // Step 0 (lambda = 0)
      session.setActiveStep(0uz);
      evaluator.evaluateInto(state, evalBuf, false, true);
      evalMixProjectAndRecord(0uz, 0.0, false);

      // Steps 1 .. totalSteps
      const FLCell cell = state.cell;
      const double halfDtFs = 0.5 * dtFs;
      const auto loopStart = std::chrono::steady_clock::now();
      for (std::size_t j = 1; j <= totalSteps; ++j)
      {
        session.setActiveStep(j);
        if (useProjectedLangevin)
        {
          struct LangHalf1AndOCtx
          {
            FLAtomRecord* atoms{};
            const double* invMass{};
            const double3* fUsed{};
            const double* noiseScale{};
            const std::uint32_t* atomIds{};
            double halfDtAccel{};
            double halfDtFs{};
            double langC1{};
            std::uint64_t seed{};
            std::uint64_t step{};
          } loCtx{state.atoms.data(),
                  invMassBySlot.data(),
                  fUsed.data(),
                  langNoiseScaleBySlot.data(),
                  atomIdBySlot.data(),
                  halfDtAccel,
                  halfDtFs,
                  langC1,
                  settings.seed,
                  static_cast<std::uint64_t>(j)};

          evaluator.parallelFor(
              n, 256uz,
              [](std::size_t beg, std::size_t end, std::size_t, void* p)
              {
                auto& c = *static_cast<LangHalf1AndOCtx*>(p);
                for (std::size_t s = beg; s < end; ++s)
                {
                  FLAtomRecord& atom = c.atoms[s];
                  const double3 vPlus = atom.velocity + (c.halfDtAccel * c.invMass[s]) * c.fUsed[s];
                  atom.position += c.halfDtFs * vPlus;
                  const double3 xi = philoxBaoabGaussian3(c.seed, c.step, c.atomIds[s]);
                  atom.velocity = c.langC1 * vPlus + c.noiseScale[s] * xi;
                }
              },
              &loCtx);

          ExactAccumulator pxAcc{};
          ExactAccumulator pyAcc{};
          ExactAccumulator pzAcc{};
          double pxBlk = 0.0;
          double pyBlk = 0.0;
          double pzBlk = 0.0;
          const double* __restrict masses = state.massesBySlot.data();
          for (std::size_t s = 0; s < n; ++s)
          {
            const double m = masses[s];
            const double3& vTilde = state.atoms[s].velocity;
            pxBlk += m * vTilde.x;
            pyBlk += m * vTilde.y;
            pzBlk += m * vTilde.z;
            if (((s + 1uz) & 15uz) == 0uz)
            {
              pxAcc.add(pxBlk);
              pyAcc.add(pyBlk);
              pzAcc.add(pzBlk);
              pxBlk = 0.0;
              pyBlk = 0.0;
              pzBlk = 0.0;
            }
          }
          if ((n & 15uz) != 0uz)
          {
            pxAcc.add(pxBlk);
            pyAcc.add(pyBlk);
            pzAcc.add(pzBlk);
          }

          const double3 vComTilde(pxAcc.total() * invTotalMass, pyAcc.total() * invTotalMass,
                                  pzAcc.total() * invTotalMass);
          struct LangHalf2WrapCtx
          {
            FLCell cell{};
            FLAtomRecord* atoms{};
            double* rx{};
            double* ry{};
            double* rz{};
            double3 vComTilde{};
            double halfDtFs{};
          } lwCtx{cell,
                  state.atoms.data(),
                  evaluator.evalRx.data(),
                  evaluator.evalRy.data(),
                  evaluator.evalRz.data(),
                  vComTilde,
                  halfDtFs};

          evaluator.parallelFor(
              n, 256uz,
              [](std::size_t beg, std::size_t end, std::size_t, void* p)
              {
                auto& c = *static_cast<LangHalf2WrapCtx*>(p);
                for (std::size_t s = beg; s < end; ++s)
                {
                  FLAtomRecord& atom = c.atoms[s];
                  atom.velocity -= c.vComTilde;
                  atom.position += c.halfDtFs * atom.velocity;
                  c.cell.wrapPositionAndUpdateImage(atom.position, atom.image);
                  const double3 ru = c.cell.unwrapPosition(atom.position, atom.image);
                  c.rx[s] = ru.x;
                  c.ry[s] = ru.y;
                  c.rz[s] = ru.z;
                }
              },
              &lwCtx);
        }
        else
        {
          struct CsvrDriftWrapCtx
          {
            FLCell cell{};
            FLAtomRecord* atoms{};
            const double* invMass{};
            const double3* fUsed{};
            double* rx{};
            double* ry{};
            double* rz{};
            double halfDtAccel{};
            double dtFs{};
          } cdCtx{cell,
                  state.atoms.data(),
                  invMassBySlot.data(),
                  fUsed.data(),
                  evaluator.evalRx.data(),
                  evaluator.evalRy.data(),
                  evaluator.evalRz.data(),
                  halfDtAccel,
                  dtFs};

          evaluator.parallelFor(
              n, 256uz,
              [](std::size_t beg, std::size_t end, std::size_t, void* p)
              {
                auto& c = *static_cast<CsvrDriftWrapCtx*>(p);
                for (std::size_t s = beg; s < end; ++s)
                {
                  FLAtomRecord& atom = c.atoms[s];
                  atom.velocity += (c.halfDtAccel * c.invMass[s]) * c.fUsed[s];
                  atom.position += c.dtFs * atom.velocity;
                  c.cell.wrapPositionAndUpdateImage(atom.position, atom.image);
                  const double3 ru = c.cell.unwrapPosition(atom.position, atom.image);
                  c.rx[s] = ru.x;
                  c.ry[s] = ru.y;
                  c.rz[s] = ru.z;
                }
              },
              &cdCtx);
        }

        const double lam = lambdaAtStep(j, eq, sw);
        evaluator.evaluatePreUnwrappedInto(cell, evalBuf, false, true);
        evalMixProjectAndRecord(j, lam, true);
      }

      const double loopSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - loopStart).count();
      FLSwitchingRunOutput out = session.finalize();
      out.mdLoopWallSeconds = loopSec;
      return out;
    }
    catch (const std::exception& ex)
    {
      session.writeFailureIfOutputDir(ex.what());
      throw;
    }
  };

  const bool runOnGpu = settings.useGPU || (evaluator.deviceBackend != nullptr);
  FLSwitchingRunOutput output = runOnGpu
                                    ? runFixedCellSwitchingGpuResident(state, evaluator, anchor, settings, outputDir)
                                    : runCpuZeroAllocFast();

  if (outputDir.has_value() && templateDataForOutput != nullptr)
  {
    FLLammpsDataFile snapshot = *templateDataForOutput;
    snapshot.cell = state.cell;
    snapshot.atoms = state.atoms;
    writeLammpsDataFile(*outputDir / "post_switch_thermal.data", snapshot,
                        "RASPA3 Frenkel-Ladd post-switch thermal configuration");
  }

  if (settings.runPostSwitchQuench)
  {
    output.postSwitchQuench =
        minimizeFixedCellStructure(state, evaluator, settings.optimizer, 1.0e-6, 0.0, 0.05, 10000, 100000);
    if (outputDir.has_value() && templateDataForOutput != nullptr)
    {
      FLLammpsDataFile quenched = *templateDataForOutput;
      quenched.cell = state.cell;
      quenched.atoms = state.atoms;
      writeLammpsDataFile(*outputDir / "post_switch_quenched.data", quenched,
                          "RASPA3 Frenkel-Ladd post-switch quenched configuration");
    }
  }
  return output;
}

FLSwitchingRunOutput runFixedCellSwitchingFromStoredReference(const std::filesystem::path& referencePairDir,
                                                              const std::filesystem::path& outputDir,
                                                              std::optional<FLSwitchingSettings> overrideSettings)
{
  std::error_code ec;
  const std::filesystem::path canonRef = std::filesystem::weakly_canonical(referencePairDir, ec);
  const std::filesystem::path canonOut = std::filesystem::weakly_canonical(outputDir, ec);
  if (canonRef == canonOut)
  {
    throw std::invalid_argument("[FrenkelLadd]: outputDir must be distinct from referencePairDir");
  }
  // (refused here, before conditions.json of this run is written: the session refuses the records of an earlier run
  // only afterwards, which left the old records next to the conditions of the new run)
  if (std::filesystem::exists(outputDir / "forward.dat") || std::filesystem::exists(outputDir / "numerical.json"))
  {
    throw std::runtime_error(
        std::format("[FrenkelLadd]: refusing to overwrite existing switching records in '{}'", outputDir.string()));
  }

  const std::filesystem::path dataPath = referencePairDir / "switching_reference.data";
  const std::filesystem::path dumpPath = referencePairDir / "spring_reference.dump";
  const std::filesystem::path stylesPath = referencePairDir / "forcefield.styles.in";
  const std::filesystem::path coeffsPath = referencePairDir / "forcefield.coefficients.in";
  const std::filesystem::path forceKPath = referencePairDir / "force_k.dat";
  const std::filesystem::path volumePath = referencePairDir / "volume.dat";
  const std::filesystem::path conditionsPath = referencePairDir / "conditions.json";

  FLLammpsDataFile data = readLammpsDataFile(dataPath);
  const FLDumpFrame springDump = readLammpsDumpFrame(dumpPath);
  applyDumpCoordinatesAndImages(data, springDump);

  // If msd_reference.dump is present, enforce the anchor identity & < 1e-8 A coordinate contract (Sec. 6.5 & 12.1).
  const std::filesystem::path msdDumpPath = referencePairDir / "msd_reference.dump";
  if (std::filesystem::exists(msdDumpPath))
  {
    const FLDumpFrame msdDump = readLammpsDumpFrame(msdDumpPath);
    if (msdDump.ids != springDump.ids || msdDump.types != springDump.types || msdDump.images != springDump.images)
    {
      throw std::invalid_argument("[FrenkelLadd]: msd_reference.dump and spring_reference.dump ID/type/image mismatch");
    }
    double maxAnchorDiff = 0.0;
    for (std::size_t k = 0; k < msdDump.positions.size(); ++k)
    {
      const double3 d = msdDump.positions[k] - springDump.positions[k];
      maxAnchorDiff = std::max({maxAnchorDiff, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
    }
    if (!(maxAnchorDiff < 1.0e-8))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: MSD/spring anchor difference {:.17g} A exceeds 1e-8 A", maxAnchorDiff));
    }
  }

  const FLForceFieldParameters ffParams = readLammpsForceFieldFiles(stylesPath, coeffsPath);
  const std::vector<EinsteinTypeEntry> types = readForceKFile(forceKPath);
  const double volumeA3 = readVolumeFile(volumePath);

  FLSwitchingSettings settings{};
  std::size_t nrep = 1;
  if (std::filesystem::exists(conditionsPath))
  {
    std::ifstream condStream(conditionsPath);
    const nlohmann::json cond = nlohmann::json::parse(condStream);
    if (cond.contains("model") && cond["model"].is_string())
    {
      settings.model = cond["model"].get<std::string>();
      if (settings.model == kBaselineCsvrModelId) settings.thermostat = FLThermostatKind::GlobalCSVR;
    }
    if (cond.contains("replication") && cond["replication"].contains("nrep"))
    {
      nrep = cond["replication"]["nrep"].get<std::size_t>();
    }
    if (cond.contains("settings"))
    {
      const nlohmann::json& cfg = cond["settings"];
      if (cfg.contains("temperature_K")) settings.temperatureK = cfg["temperature_K"].get<double>();
      if (cfg.contains("external_pressure_atm"))
      {
        settings.externalPressureAtm = cfg["external_pressure_atm"].get<double>();
      }
      if (cfg.contains("dt_fs")) settings.dtFs = cfg["dt_fs"].get<double>();
      if (cfg.contains("seed")) settings.seed = cfg["seed"].get<std::uint64_t>();
      if (cfg.contains("endpoint_eq_ps"))
      {
        settings.endpointEquilibrationSteps =
            static_cast<std::size_t>(std::llround((1000.0 * cfg["endpoint_eq_ps"].get<double>()) / settings.dtFs));
      }
      if (cfg.contains("switch_ps_each"))
      {
        settings.switchStepsEach =
            static_cast<std::size_t>(std::llround((1000.0 * cfg["switch_ps_each"].get<double>()) / settings.dtFs));
      }
    }
  }
  if (overrideSettings.has_value())
  {
    settings = *overrideSettings;
  }

  if (std::abs(data.cell.volume() - volumeA3) > 1.0e-5)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: spring_reference.dump cell volume ({:.17g}) differs from volume.dat ({:.17g})",
                    data.cell.volume(), volumeA3));
  }

  FLForceFieldEvaluator evaluator(data, ffParams, 2.0, settings.numThreads);
  if (settings.useGPU)
  {
    attachCudaForceFieldBackend(evaluator);
  }
  FLState state = FLForceFieldEvaluator::makeInitialState(data, ffParams);
  const FLEinsteinAnchor anchor =
      FLEinsteinAnchor::fromStateAndTypeTable(state, types, nrep, volumeA3, sha256HexFile(dumpPath));

  std::filesystem::create_directories(outputDir);
  {
    nlohmann::json outCond = {
        {"model", settings.model},
        {"settings",
         {{"temperature_K", settings.temperatureK},
          {"external_pressure_atm", settings.externalPressureAtm},
          {"seed", settings.seed},
          {"dt_fs", settings.dtFs},
          {"endpoint_eq_ps", (static_cast<double>(settings.endpointEquilibrationSteps) * settings.dtFs) / 1000.0},
          {"switch_ps_each", (static_cast<double>(settings.switchStepsEach) * settings.dtFs) / 1000.0}}},
        {"replication", {{"nrep", nrep}, {"N", state.atoms.size()}}},
        {"source_hashes",
         {{"switching_reference.data", sha256HexFile(dataPath)},
          {"spring_reference.dump", sha256HexFile(dumpPath)},
          {"forcefield.styles.in", sha256HexFile(stylesPath)},
          {"forcefield.coefficients.in", sha256HexFile(coeffsPath)},
          {"force_k.dat", sha256HexFile(forceKPath)},
          {"volume.dat", sha256HexFile(volumePath)}}}};
    nlohmann::json typesArr = nlohmann::json::array();
    for (const EinsteinTypeEntry& t : types)
    {
      typesArr.push_back({t.typeId, t.count, t.massU});
    }
    if (settings.thermostat == FLThermostatKind::ProjectedLangevin)
    {
      outCond["settings"]["thermostat"] = "projected_langevin_baoab";
      outCond["settings"]["tau_thermostat_fs"] = settings.tauThermostatFs;
    }
    outCond["replication"]["types"] = typesArr;
    std::ofstream condOut(outputDir / "conditions.json");
    condOut << outCond.dump(2) << '\n';
  }

  return runFixedCellSwitching(state, evaluator, anchor, settings, outputDir, &data);
}

namespace
{
struct PureNveSoACtx
{
  FLCell cell{};
  double* posX{};
  double* posY{};
  double* posZ{};
  double* velX{};
  double* velY{};
  double* velZ{};
  int* imgX{};
  int* imgY{};
  int* imgZ{};
  const double* invMass{};
  const double3* forces{};
  double* evalRx{};
  double* evalRy{};
  double* evalRz{};
  double halfDtAccel{};
  double dtFs{};
  bool doubleHalfKick{false};
  bool useAvx2{false};
};

#if RASPA_FL_MD_X86_AVX2
__attribute__((target("avx2,fma"))) void nveStepWrapUnwrapRangeAvx2(PureNveSoACtx& c, std::size_t beg,
                                                                    std::size_t end) noexcept
{
  double* __restrict px = c.posX;
  double* __restrict py = c.posY;
  double* __restrict pz = c.posZ;
  double* __restrict vx = c.velX;
  double* __restrict vy = c.velY;
  double* __restrict vz = c.velZ;
  int* __restrict ix = c.imgX;
  int* __restrict iy = c.imgY;
  int* __restrict iz = c.imgZ;
  const double* __restrict invM = c.invMass;
  const double3* __restrict f = c.forces;
  double* __restrict rx = c.evalRx;
  double* __restrict ry = c.evalRy;
  double* __restrict rz = c.evalRz;

  const __m256d vHalfAccel = _mm256_set1_pd(c.halfDtAccel);
  const __m256d vDt = _mm256_set1_pd(c.dtFs);
  const __m256d vOrigX = _mm256_set1_pd(c.cell.origin.x);
  const __m256d vOrigY = _mm256_set1_pd(c.cell.origin.y);
  const __m256d vOrigZ = _mm256_set1_pd(c.cell.origin.z);
  const __m256d vLx = _mm256_set1_pd(c.cell.lx);
  const __m256d vLy = _mm256_set1_pd(c.cell.ly);
  const __m256d vLz = _mm256_set1_pd(c.cell.lz);
  const __m256d vXy = _mm256_set1_pd(c.cell.xy);
  const __m256d vXz = _mm256_set1_pd(c.cell.xz);
  const __m256d vYz = _mm256_set1_pd(c.cell.yz);
  const __m256d vZero = _mm256_setzero_pd();
  const bool twoKicks = c.doubleHalfKick;

  std::size_t s = beg;
  for (; s + 4uz <= end; s += 4uz)
  {
    const __m256d vScale = _mm256_mul_pd(vHalfAccel, _mm256_loadu_pd(invM + s));
    const __m256d vFx = _mm256_set_pd(f[s + 3].x, f[s + 2].x, f[s + 1].x, f[s + 0].x);
    const __m256d vFy = _mm256_set_pd(f[s + 3].y, f[s + 2].y, f[s + 1].y, f[s + 0].y);
    const __m256d vFz = _mm256_set_pd(f[s + 3].z, f[s + 2].z, f[s + 1].z, f[s + 0].z);

    const __m256d vDvx = _mm256_mul_pd(vScale, vFx);
    const __m256d vDvy = _mm256_mul_pd(vScale, vFy);
    const __m256d vDvz = _mm256_mul_pd(vScale, vFz);

    __m256d vVx = _mm256_add_pd(_mm256_loadu_pd(vx + s), vDvx);
    __m256d vVy = _mm256_add_pd(_mm256_loadu_pd(vy + s), vDvy);
    __m256d vVz = _mm256_add_pd(_mm256_loadu_pd(vz + s), vDvz);
    if (twoKicks)
    {
      vVx = _mm256_add_pd(vVx, vDvx);
      vVy = _mm256_add_pd(vVy, vDvy);
      vVz = _mm256_add_pd(vVz, vDvz);
    }
    _mm256_storeu_pd(vx + s, vVx);
    _mm256_storeu_pd(vy + s, vVy);
    _mm256_storeu_pd(vz + s, vVz);

    __m256d vPx = _mm256_add_pd(_mm256_loadu_pd(px + s), _mm256_mul_pd(vDt, vVx));
    __m256d vPy = _mm256_add_pd(_mm256_loadu_pd(py + s), _mm256_mul_pd(vDt, vVy));
    __m256d vPz = _mm256_add_pd(_mm256_loadu_pd(pz + s), _mm256_mul_pd(vDt, vVz));

    const __m256d vSz = _mm256_div_pd(_mm256_sub_pd(vPz, vOrigZ), vLz);
    const __m256d vSy = _mm256_div_pd(_mm256_sub_pd(_mm256_sub_pd(vPy, vOrigY), _mm256_mul_pd(vSz, vYz)), vLy);
    const __m256d vSx = _mm256_div_pd(
        _mm256_sub_pd(_mm256_sub_pd(_mm256_sub_pd(vPx, vOrigX), _mm256_mul_pd(vSy, vXy)), _mm256_mul_pd(vSz, vXz)),
        vLx);

    const __m256d vFloorX = _mm256_floor_pd(vSx);
    const __m256d vFloorY = _mm256_floor_pd(vSy);
    const __m256d vFloorZ = _mm256_floor_pd(vSz);

    const __m256d vAny = _mm256_or_pd(
        _mm256_or_pd(_mm256_cmp_pd(vFloorX, vZero, _CMP_NEQ_UQ), _mm256_cmp_pd(vFloorY, vZero, _CMP_NEQ_UQ)),
        _mm256_cmp_pd(vFloorZ, vZero, _CMP_NEQ_UQ));
    _mm256_storeu_pd(px + s, vPx);
    _mm256_storeu_pd(py + s, vPy);
    _mm256_storeu_pd(pz + s, vPz);

    if (_mm256_movemask_pd(vAny) != 0) [[unlikely]]
    {
      for (std::size_t k = s; k < s + 4uz; ++k)
      {
        double3 pos(px[k], py[k], pz[k]);
        int3 img(ix[k], iy[k], iz[k]);
        c.cell.wrapPositionAndUpdateImage(pos, img);
        px[k] = pos.x;
        py[k] = pos.y;
        pz[k] = pos.z;
        ix[k] = img.x;
        iy[k] = img.y;
        iz[k] = img.z;
      }
      vPx = _mm256_loadu_pd(px + s);
      vPy = _mm256_loadu_pd(py + s);
      vPz = _mm256_loadu_pd(pz + s);
    }

    const __m256d vIx = _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ix + s)));
    const __m256d vIy = _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i*>(iy + s)));
    const __m256d vIz = _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i*>(iz + s)));

    const __m256d vShX =
        _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vIx, vLx), _mm256_mul_pd(vIy, vXy)), _mm256_mul_pd(vIz, vXz));
    const __m256d vShY = _mm256_add_pd(_mm256_mul_pd(vIy, vLy), _mm256_mul_pd(vIz, vYz));
    const __m256d vShZ = _mm256_mul_pd(vIz, vLz);

    _mm256_storeu_pd(rx + s, _mm256_add_pd(vPx, vShX));
    _mm256_storeu_pd(ry + s, _mm256_add_pd(vPy, vShY));
    _mm256_storeu_pd(rz + s, _mm256_add_pd(vPz, vShZ));
  }

  for (; s < end; ++s)
  {
    const double scale = c.halfDtAccel * invM[s];
    const double dvx = scale * f[s].x;
    const double dvy = scale * f[s].y;
    const double dvz = scale * f[s].z;
    double curVx = vx[s] + dvx;
    double curVy = vy[s] + dvy;
    double curVz = vz[s] + dvz;
    if (twoKicks)
    {
      curVx += dvx;
      curVy += dvy;
      curVz += dvz;
    }
    vx[s] = curVx;
    vy[s] = curVy;
    vz[s] = curVz;

    double3 pos(px[s] + c.dtFs * curVx, py[s] + c.dtFs * curVy, pz[s] + c.dtFs * curVz);
    int3 img(ix[s], iy[s], iz[s]);
    c.cell.wrapPositionAndUpdateImage(pos, img);
    px[s] = pos.x;
    py[s] = pos.y;
    pz[s] = pos.z;
    ix[s] = img.x;
    iy[s] = img.y;
    iz[s] = img.z;

    const double3 ru = c.cell.unwrapPosition(pos, img);
    rx[s] = ru.x;
    ry[s] = ru.y;
    rz[s] = ru.z;
  }
}
#endif

void nveStepWrapUnwrapRangePortable(PureNveSoACtx& c, std::size_t beg, std::size_t end) noexcept
{
  for (std::size_t s = beg; s < end; ++s)
  {
    const double scale = c.halfDtAccel * c.invMass[s];
    const double dvx = scale * c.forces[s].x;
    const double dvy = scale * c.forces[s].y;
    const double dvz = scale * c.forces[s].z;
    double curVx = c.velX[s] + dvx;
    double curVy = c.velY[s] + dvy;
    double curVz = c.velZ[s] + dvz;
    if (c.doubleHalfKick)
    {
      curVx += dvx;
      curVy += dvy;
      curVz += dvz;
    }
    c.velX[s] = curVx;
    c.velY[s] = curVy;
    c.velZ[s] = curVz;

    double3 pos(c.posX[s] + c.dtFs * curVx, c.posY[s] + c.dtFs * curVy, c.posZ[s] + c.dtFs * curVz);
    int3 img(c.imgX[s], c.imgY[s], c.imgZ[s]);
    c.cell.wrapPositionAndUpdateImage(pos, img);
    c.posX[s] = pos.x;
    c.posY[s] = pos.y;
    c.posZ[s] = pos.z;
    c.imgX[s] = img.x;
    c.imgY[s] = img.y;
    c.imgZ[s] = img.z;

    const double3 ru = c.cell.unwrapPosition(pos, img);
    c.evalRx[s] = ru.x;
    c.evalRy[s] = ru.y;
    c.evalRz[s] = ru.z;
  }
}
}  // namespace

FLPureNVEBenchmarkResult runPureNVEFixedCell(FLState& state, FLForceFieldEvaluator& evaluator, std::size_t steps,
                                             double temperatureK, double dtFs, std::uint64_t seed)
{
  if (steps == 0 || !(dtFs > 0.0) || !(temperatureK > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid pure NVE benchmark settings");
  }
  if (state.atoms.size() != evaluator.atomCount)
  {
    throw std::invalid_argument("[FrenkelLadd]: state/evaluator atom count mismatch in runPureNVEFixedCell");
  }
  if (evaluator.deviceBackend != nullptr)
  {
    return runPureNVEFixedCellGpuResident(state, evaluator, steps, temperatureK, dtFs, seed);
  }

  RandomNumber velocityRng(static_cast<std::size_t>(seed));
  initializeGaussianVelocities(state, temperatureK, velocityRng);

  const std::size_t n = state.atoms.size();
  std::vector<double> invMassBySlot(n);
  std::vector<double> posX(n), posY(n), posZ(n);
  std::vector<double> velX(n), velY(n), velZ(n);
  std::vector<int> imgX(n), imgY(n), imgZ(n);
  for (std::size_t s = 0; s < n; ++s)
  {
    invMassBySlot[s] = 1.0 / state.massesBySlot[s];
    const FLAtomRecord& a = state.atoms[s];
    posX[s] = a.position.x;
    posY[s] = a.position.y;
    posZ[s] = a.position.z;
    velX[s] = a.velocity.x;
    velY[s] = a.velocity.y;
    velZ[s] = a.velocity.z;
    imgX[s] = a.image.x;
    imgY[s] = a.image.y;
    imgZ[s] = a.image.z;
  }

  FLEvaluationResult evalBuf{};
  evalBuf.forcesBySlot.resize(n);
  evaluator.evaluateInto(state, evalBuf, false, true);

  FLPureNVEBenchmarkResult res{};
  res.steps = steps;
  res.initialPEKcalMol = evalBuf.energy.pe;
  res.initialKEKcalMol = computeTotalKineticEnergyKcalMol(state);

  const double halfDtAccel = 0.5 * dtFs * Constants::MD::ftm2v;
  const FLCell cell = state.cell;
  PureNveSoACtx nveCtx{cell,
                       posX.data(),
                       posY.data(),
                       posZ.data(),
                       velX.data(),
                       velY.data(),
                       velZ.data(),
                       imgX.data(),
                       imgY.data(),
                       imgZ.data(),
                       invMassBySlot.data(),
                       evalBuf.forcesBySlot.data(),
                       evaluator.evalRx.data(),
                       evaluator.evalRy.data(),
                       evaluator.evalRz.data(),
                       halfDtAccel,
                       dtFs,
                       false,
                       evaluator.hasAvx2Support()};

  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t step = 1; step <= steps; ++step)
  {
    nveCtx.forces = evalBuf.forcesBySlot.data();
    nveCtx.doubleHalfKick = (step > 1uz);
    evaluator.parallelFor(
        n, 256uz,
        [](std::size_t beg, std::size_t end, std::size_t, void* p)
        {
          auto& c = *static_cast<PureNveSoACtx*>(p);
#if RASPA_FL_MD_X86_AVX2
          if (c.useAvx2)
          {
            nveStepWrapUnwrapRangeAvx2(c, beg, end);
            return;
          }
#endif
          nveStepWrapUnwrapRangePortable(c, beg, end);
        },
        &nveCtx);

    // Compute full energy only on the final step (matching LAMMPS EVFLAG=0 on intermediate NVE steps)
    evaluator.evaluatePreUnwrappedInto(cell, evalBuf, false, step == steps);
  }

  // Final second half-kick for step == steps and sync back to state.atoms
  struct FinalKickSyncCtx
  {
    FLAtomRecord* atoms{};
    const double* posX{};
    const double* posY{};
    const double* posZ{};
    const double* velX{};
    const double* velY{};
    const double* velZ{};
    const int* imgX{};
    const int* imgY{};
    const int* imgZ{};
    const double* invMass{};
    const double3* forces{};
    double halfDtAccel{};
  } fkCtx{state.atoms.data(), posX.data(), posY.data(), posZ.data(), velX.data(),          velY.data(),
          velZ.data(),        imgX.data(), imgY.data(), imgZ.data(), invMassBySlot.data(), evalBuf.forcesBySlot.data(),
          halfDtAccel};

  evaluator.parallelFor(
      n, 256uz,
      [](std::size_t beg, std::size_t end, std::size_t, void* p)
      {
        auto& c = *static_cast<FinalKickSyncCtx*>(p);
        for (std::size_t s = beg; s < end; ++s)
        {
          const double scale = c.halfDtAccel * c.invMass[s];
          FLAtomRecord& a = c.atoms[s];
          a.position = double3(c.posX[s], c.posY[s], c.posZ[s]);
          a.image = int3(c.imgX[s], c.imgY[s], c.imgZ[s]);
          a.velocity = double3(c.velX[s] + scale * c.forces[s].x, c.velY[s] + scale * c.forces[s].y,
                               c.velZ[s] + scale * c.forces[s].z);
        }
      },
      &fkCtx);

  res.loopWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.finalPEKcalMol = evalBuf.energy.pe;
  res.finalKEKcalMol = computeTotalKineticEnergyKcalMol(state);
  return res;
}
}  // namespace FrenkelLadd
