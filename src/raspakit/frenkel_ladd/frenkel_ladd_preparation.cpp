module;

module frenkel_ladd_preparation;

import std;

import double3;
import double3x3;
import finite_value;
import frenkel_ladd_analysis;
import frenkel_ladd_cuda;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import int3;
import json;
import randomnumbers;
import skelement;

namespace FrenkelLadd
{
namespace
{
int positiveModulo(int value, int modulus)
{
  const int r = value % modulus;
  return (r < 0) ? (r + modulus) : r;
}

double wrapUnitInterval(double value)
{
  double r = value - std::floor(value);
  if (r >= 1.0) r -= 1.0;
  if (r < 0.0) r += 1.0;
  return r;
}

double maxAtomForceVectorNorm(std::span<const double3> forces)
{
  double m = 0.0;
  for (const double3& f : forces)
  {
    m = std::max(m, f.length());
  }
  return m;
}

double maxAtomForceInfNorm(std::span<const double3> forces)
{
  double m = 0.0;
  for (const double3& f : forces)
  {
    m = std::max({m, std::abs(f.x), std::abs(f.y), std::abs(f.z)});
  }
  return m;
}

double maxAbsStressComponent(const std::array<double, 6>& p)
{
  double m = 0.0;
  for (double val : p)
  {
    m = std::max(m, std::abs(val));
  }
  return m;
}

// Fixed-cell Polak-Ribiere+ conjugate gradient with backtracking / secant-style step cap `dmaxA` and `norm max`.
FLMinimizationSummary minimizeFixedCellCG(FLState& state, FLForceFieldEvaluator& evaluator, double ftolInfKcalMolA,
                                          double dmaxA, std::size_t maxIterations, std::size_t maxEvaluations)
{
  FLEvaluationResult eval{};
  evaluator.evaluateInto(state, eval, true);
  FLMinimizationSummary summary{};
  summary.optimizer = "cg";
  summary.evaluations = 1;
  summary.initialPEKcalMol = eval.energy.pe;
  summary.finalPEKcalMol = eval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceVectorNorm(eval.forcesBySlot);
  summary.maxAbsPressureAtm = maxAbsStressComponent(eval.pressureAtm);

  if (maxAtomForceInfNorm(eval.forcesBySlot) <= ftolInfKcalMolA)
  {
    summary.converged = true;
    return summary;
  }

  const std::size_t n = state.atoms.size();
  std::vector<double3> prevForce = eval.forcesBySlot;
  std::vector<double3> direction = eval.forcesBySlot;
  double prevF2 = 0.0;
  for (const double3& f : prevForce) prevF2 += f.length_squared();

  double trialAlpha = 1.0e-3;
  std::vector<double3> savedPos(n);
  std::vector<int3> savedImg(n);
  FLEvaluationResult candEval{};

  for (std::size_t iter = 1; iter <= maxIterations && summary.evaluations < maxEvaluations; ++iter)
  {
    summary.iterations = iter;
    double dirForceDot = 0.0;
    double maxDirComp = 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      dirForceDot += double3::dot(direction[s], eval.forcesBySlot[s]);
      maxDirComp = std::max({maxDirComp, std::abs(direction[s].x), std::abs(direction[s].y), std::abs(direction[s].z)});
    }
    if (!(dirForceDot > 0.0) || !(maxDirComp > 0.0))
    {
      direction = eval.forcesBySlot;
      dirForceDot = 0.0;
      maxDirComp = 0.0;
      for (std::size_t s = 0; s < n; ++s)
      {
        dirForceDot += double3::dot(direction[s], eval.forcesBySlot[s]);
        maxDirComp =
            std::max({maxDirComp, std::abs(direction[s].x), std::abs(direction[s].y), std::abs(direction[s].z)});
      }
    }
    if (!(maxDirComp > 0.0)) break;

    for (std::size_t s = 0; s < n; ++s)
    {
      savedPos[s] = state.atoms[s].position;
      savedImg[s] = state.atoms[s].image;
    }
    const double baseE = eval.energy.pe;
    const double maxAlphaAllowed = dmaxA / maxDirComp;
    double alpha = std::min(trialAlpha, maxAlphaAllowed);

    bool accepted = false;
    for (std::size_t ls = 0; ls < 16 && summary.evaluations < maxEvaluations; ++ls)
    {
      for (std::size_t s = 0; s < n; ++s)
      {
        state.atoms[s].position = savedPos[s] + alpha * direction[s];
        state.atoms[s].image = savedImg[s];
      }
      state.wrapAllPositions();
      evaluator.evaluateInto(state, candEval, false);
      ++summary.evaluations;
      if (candEval.energy.pe <= baseE - 1.0e-4 * alpha * dirForceDot || (candEval.energy.pe < baseE && ls >= 4))
      {
        accepted = true;
        break;
      }
      alpha *= 0.4;
    }

    if (!accepted)
    {
      for (std::size_t s = 0; s < n; ++s)
      {
        state.atoms[s].position = savedPos[s];
        state.atoms[s].image = savedImg[s];
      }
      // Reset to steepest descent if conjugate direction stalled; stop if already steepest descent.
      bool wasSteepest = true;
      for (std::size_t s = 0; s < n; ++s)
      {
        if ((direction[s] - eval.forcesBySlot[s]).length_squared() > 1.0e-24)
        {
          wasSteepest = false;
          break;
        }
      }
      if (wasSteepest) break;
      direction = eval.forcesBySlot;
      trialAlpha = 1.0e-4;
      continue;
    }

    trialAlpha = std::min(alpha * 1.5, maxAlphaAllowed);
    std::swap(eval, candEval);
    summary.finalPEKcalMol = eval.energy.pe;
    summary.maxAtomForceNormKcalMolA = maxAtomForceVectorNorm(eval.forcesBySlot);

    if (maxAtomForceInfNorm(eval.forcesBySlot) <= ftolInfKcalMolA)
    {
      summary.converged = true;
      break;
    }

    double f2 = 0.0;
    double prNum = 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      f2 += eval.forcesBySlot[s].length_squared();
      prNum += double3::dot(eval.forcesBySlot[s], eval.forcesBySlot[s] - prevForce[s]);
    }
    const double beta = (prevF2 > 0.0 && (iter % 20) != 0) ? std::max(0.0, prNum / prevF2) : 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      direction[s] = eval.forcesBySlot[s] + beta * direction[s];
    }
    prevForce = eval.forcesBySlot;
    prevF2 = f2;
  }
  evaluator.evaluateInto(state, eval, true);
  summary.finalPEKcalMol = eval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceVectorNorm(eval.forcesBySlot);
  summary.maxAbsPressureAtm = maxAbsStressComponent(eval.pressureAtm);
  return summary;
}

// Joint triclinic cell + fractional-remapped atomic Polak-Ribiere+ CG (`fix box/relax tri 0.0 vmax`).
FLMinimizationSummary minimizeTriclinicBoxRelaxCG(FLState& state, FLForceFieldEvaluator& evaluator,
                                                  double targetPressureAtm, double ftolInfKcalMolA, double dmaxA,
                                                  double vmaxFrac, std::size_t maxIterations,
                                                  std::size_t maxEvaluations)
{
  FLEvaluationResult eval{};
  evaluator.evaluateInto(state, eval, true);
  FLMinimizationSummary summary{};
  summary.optimizer = "triclinic_box_relax_cg";
  summary.evaluations = 1;
  summary.initialPEKcalMol = eval.energy.pe;
  summary.finalPEKcalMol = eval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForceVectorNorm(eval.forcesBySlot);
  summary.maxAbsPressureAtm = maxAbsStressComponent(eval.pressureAtm);

  const std::size_t n = state.atoms.size();
  const double pTargetKcalA3 = targetPressureAtm / Constants::MD::nktv2p;

  // Generalized cell force on lower-triangular strain rates eps = {exx, eyy, ezz, eyx, ezx, ezy} [kcal/mol]:
  // -d(U + P_ext V)/d(eps) = W - P_ext V I, scaled by 1 / (3 * N) to have comparable scale to atomic displacements.
  auto computeCellStrainForce = [&](const FLEvaluationResult& ev, const FLCell& cell) -> std::array<double, 6>
  {
    const double pv = pTargetKcalA3 * cell.volume();
    return {ev.virialKcalMol.m11 - pv,
            ev.virialKcalMol.m22 - pv,
            ev.virialKcalMol.m33 - pv,
            0.5 * (ev.virialKcalMol.m12 + ev.virialKcalMol.m21),
            0.5 * (ev.virialKcalMol.m13 + ev.virialKcalMol.m31),
            0.5 * (ev.virialKcalMol.m23 + ev.virialKcalMol.m32)};
  };

  const double cellPrecond = 1.0 / (200.0 * static_cast<double>(n));
  std::vector<double3> prevAtomF = eval.forcesBySlot;
  std::array<double, 6> prevCellF = computeCellStrainForce(eval, state.cell);
  std::vector<double3> dirAtom = prevAtomF;
  std::array<double, 6> dirCell{};
  for (std::size_t k = 0; k < 6; ++k) dirCell[k] = cellPrecond * prevCellF[k];

  double prevNorm2 = 0.0;
  for (const double3& f : prevAtomF) prevNorm2 += f.length_squared();
  for (double cf : prevCellF) prevNorm2 += cellPrecond * cf * cf;

  double trialAlpha = 1.0e-2;
  std::vector<double3> savedFracUnwrapped(n);
  std::vector<int3> savedImages(n);
  FLEvaluationResult candEval{};

  for (std::size_t iter = 1; iter <= maxIterations && summary.evaluations < maxEvaluations; ++iter)
  {
    summary.iterations = iter;
    const std::array<double, 6> cellF = computeCellStrainForce(eval, state.cell);
    const double cellForceEquivalent = maxAbsStressComponent(eval.pressureAtm) * state.cell.volume() /
                                       (Constants::MD::nktv2p * static_cast<double>(n));
    if (maxAtomForceInfNorm(eval.forcesBySlot) <= ftolInfKcalMolA && cellForceEquivalent <= 1.0e-5 &&
        maxAbsStressComponent(eval.pressureAtm) < 0.5)
    {
      summary.converged = true;
      break;
    }

    double slope = 0.0;
    double maxAtomStep = 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      slope += double3::dot(dirAtom[s], eval.forcesBySlot[s]);
      maxAtomStep = std::max({maxAtomStep, std::abs(dirAtom[s].x), std::abs(dirAtom[s].y), std::abs(dirAtom[s].z)});
    }
    for (std::size_t k = 0; k < 6; ++k)
    {
      slope += dirCell[k] * cellF[k];
    }
    double maxStrainComp = 0.0;
    for (double dc : dirCell) maxStrainComp = std::max(maxStrainComp, std::abs(dc));

    if (!(slope > 0.0))
    {
      dirAtom = eval.forcesBySlot;
      for (std::size_t k = 0; k < 6; ++k) dirCell[k] = cellPrecond * cellF[k];
      slope = 0.0;
      maxAtomStep = 0.0;
      maxStrainComp = 0.0;
      for (std::size_t s = 0; s < n; ++s)
      {
        slope += double3::dot(dirAtom[s], eval.forcesBySlot[s]);
        maxAtomStep = std::max({maxAtomStep, std::abs(dirAtom[s].x), std::abs(dirAtom[s].y), std::abs(dirAtom[s].z)});
      }
      for (std::size_t k = 0; k < 6; ++k)
      {
        slope += dirCell[k] * cellF[k];
        maxStrainComp = std::max(maxStrainComp, std::abs(dirCell[k]));
      }
    }
    if (!(slope > 0.0)) break;

    const FLCell savedCell = state.cell;
    for (std::size_t s = 0; s < n; ++s)
    {
      savedFracUnwrapped[s] = savedCell.toFractional(state.unwrappedPositionBySlot(s));
      savedImages[s] = state.atoms[s].image;
    }
    const double baseEnthalpy = eval.energy.pe + pTargetKcalA3 * savedCell.volume();

    double maxAlpha = 1.0e6;
    if (maxAtomStep > 0.0) maxAlpha = std::min(maxAlpha, dmaxA / maxAtomStep);
    if (maxStrainComp > 0.0) maxAlpha = std::min(maxAlpha, (vmaxFrac / 3.0) / maxStrainComp);
    double alpha = std::min(trialAlpha, maxAlpha);

    bool accepted = false;
    for (std::size_t ls = 0; ls < 16 && summary.evaluations < maxEvaluations; ++ls)
    {
      const double exx = alpha * dirCell[0];
      const double eyy = alpha * dirCell[1];
      const double ezz = alpha * dirCell[2];
      const double eyx = alpha * dirCell[3];
      const double ezx = alpha * dirCell[4];
      const double ezy = alpha * dirCell[5];

      const double newLx = savedCell.lx * (1.0 + exx);
      const double newLy = savedCell.ly * (1.0 + eyy);
      const double newLz = savedCell.lz * (1.0 + ezz);
      const double newXy = savedCell.xy * (1.0 + exx) + savedCell.ly * eyx;
      const double newXz = savedCell.xz * (1.0 + exx) + savedCell.yz * eyx + savedCell.lz * ezx;
      const double newYz = savedCell.yz * (1.0 + eyy) + savedCell.lz * ezy;

      if (newLx > 1.0 && newLy > 1.0 && newLz > 1.0)
      {
        state.cell = FLCell(savedCell.origin, newLx, newLy, newLz, newXy, newXz, newYz);
        for (std::size_t s = 0; s < n; ++s)
        {
          const double3 remappedUnwrapped = state.cell.toCartesian(savedFracUnwrapped[s]) + alpha * dirAtom[s];
          state.atoms[s].image = int3(0, 0, 0);
          state.atoms[s].position = remappedUnwrapped;
          state.cell.wrapPositionAndUpdateImage(state.atoms[s].position, state.atoms[s].image);
        }
        evaluator.evaluateInto(state, candEval, true);
        ++summary.evaluations;
        const double candEnthalpy = candEval.energy.pe + pTargetKcalA3 * state.cell.volume();
        if (candEnthalpy <= baseEnthalpy - 1.0e-5 * alpha * slope || (candEnthalpy < baseEnthalpy && ls >= 4))
        {
          accepted = true;
          break;
        }
      }
      alpha *= 0.4;
    }

    if (!accepted)
    {
      state.cell = savedCell;
      for (std::size_t s = 0; s < n; ++s)
      {
        state.atoms[s].image = int3(0, 0, 0);
        state.atoms[s].position = savedCell.toCartesian(savedFracUnwrapped[s]);
        state.cell.wrapPositionAndUpdateImage(state.atoms[s].position, state.atoms[s].image);
      }
      evaluator.invalidateNeighborList();
      break;
    }

    trialAlpha = std::min(alpha * 1.4, maxAlpha);
    std::swap(eval, candEval);
    summary.finalPEKcalMol = eval.energy.pe;
    summary.maxAtomForceNormKcalMolA = maxAtomForceVectorNorm(eval.forcesBySlot);
    summary.maxAbsPressureAtm = maxAbsStressComponent(eval.pressureAtm);

    const std::array<double, 6> nextCellF = computeCellStrainForce(eval, state.cell);
    double norm2 = 0.0;
    double prNum = 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      norm2 += eval.forcesBySlot[s].length_squared();
      prNum += double3::dot(eval.forcesBySlot[s], eval.forcesBySlot[s] - prevAtomF[s]);
    }
    for (std::size_t k = 0; k < 6; ++k)
    {
      norm2 += cellPrecond * nextCellF[k] * nextCellF[k];
      prNum += cellPrecond * nextCellF[k] * (nextCellF[k] - prevCellF[k]);
    }
    const double beta = (prevNorm2 > 0.0 && (iter % 20) != 0) ? std::max(0.0, prNum / prevNorm2) : 0.0;
    for (std::size_t s = 0; s < n; ++s)
    {
      dirAtom[s] = eval.forcesBySlot[s] + beta * dirAtom[s];
    }
    for (std::size_t k = 0; k < 6; ++k)
    {
      dirCell[k] = cellPrecond * nextCellF[k] + beta * dirCell[k];
    }
    prevAtomF = eval.forcesBySlot;
    prevCellF = nextCellF;
    prevNorm2 = norm2;
  }
  return summary;
}

void writeThermoSampleDat(const std::filesystem::path& path, const FLEvaluationResult& eval, double volumeA3)
{
  std::ofstream out(path);
  if (!out)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot write '{}'", path.string()));
  }
  std::print(out, "{:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g}\n", eval.energy.pe, volumeA3,
             eval.pressureAtm[0], eval.pressureAtm[1], eval.pressureAtm[2], eval.pressureAtm[3], eval.pressureAtm[4],
             eval.pressureAtm[5], eval.energy.etail);
}
}  // namespace

nlohmann::json FLReplicationPlan::toJson() const
{
  return {{"integer_factors", {this->factors.x, this->factors.y, this->factors.z}},
          {"nrep", this->nrep},
          {"source_atom_count", this->sourceAtomCount},
          {"expected_atom_count", this->expectedAtomCount},
          {"cell_matrix_A",
           {{this->supercell.lx, 0.0, 0.0},
            {this->supercell.xy, this->supercell.ly, 0.0},
            {this->supercell.xz, this->supercell.yz, this->supercell.lz}}},
          {"volume_A3", this->volumeA3},
          {"vector_lengths_A", {this->vectorLengthsA.x, this->vectorLengthsA.y, this->vectorLengthsA.z}},
          {"perpendicular_heights_A",
           {this->perpendicularHeightsA.x, this->perpendicularHeightsA.y, this->perpendicularHeightsA.z}},
          {"minimum_height_A", this->minimumHeightA},
          {"aspect", this->aspectRatio}};
}

FLReplicationPlan makeExplicitSupercellPlan(const FLCell& cell, std::size_t sourceAtomCount, const int3& factors)
{
  if (sourceAtomCount == 0 || factors.x < 1 || factors.y < 1 || factors.z < 1)
  {
    throw std::invalid_argument("[FrenkelLadd]: explicit supercell replication factors must be >= 1");
  }
  const std::size_t nrep =
      static_cast<std::size_t>(factors.x) * static_cast<std::size_t>(factors.y) * static_cast<std::size_t>(factors.z);
  const FLCell sup(cell.origin, static_cast<double>(factors.x) * cell.lx, static_cast<double>(factors.y) * cell.ly,
                   static_cast<double>(factors.z) * cell.lz, static_cast<double>(factors.y) * cell.xy,
                   static_cast<double>(factors.z) * cell.xz, static_cast<double>(factors.z) * cell.yz);
  FLReplicationPlan plan{};
  plan.factors = factors;
  plan.nrep = nrep;
  plan.sourceAtomCount = sourceAtomCount;
  plan.expectedAtomCount = nrep * sourceAtomCount;
  plan.supercell = sup;
  plan.volumeA3 = sup.volume();
  plan.vectorLengthsA = sup.vectorLengths();
  plan.perpendicularHeightsA = sup.perpendicularHeights();
  plan.minimumHeightA = sup.minimumPerpendicularHeight();
  plan.aspectRatio = sup.aspectRatio();
  return plan;
}

FLReplicationPlan chooseSupercellReplicas(const FLCell& cell, std::size_t sourceAtomCount, std::size_t minimumAtoms,
                                          double minimumHeightA, double maxAspectRatio, int maxFactor)
{
  if (sourceAtomCount == 0 || !(minimumHeightA > 0.0) || !(maxAspectRatio >= 1.0) || maxFactor < 1)
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid supercell selection constraints");
  }

  struct CandidateKey
  {
    std::size_t nrep{};
    double aspect{};
    int factorSum{};
    int nx{};
    int ny{};
    int nz{};
    auto operator<=>(const CandidateKey&) const = default;
  };

  std::optional<std::pair<CandidateKey, FLReplicationPlan>> best{};
  for (int nx = 1; nx <= maxFactor; ++nx)
  {
    for (int ny = 1; ny <= maxFactor; ++ny)
    {
      for (int nz = 1; nz <= maxFactor; ++nz)
      {
        const std::size_t nrep =
            static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
        if (nrep * sourceAtomCount < minimumAtoms) continue;

        const FLCell sup(cell.origin, static_cast<double>(nx) * cell.lx, static_cast<double>(ny) * cell.ly,
                         static_cast<double>(nz) * cell.lz, static_cast<double>(ny) * cell.xy,
                         static_cast<double>(nz) * cell.xz, static_cast<double>(nz) * cell.yz);
        const double minH = sup.minimumPerpendicularHeight();
        const double aspect = sup.aspectRatio();
        if (minH >= minimumHeightA && aspect <= maxAspectRatio)
        {
          const CandidateKey key{nrep, aspect, nx + ny + nz, nx, ny, nz};
          if (!best.has_value() || key < best->first)
          {
            FLReplicationPlan plan{};
            plan.factors = int3(nx, ny, nz);
            plan.nrep = nrep;
            plan.sourceAtomCount = sourceAtomCount;
            plan.expectedAtomCount = nrep * sourceAtomCount;
            plan.supercell = sup;
            plan.volumeA3 = sup.volume();
            plan.vectorLengthsA = sup.vectorLengths();
            plan.perpendicularHeightsA = sup.perpendicularHeights();
            plan.minimumHeightA = minH;
            plan.aspectRatio = aspect;
            best = std::make_pair(key, plan);
          }
        }
      }
    }
  }

  if (!best.has_value())
  {
    throw std::runtime_error(
        std::format("[FrenkelLadd]: no valid supercell replication found in range 1..{} each (minAtoms={}, "
                    "minHeightA={:.4g}, maxAspect={:.4g})",
                    maxFactor, minimumAtoms, minimumHeightA, maxAspectRatio));
  }
  return best->second;
}

nlohmann::json FLReplicationEquivalence::toJson() const
{
  nlohmann::json typesArr = nlohmann::json::array();
  for (const EinsteinTypeEntry& t : this->typeCountsAndMasses)
  {
    typesArr.push_back({t.typeId, t.count, t.massU});
  }
  return {{"dE", this->dEnergyKJMolAtom},
          {"dF", this->maxForceDiffKcalMolA},
          {"dV", this->volumeDiffPerReplicaA3},
          {"nrep", this->plan.nrep},
          {"N", this->replicatedData.atoms.size()},
          {"types", typesArr},
          {"passed_equivalence", this->passedEquivalence}};
}

FLReplicationEquivalence replicatePeriodicGraphExplicit(const FLLammpsDataFile& sourceData,
                                                        const FLForceFieldParameters& ffParams, const int3& factors,
                                                        const std::optional<std::filesystem::path>& outputDir,
                                                        std::size_t numThreads, bool useGPU)
{
  if (factors.x < 1 || factors.y < 1 || factors.z < 1)
  {
    throw std::invalid_argument("[FrenkelLadd]: replication factors must be positive integers");
  }
  const int nx = factors.x;
  const int ny = factors.y;
  const int nz = factors.z;
  const std::size_t nrep = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
  const std::size_t n0 = sourceData.atoms.size();

  // Sort copy of source atoms by 1-based ID (`1..N0`) to match explicit_periodic_replicate.py tile ID numbering.
  std::vector<FLAtomRecord> baseAtoms = sourceData.atoms;
  std::ranges::sort(baseAtoms, [](const FLAtomRecord& a, const FLAtomRecord& b) { return a.id < b.id; });
  for (std::size_t idx = 0; idx < n0; ++idx)
  {
    if (baseAtoms[idx].id != idx + 1)
    {
      throw std::invalid_argument("[FrenkelLadd]: source atom IDs must be complete 1..N0 for replication");
    }
  }

  // Fractional coordinates s_i = ((x_i - origin) * H^-1) mod 1 (Sec. 4.3).
  std::vector<double3> sf(n0);
  std::size_t maxMol = 0;
  for (std::size_t idx = 0; idx < n0; ++idx)
  {
    const double3 rawS = sourceData.cell.toFractional(baseAtoms[idx].position);
    sf[idx] = double3(wrapUnitInterval(rawS.x), wrapUnitInterval(rawS.y), wrapUnitInterval(rawS.z));
    maxMol = std::max(maxMol, baseAtoms[idx].molecule);
  }

  // 27-image minimum-distance bond offsets (must be < 3.0 A, Sec. 4.3).
  std::vector<std::map<std::size_t, int3>> adjacency(n0);
  nlohmann::json bondRecords = nlohmann::json::array();
  for (const FLBondedRecord& bond : sourceData.bonds)
  {
    const std::size_t i = bond.atomIds[0] - 1;
    const std::size_t j = bond.atomIds[1] - 1;
    const double3 delta = sf[j] - sf[i];
    const int baseX = -static_cast<int>(std::llround(delta.x));
    const int baseY = -static_cast<int>(std::llround(delta.y));
    const int baseZ = -static_cast<int>(std::llround(delta.z));

    double bestDistSq = std::numeric_limits<double>::max();
    int3 bestShift{};
    for (int ex = -1; ex <= 1; ++ex)
    {
      for (int ey = -1; ey <= 1; ++ey)
      {
        for (int ez = -1; ez <= 1; ++ez)
        {
          const int3 cand(baseX + ex, baseY + ey, baseZ + ez);
          const double3 vec = sourceData.cell.rowMultiply(
              delta + double3(static_cast<double>(cand.x), static_cast<double>(cand.y), static_cast<double>(cand.z)));
          const double dSq = vec.length_squared();
          if (dSq < bestDistSq)
          {
            bestDistSq = dSq;
            bestShift = cand;
          }
        }
      }
    }
    const double distA = std::sqrt(bestDistSq);
    if (!(distA < 3.0))
    {
      throw std::invalid_argument(std::format(
          "[FrenkelLadd]: bond ({}, {}) length {:.6g} A >= 3.0 A during periodic replication", i + 1, j + 1, distA));
    }
    const auto it = adjacency[i].find(j);
    if (it != adjacency[i].end() && it->second != bestShift)
    {
      throw std::invalid_argument("[FrenkelLadd]: conflicting duplicate bond shift in source topology");
    }
    adjacency[i][j] = bestShift;
    adjacency[j][i] = -bestShift;
    bondRecords.push_back({{"id", bond.id},
                           {"i", i + 1},
                           {"j", j + 1},
                           {"offset_j_from_i", {bestShift.x, bestShift.y, bestShift.z}},
                           {"distance_A", distA}});
  }

  auto computeHyperedgeOffsets = [&](const std::vector<std::size_t>& atomIds,
                                     std::string_view label) -> std::vector<int3>
  {
    std::map<std::size_t, int3> offset;
    std::vector<std::size_t> pending;
    const std::size_t root = atomIds[0] - 1;
    offset[root] = int3(0, 0, 0);
    pending.push_back(root);
    while (!pending.empty())
    {
      const std::size_t u = pending.back();
      pending.pop_back();
      for (std::size_t idVal : atomIds)
      {
        const std::size_t v = idVal - 1;
        const auto adjIt = adjacency[u].find(v);
        if (adjIt == adjacency[u].end()) continue;
        const int3 nextOff = offset[u] + adjIt->second;
        const auto seenIt = offset.find(v);
        if (seenIt != offset.end())
        {
          if (seenIt->second != nextOff)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: inconsistent winding within local {} term", label));
          }
        }
        else
        {
          offset[v] = nextOff;
          pending.push_back(v);
        }
      }
    }
    std::set<std::size_t> uniqueNodes(atomIds.begin(), atomIds.end());
    if (offset.size() != uniqueNodes.size())
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: disconnected {} hyperedge", label));
    }
    std::vector<int3> out;
    out.reserve(atomIds.size());
    for (std::size_t idVal : atomIds) out.push_back(offset[idVal - 1]);
    return out;
  };

  struct TermTemplate
  {
    std::size_t coeffType{};
    std::vector<std::size_t> atomIds{};
    std::vector<int3> offsets{};
  };

  auto buildTemplates = [&](const std::vector<FLBondedRecord>& records,
                            std::string_view label) -> std::vector<TermTemplate>
  {
    std::vector<TermTemplate> tpls;
    tpls.reserve(records.size());
    for (const FLBondedRecord& rec : records)
    {
      tpls.push_back(TermTemplate{rec.type, rec.atomIds, computeHyperedgeOffsets(rec.atomIds, label)});
    }
    return tpls;
  };

  const std::vector<TermTemplate> bondTpls = buildTemplates(sourceData.bonds, "bond");
  const std::vector<TermTemplate> angleTpls = buildTemplates(sourceData.angles, "angle");
  const std::vector<TermTemplate> dihedralTpls = buildTemplates(sourceData.dihedrals, "dihedral");
  const std::vector<TermTemplate> improperTpls = buildTemplates(sourceData.impropers, "improper");

  FLLammpsDataFile rep{};
  rep.headerComment = "Explicit periodic graph replication; original force-field term identities preserved";
  rep.atomTypes = sourceData.atomTypes;
  rep.bondTypes = sourceData.bondTypes;
  rep.angleTypes = sourceData.angleTypes;
  rep.dihedralTypes = sourceData.dihedralTypes;
  rep.improperTypes = sourceData.improperTypes;
  rep.masses = sourceData.masses;
  rep.typeLabels = sourceData.typeLabels;
  rep.cell = FLCell(sourceData.cell.origin, static_cast<double>(nx) * sourceData.cell.lx,
                    static_cast<double>(ny) * sourceData.cell.ly, static_cast<double>(nz) * sourceData.cell.lz,
                    static_cast<double>(ny) * sourceData.cell.xy, static_cast<double>(nz) * sourceData.cell.xz,
                    static_cast<double>(nz) * sourceData.cell.yz);

  auto tileFlatIndex = [&](int tx, int ty, int tz) -> std::size_t
  {
    return (static_cast<std::size_t>(tx) * static_cast<std::size_t>(ny) + static_cast<std::size_t>(ty)) *
               static_cast<std::size_t>(nz) +
           static_cast<std::size_t>(tz);
  };

  rep.atoms.reserve(n0 * nrep);
  for (int tx = 0; tx < nx; ++tx)
  {
    for (int ty = 0; ty < ny; ++ty)
    {
      for (int tz = 0; tz < nz; ++tz)
      {
        const std::size_t tileIdx = tileFlatIndex(tx, ty, tz);
        const double3 tileOffset(static_cast<double>(tx), static_cast<double>(ty), static_cast<double>(tz));
        for (std::size_t i = 0; i < n0; ++i)
        {
          FLAtomRecord atom{};
          atom.id = tileIdx * n0 + baseAtoms[i].id;
          atom.molecule = (baseAtoms[i].molecule > 0) ? (baseAtoms[i].molecule + tileIdx * maxMol) : 0;
          atom.type = baseAtoms[i].type;
          atom.charge = baseAtoms[i].charge;
          atom.position = sourceData.cell.toCartesian(sf[i] + tileOffset);
          atom.image = int3(0, 0, 0);
          rep.atoms.push_back(atom);
        }
      }
    }
  }

  auto replicateSection = [&](const std::vector<TermTemplate>& tpls, std::vector<FLBondedRecord>& dst)
  {
    dst.reserve(tpls.size() * nrep);
    std::size_t termId = 0;
    for (int tx = 0; tx < nx; ++tx)
    {
      for (int ty = 0; ty < ny; ++ty)
      {
        for (int tz = 0; tz < nz; ++tz)
        {
          for (const TermTemplate& tpl : tpls)
          {
            ++termId;
            FLBondedRecord rec{};
            rec.id = termId;
            rec.type = tpl.coeffType;
            rec.atomIds.reserve(tpl.atomIds.size());
            for (std::size_t k = 0; k < tpl.atomIds.size(); ++k)
            {
              const int targetX = positiveModulo(tx + tpl.offsets[k].x, nx);
              const int targetY = positiveModulo(ty + tpl.offsets[k].y, ny);
              const int targetZ = positiveModulo(tz + tpl.offsets[k].z, nz);
              const std::size_t targetTile = tileFlatIndex(targetX, targetY, targetZ);
              rec.atomIds.push_back(targetTile * n0 + tpl.atomIds[k]);
            }
            dst.push_back(std::move(rec));
          }
        }
      }
    }
  };

  replicateSection(bondTpls, rep.bonds);
  replicateSection(angleTpls, rep.angles);
  replicateSection(dihedralTpls, rep.dihedrals);
  replicateSection(improperTpls, rep.impropers);

  // Verify single-point equivalence (Sec. 4.3): energy, every force component, and volume.
  FLLammpsDataFile wrappedSource = sourceData;
  wrappedSource.atoms = baseAtoms;
  for (std::size_t i = 0; i < n0; ++i)
  {
    wrappedSource.atoms[i].position = sourceData.cell.toCartesian(sf[i]);
    wrappedSource.atoms[i].image = int3(0, 0, 0);
  }
  FLForceFieldEvaluator evalBase(wrappedSource, ffParams, 0.0, numThreads);
  if (useGPU && !ffParams.tailCorrection)
  {
    attachCudaForceFieldBackend(evalBase);
  }
  const FLState stateBase = FLForceFieldEvaluator::makeInitialState(wrappedSource, ffParams);
  const FLEvaluationResult resBase = evalBase.evaluate(stateBase);

  FLForceFieldEvaluator evalRep(rep, ffParams, 2.0, numThreads);
  if (useGPU && !ffParams.tailCorrection)
  {
    attachCudaForceFieldBackend(evalRep);
  }
  const FLState stateRep = FLForceFieldEvaluator::makeInitialState(rep, ffParams);
  const FLEvaluationResult resRep = evalRep.evaluate(stateRep);

  const double dEnergyKJMolAtom =
      (Constants::SI::kcalToKJ * std::abs((resRep.energy.pe / static_cast<double>(nrep)) - resBase.energy.pe)) /
      static_cast<double>(n0);

  double maxForceDiff = 0.0;
  for (std::size_t tile = 0; tile < nrep; ++tile)
  {
    for (std::size_t i = 0; i < n0; ++i)
    {
      const double3 diff = resRep.forcesBySlot[tile * n0 + i] - resBase.forcesBySlot[i];
      maxForceDiff = std::max({maxForceDiff, std::abs(diff.x), std::abs(diff.y), std::abs(diff.z)});
    }
  }
  const double dVol = std::abs((rep.cell.volume() / static_cast<double>(nrep)) - sourceData.cell.volume());

  FLReplicationEquivalence out{};
  out.plan.factors = factors;
  out.plan.nrep = nrep;
  out.plan.sourceAtomCount = n0;
  out.plan.expectedAtomCount = n0 * nrep;
  out.plan.supercell = rep.cell;
  out.plan.volumeA3 = rep.cell.volume();
  out.plan.vectorLengthsA = rep.cell.vectorLengths();
  out.plan.perpendicularHeightsA = rep.cell.perpendicularHeights();
  out.plan.minimumHeightA = rep.cell.minimumPerpendicularHeight();
  out.plan.aspectRatio = rep.cell.aspectRatio();
  out.dEnergyKJMolAtom = dEnergyKJMolAtom;
  out.maxForceDiffKcalMolA = maxForceDiff;
  out.volumeDiffPerReplicaA3 = dVol;
  out.passedEquivalence = (dEnergyKJMolAtom <= 1.0e-6 && maxForceDiff <= 1.0e-8 && dVol < 1.0e-6);

  std::map<std::size_t, std::size_t> sourceCounts;
  for (const FLAtomRecord& atom : baseAtoms) sourceCounts[atom.type] += 1;
  for (const auto& [typeId, massVal] : stateBase.massesBySlot.empty() ? sourceData.masses : ffParams.masses)
  {
    out.typeCountsAndMasses.push_back(EinsteinTypeEntry{typeId, sourceCounts[typeId] * nrep, massVal, 0.0, 0.0});
  }
  if (out.typeCountsAndMasses.empty())
  {
    for (const auto& [typeId, massVal] : sourceData.masses)
    {
      out.typeCountsAndMasses.push_back(EinsteinTypeEntry{typeId, sourceCounts[typeId] * nrep, massVal, 0.0, 0.0});
    }
  }
  out.replicatedData = std::move(rep);

  if (!out.passedEquivalence)
  {
    throw std::runtime_error(std::format(
        "[FrenkelLadd]: explicit periodic replication failed equivalence check (dE={:.3e}, dF={:.3e}, dV={:.3e})",
        dEnergyKJMolAtom, maxForceDiff, dVol));
  }

  if (outputDir.has_value())
  {
    std::filesystem::create_directories(*outputDir);
    const std::filesystem::path repPath = *outputDir / "replicated.explicit.data";
    writeLammpsDataFile(repPath, out.replicatedData,
                        "Explicit periodic graph replication; original force-field term identities preserved");
    writeThermoSampleDat(*outputDir / "rep.dat", resRep, out.replicatedData.cell.volume());
    writeLammpsForceDump(*outputDir / "rep.dump", 0, out.replicatedData.cell, out.replicatedData.atoms,
                         resRep.forcesBySlot);

    const std::string repSha = sha256HexFile(repPath);
    {
      std::ofstream offOut(*outputDir / "periodic_bond_offsets.json");
      const nlohmann::json offJson = {{"source_cell_A",
                                       {{sourceData.cell.lx, 0.0, 0.0},
                                        {sourceData.cell.xy, sourceData.cell.ly, 0.0},
                                        {sourceData.cell.xz, sourceData.cell.yz, sourceData.cell.lz}}},
                                      {"replication", {nx, ny, nz}},
                                      {"source_bonds", bondRecords}};
      offOut << offJson.dump(2) << '\n';
    }
    {
      std::ofstream prepOut(*outputDir / "preparation.json");
      const nlohmann::json prepJson = {
          {"replication_plan", out.plan.toJson()},
          {"file_sha256", {{"replicated.explicit.data", repSha}}},
          {"explicit_periodic_replication", {{"native_replicate_bond_periodic_not_used", true}}}};
      prepOut << prepJson.dump(2) << '\n';
    }
    {
      nlohmann::json eqJson = out.toJson();
      eqJson["sha256"] = repSha;
      std::ofstream eqOut(*outputDir / "equivalence.json");
      eqOut << eqJson.dump(2) << '\n';
    }
  }
  return out;
}

nlohmann::json FLZeroKelvinRelaxationSummary::toJson() const
{
  return {{"U0_cell_kcal_mol", this->u0CellKcalMol},
          {"U0_kJ_mol_atom", this->u0KJMolAtom},
          {"volume_A3", this->volumeA3},
          {"min_height_A", this->minimumHeightA},
          {"max_F_kcal_mol_A", this->maxAtomForceKcalMolA},
          {"max_stress_atm", this->maxAbsStressAtm},
          {"wall_seconds", this->wallSeconds},
          {"extra_relaxation", this->extraRefinementTriggered},
          {"retained_refinement", this->extraRefinementRetained},
          {"static_residual_check", this->staticResidualCheck},
          {"alternating_cycles_executed", this->alternatingCyclesExecuted},
          {"minimum_sha256", this->minimumSha256},
          {"minimizer_backend", "raspa3_native_fire_lbfgs_and_triclinic_box_relax_cg"},
          {"exact_lammps_cg_linesearch_equivalence", false}};
}

FLZeroKelvinRelaxationSummary relaxZeroKelvinStructureAndCell(const FLLammpsDataFile& startData,
                                                              const FLForceFieldParameters& ffParams,
                                                              const std::optional<std::filesystem::path>& outputDir,
                                                              std::size_t maxAlternatingCycles,
                                                              std::size_t maxRefinementCycles, std::size_t numThreads,
                                                              bool useGPU, FLOptimizerKind fixedCellOptimizer)
{
  const auto t0 = std::chrono::steady_clock::now();
  FLForceFieldEvaluator evaluator(startData, ffParams, 2.0, numThreads);
  if (useGPU && !ffParams.tailCorrection)
  {
    attachCudaForceFieldBackend(evaluator);
  }
  FLState state = FLForceFieldEvaluator::makeInitialState(startData, ffParams);
  const std::size_t n = state.atoms.size();

  auto runFixedCellStage = [&](double ftol, double dmax, std::size_t maxIter, std::size_t maxEval)
  {
    if (fixedCellOptimizer == FLOptimizerKind::LBFGS)
    {
      (void)minimizeFixedCellLBFGS(state, evaluator, 0.0, ftol, dmax, maxIter, maxEval);
    }
    (void)minimizeFixedCellCG(state, evaluator, ftol, dmax, maxIter, maxEval);
  };

  // 1. Fixed-cell pre-relaxation (`dmax = 0.05`, `minimize 0.0 0.01 2000 20000`, Sec. 4.1).
  (void)minimizeFixedCellStructure(state, evaluator, fixedCellOptimizer, 0.0, 0.01, 0.05, 2000, 20000);

  // 2. Alternating fixed-cell optimizer and triclinic box/relax CG (up to maxAlternatingCycles, |dU_cell| < 0.01
  // kcal/mol).
  FLEvaluationResult cycleEval{};
  std::size_t executedCycles = 0;
  for (std::size_t cycle = 1; cycle <= maxAlternatingCycles; ++cycle)
  {
    executedCycles = cycle;
    evaluator.evaluateInto(state, cycleEval, false);
    const double beforePE = cycleEval.energy.pe;
    runFixedCellStage(0.005, 0.05, 2000, 20000);
    (void)minimizeTriclinicBoxRelaxCG(state, evaluator, 0.0, 0.005, 0.05, 0.0005, 2000, 20000);
    evaluator.evaluateInto(state, cycleEval, false);
    const double afterPE = cycleEval.energy.pe;
    if (std::abs(beforePE - afterPE) < 0.01)
    {
      break;
    }
  }
  // Final fixed-cell relaxation after releasing box/relax.
  runFixedCellStage(0.005, 0.05, 2000, 20000);

  FLEvaluationResult firstEval{};
  evaluator.evaluateInto(state, firstEval, true);
  const double initialMaxF = maxAtomForceVectorNorm(firstEval.forcesBySlot);
  const double initialMaxStress = maxAbsStressComponent(firstEval.pressureAtm);
  const FLState preservedFirstState = state;

  bool refineTriggered = (initialMaxStress >= 10.0 || initialMaxF >= 0.01);
  bool refineRetained = false;

  if (refineTriggered && maxRefinementCycles > 0)
  {
    FLEvaluationResult cur{};
    for (std::size_t rCycle = 1; rCycle <= maxRefinementCycles; ++rCycle)
    {
      (void)minimizeTriclinicBoxRelaxCG(state, evaluator, 0.0, 0.005, 0.03, 0.0002, 500, 5000);
      runFixedCellStage(0.005, 0.03, 500, 5000);
      evaluator.evaluateInto(state, cur, true);
      if (maxAtomForceInfNorm(cur.forcesBySlot) < 0.005 && maxAbsStressComponent(cur.pressureAtm) < 10.0)
      {
        break;
      }
    }
    FLEvaluationResult refinedEval{};
    evaluator.evaluateInto(state, refinedEval, true);
    const double refinedMaxF = maxAtomForceVectorNorm(refinedEval.forcesBySlot);
    if (refinedEval.energy.pe <= firstEval.energy.pe && refinedMaxF < std::max(0.01, initialMaxF))
    {
      refineRetained = true;
      firstEval = std::move(refinedEval);
    }
    else
    {
      state = preservedFirstState;
      evaluator.invalidateNeighborList();
      evaluator.evaluateInto(state, firstEval, true);
    }
  }

  FLLammpsDataFile minData = startData;
  minData.cell = state.cell;
  minData.atoms = state.atoms;

  FLZeroKelvinRelaxationSummary out{};
  out.u0CellKcalMol = firstEval.energy.pe;
  out.u0KJMolAtom = (firstEval.energy.pe * Constants::SI::kcalToKJ) / static_cast<double>(n);
  out.volumeA3 = state.cell.volume();
  out.minimumHeightA = state.cell.minimumPerpendicularHeight();
  out.maxAtomForceKcalMolA = maxAtomForceVectorNorm(firstEval.forcesBySlot);
  out.maxAbsStressAtm = maxAbsStressComponent(firstEval.pressureAtm);
  out.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out.extraRefinementTriggered = refineTriggered;
  out.extraRefinementRetained = refineRetained;
  out.staticResidualCheck = (out.maxAtomForceKcalMolA < 0.01 && out.maxAbsStressAtm < 10.0);
  out.alternatingCyclesExecuted = executedCycles;

  if (outputDir.has_value())
  {
    std::filesystem::create_directories(*outputDir);
    const std::filesystem::path minPath = *outputDir / "minimum.data";
    writeLammpsDataFile(minPath, minData, "RASPA3 Frenkel-Ladd 0 K minimized structure");
    writeThermoSampleDat(*outputDir / "min.dat", firstEval, out.volumeA3);
    writeLammpsForceDump(*outputDir / "min.dump", 0, minData.cell, minData.atoms, firstEval.forcesBySlot);
    out.minimumSha256 = sha256HexFile(minPath);
    std::ofstream statOut(*outputDir / "static.json");
    statOut << out.toJson().dump(2) << '\n';
  }
  out.minimumData = std::move(minData);
  return out;
}

nlohmann::json FLThermalPreparationOutput::toJson() const
{
  nlohmann::json springsArr = nlohmann::json::array();
  for (std::size_t i = 0; i < this->springsFromMSD.size(); ++i)
  {
    const EinsteinTypeEntry& e = this->springsFromMSD[i];
    springsArr.push_back(
        {{"type", e.typeId},
         {"count", e.count},
         {"mass_u", e.massU},
         {"k_kcal_mol_A2", e.springKcalMolA2},
         {"mean_MSD_A2", e.msdA2},
         {"floor_applied", i < this->springFloorApplied.size() ? this->springFloorApplied[i] : false}});
  }
  const char* baroStr = (this->barostatMode == FLBarostatMode::FixedCell)
                            ? "fixed_cell"
                            : (this->barostatMode == FLBarostatMode::Isotropic
                                   ? "isotropic"
                                   : (this->barostatMode == FLBarostatMode::Anisotropic ? "anisotropic" : "triclinic"));
  const char* msdThermStr =
      (this->msdThermostat == FLThermostatKind::ProjectedLangevin) ? "projected_langevin_baoab" : "global_csvr";
  return {{"mean_cell_A",
           {{this->meanCell.lx, 0.0, 0.0},
            {this->meanCell.xy, this->meanCell.ly, 0.0},
            {this->meanCell.xz, this->meanCell.yz, this->meanCell.lz}}},
          {"volume_det_mean_H_A3", this->meanCellDeterminantVolumeA3},
          {"external_pressure_atm", this->externalPressureAtm},
          {"barostat_mode", baroStr},
          {"msd_thermostat", msdThermStr},
          {"mean_npt_volume_A3", this->meanNptVolumeA3},
          {"mean_npt_PE_kJ_mol_atom", this->meanNptPEKJMolAtom},
          {"mean_npt_T_K", this->meanNptTemperatureK},
          {"npt_wall_seconds", this->nptWallSeconds},
          {"mean_cell_quench_wall_seconds", this->quenchWallSeconds},
          {"msd_wall_seconds", this->msdWallSeconds},
          {"mean_cell_quench", this->meanCellFireSummary.toJson()},
          {"anchor_restore_max_abs_delta_A", this->anchorRestoreMaxAbsDiffA},
          {"springs", springsArr},
          {"barostat_backend", (this->barostatMode == FLBarostatMode::FixedCell) ? "fixed_cell_skip_npt"
                                                                                 : "raspa3_mtk_nph_with_global_csvr"},
          {"exact_lammps_fix_nh_step_equivalence", false}};
}

FLThermalPreparationOutput prepareThermalCellAndSprings(const FLLammpsDataFile& replicatedData,
                                                        const FLForceFieldParameters& ffParams,
                                                        const FLThermalPreparationSettings& settings,
                                                        const std::optional<std::filesystem::path>& outputDir)
{
  const bool runBarostat = (settings.barostatMode != FLBarostatMode::FixedCell);
  if (settings.sampleIntervalSteps == 0 || (settings.msdAveragingSteps % settings.sampleIntervalSteps) != 0 ||
      settings.msdAveragingSteps == 0 ||
      (runBarostat &&
       (settings.nptAveragingSteps == 0 || (settings.nptAveragingSteps % settings.sampleIntervalSteps) != 0)))
  {
    throw std::invalid_argument(
        "[FrenkelLadd]: NPT and MSD averaging steps must be positive multiples of sampleIntervalSteps");
  }

  FLForceFieldEvaluator evaluator(replicatedData, ffParams, 2.0, settings.numThreads);
  if (settings.useGPU)
  {
    attachCudaForceFieldBackend(evaluator);
  }
  FLState state = FLForceFieldEvaluator::makeInitialState(replicatedData, ffParams);
  const std::size_t n = state.atoms.size();
  const double nu = static_cast<double>(3 * n - 3);
  const double halfDt = 0.5 * settings.dtFs;
  const double halfDtAccel = halfDt * Constants::MD::ftm2v;

  ExactAccumulator sumLx{};
  ExactAccumulator sumLy{};
  ExactAccumulator sumLz{};
  ExactAccumulator sumXy{};
  ExactAccumulator sumXz{};
  ExactAccumulator sumYz{};
  std::size_t cellSamples = 0;

  const std::size_t blockSpan =
      runBarostat ? std::max<std::size_t>(1, std::min(settings.nptBlockSteps, settings.nptAveragingSteps)) : 1uz;
  ExactAccumulator blkPE{};
  ExactAccumulator blkT{};
  ExactAccumulator blkV{};
  ExactAccumulator blkLx{};
  ExactAccumulator blkLy{};
  ExactAccumulator blkLz{};
  ExactAccumulator blkXy{};
  ExactAccumulator blkXz{};
  ExactAccumulator blkYz{};
  std::size_t blkCount = 0;

  ExactAccumulator allBlockPE{};
  ExactAccumulator allBlockT{};
  ExactAccumulator allBlockV{};
  std::size_t totalBlocksRecorded = 0;

  std::ofstream nptBlocksOut;
  if (outputDir.has_value())
  {
    std::filesystem::create_directories(*outputDir);
    if (runBarostat)
    {
      nptBlocksOut.open(*outputDir / "npt_blocks.dat");
      std::print(nptBlocksOut, "# Time-averaged data for fix paNPT\n");
    }
  }

  auto recordNptAveragingStep =
      [&](std::size_t avgStep, std::size_t globalStep, double peKcal, double tempNow, const FLCell& cNow)
  {
    if ((avgStep % settings.sampleIntervalSteps) == 0)
    {
      sumLx.add(cNow.lx);
      sumLy.add(cNow.ly);
      sumLz.add(cNow.lz);
      sumXy.add(cNow.xy);
      sumXz.add(cNow.xz);
      sumYz.add(cNow.yz);
      ++cellSamples;
    }

    blkPE.add(peKcal);
    blkT.add(tempNow);
    blkV.add(cNow.volume());
    blkLx.add(cNow.lx);
    blkLy.add(cNow.ly);
    blkLz.add(cNow.lz);
    blkXy.add(cNow.xy);
    blkXz.add(cNow.xz);
    blkYz.add(cNow.yz);
    ++blkCount;

    if ((avgStep % blockSpan) == 0)
    {
      const double invB = 1.0 / static_cast<double>(blkCount);
      const double mPE = blkPE.total() * invB;
      const double mT = blkT.total() * invB;
      const double mV = blkV.total() * invB;
      allBlockPE.add(mPE);
      allBlockT.add(mT);
      allBlockV.add(mV);
      ++totalBlocksRecorded;
      if (nptBlocksOut.is_open())
      {
        std::print(nptBlocksOut, "{} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g}\n",
                   globalStep, mPE, mT, mV, blkLx.total() * invB, blkLy.total() * invB, blkLz.total() * invB,
                   blkXy.total() * invB, blkXz.total() * invB, blkYz.total() * invB);
      }
      blkPE = ExactAccumulator{};
      blkT = ExactAccumulator{};
      blkV = ExactAccumulator{};
      blkLx = ExactAccumulator{};
      blkLy = ExactAccumulator{};
      blkLz = ExactAccumulator{};
      blkXy = ExactAccumulator{};
      blkXz = ExactAccumulator{};
      blkYz = ExactAccumulator{};
      blkCount = 0;
    }
  };

  // Stage 1-2: MTK NPH (Triclinic, Anisotropic, or Isotropic) + global CSVR, or FixedCell bypass (Sec. 5.2).
  const std::size_t totalNptSteps = runBarostat ? (settings.nptEquilibrationSteps + settings.nptAveragingSteps) : 0uz;
  const auto tNpt0 = std::chrono::steady_clock::now();
  if (!runBarostat)
  {
    sumLx.add(state.cell.lx);
    sumLy.add(state.cell.ly);
    sumLz.add(state.cell.lz);
    sumXy.add(state.cell.xy);
    sumXz.add(state.cell.xz);
    sumYz.add(state.cell.yz);
    cellSamples = 1uz;
  }
  else if (evaluator.deviceBackend != nullptr)
  {
    const std::vector<FLGpuNphStepSample> gpuSamples =
        runTriclinicNPHGpuResident(state, evaluator, settings.nptEquilibrationSteps, settings.nptAveragingSteps,
                                   settings.temperatureK, settings.externalPressureAtm, settings.tauThermostatFs,
                                   settings.tauBarostatFs, settings.dtFs, settings.seed, settings.barostatMode);
    for (std::size_t idx = 0; idx < gpuSamples.size(); ++idx)
    {
      const FLGpuNphStepSample& smp = gpuSamples[idx];
      const std::size_t avgStep = idx + 1;
      const std::size_t globalStep = settings.nptEquilibrationSteps + avgStep;
      const FLCell cNow(state.cell.origin, smp.lx, smp.ly, smp.lz, smp.xy, smp.xz, smp.yz);
      recordNptAveragingStep(avgStep, globalStep, smp.peKcalMol, smp.tempK, cNow);
    }
  }
  else
  {
    RandomNumber nptVelRng(static_cast<std::size_t>(settings.seed));
    RandomNumber nptCsvrRng(static_cast<std::size_t>(settings.seed));
    initializeGaussianVelocities(state, settings.temperatureK, nptVelRng);

    const double3 fixedPoint = state.computeUnwrappedCOM();
    const double barostatMassW =
        ((nu + 3.0) * Constants::MD::boltz * settings.temperatureK * settings.tauBarostatFs * settings.tauBarostatFs) /
        3.0;
    const double pExtKcalA3 = settings.externalPressureAtm / Constants::MD::nktv2p;

    // Lower-triangular barostat strain-rate components {eta_xx, eta_yy, eta_zz, eta_yx, eta_zx, eta_zy} [1/fs].
    std::array<double, 6> eta{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    auto computeBarostatForces = [&](const FLEvaluationResult& ev, const FLState& st) -> std::array<double, 6>
    {
      double kxx = 0.0;
      double kyy = 0.0;
      double kzz = 0.0;
      double kxy = 0.0;
      double kxz = 0.0;
      double kyz = 0.0;
      for (std::size_t s = 0; s < n; ++s)
      {
        const double m = st.massesBySlot[s];
        const double3& v = st.atoms[s].velocity;
        kxx += m * v.x * v.x;
        kyy += m * v.y * v.y;
        kzz += m * v.z * v.z;
        kxy += m * v.x * v.y;
        kxz += m * v.x * v.z;
        kyz += m * v.y * v.z;
      }
      kxx *= Constants::MD::mvv2e;
      kyy *= Constants::MD::mvv2e;
      kzz *= Constants::MD::mvv2e;
      kxy *= Constants::MD::mvv2e;
      kxz *= Constants::MD::mvv2e;
      kyz *= Constants::MD::mvv2e;

      const double traceKE = kxx + kyy + kzz;
      const double mtkMeasure = (2.0 * traceKE) / nu;  // MTK volume measure term (averages to R_MD * T)
      const double pv = pExtKcalA3 * st.cell.volume();

      std::array<double, 6> bf = {(ev.virialKcalMol.m11 + kxx - pv) + mtkMeasure,
                                  (ev.virialKcalMol.m22 + kyy - pv) + mtkMeasure,
                                  (ev.virialKcalMol.m33 + kzz - pv) + mtkMeasure,
                                  0.5 * (ev.virialKcalMol.m12 + ev.virialKcalMol.m21) + kxy,
                                  0.5 * (ev.virialKcalMol.m13 + ev.virialKcalMol.m31) + kxz,
                                  0.5 * (ev.virialKcalMol.m23 + ev.virialKcalMol.m32) + kyz};
      if (settings.barostatMode == FLBarostatMode::Isotropic)
      {
        const double fIso = (bf[0] + bf[1] + bf[2]) / 3.0;
        bf = {fIso, fIso, fIso, 0.0, 0.0, 0.0};
      }
      else if (settings.barostatMode == FLBarostatMode::Anisotropic)
      {
        bf[3] = 0.0;
        bf[4] = 0.0;
        bf[5] = 0.0;
      }
      return bf;
    };

    FLEvaluationResult eval{};
    evaluator.evaluateInto(state, eval, true);

    for (std::size_t step = 1; step <= totalNptSteps; ++step)
    {
      const std::array<double, 6> baroF1 = computeBarostatForces(eval, state);
      for (std::size_t k = 0; k < 6; ++k)
      {
        eta[k] = (settings.barostatMode != FLBarostatMode::Triclinic && k >= 3)
                     ? 0.0
                     : (eta[k] + (halfDt / barostatMassW) * baroF1[k]);
      }
      if (settings.barostatMode == FLBarostatMode::Isotropic)
      {
        const double eIso = (eta[0] + eta[1] + eta[2]) / 3.0;
        eta[0] = eIso;
        eta[1] = eIso;
        eta[2] = eIso;
      }

      const double traceEta = (eta[0] + eta[1] + eta[2]) / nu;
      for (std::size_t s = 0; s < n; ++s)
      {
        double3& v = state.atoms[s].velocity;
        const double3& f = eval.forcesBySlot[s];
        const double invM = 1.0 / state.massesBySlot[s];
        const double dampX = (eta[0] + traceEta) * v.x + eta[3] * v.y + eta[4] * v.z;
        const double dampY = (eta[1] + traceEta) * v.y + eta[5] * v.z;
        const double dampZ = (eta[2] + traceEta) * v.z;
        v += halfDtAccel * invM * f - halfDt * double3(dampX, dampY, dampZ);
      }

      const FLCell oldCell = state.cell;
      const double expX = std::exp(settings.dtFs * eta[0]);
      const double expY = std::exp(settings.dtFs * eta[1]);
      const double expZ = std::exp(settings.dtFs * eta[2]);
      const double newLx = oldCell.lx * expX;
      const double newLy = oldCell.ly * expY;
      const double newLz = oldCell.lz * expZ;
      double newXy = 0.0;
      double newXz = 0.0;
      double newYz = 0.0;
      if (settings.barostatMode == FLBarostatMode::Triclinic)
      {
        newXy = oldCell.xy * expX + settings.dtFs * oldCell.ly * eta[3];
        newXz = oldCell.xz * expX + settings.dtFs * (oldCell.yz * eta[3] + oldCell.lz * eta[4]);
        newYz = oldCell.yz * expY + settings.dtFs * oldCell.lz * eta[5];
      }
      else
      {
        newXy = oldCell.xy * expY;
        newXz = oldCell.xz * expZ;
        newYz = oldCell.yz * expZ;
      }
      state.cell = FLCell(oldCell.origin, newLx, newLy, newLz, newXy, newXz, newYz);

      for (std::size_t s = 0; s < n; ++s)
      {
        const double3 rOld = oldCell.unwrapPosition(state.atoms[s].position, state.atoms[s].image);
        const double3 relFrac = oldCell.toFractional(oldCell.origin + (rOld - fixedPoint));
        const double3 rAff = fixedPoint + state.cell.rowMultiply(relFrac);
        const double3 rNew = rAff + settings.dtFs * state.atoms[s].velocity;
        state.atoms[s].image = int3(0, 0, 0);
        state.atoms[s].position = rNew;
        state.cell.wrapPositionAndUpdateImage(state.atoms[s].position, state.atoms[s].image);
      }

      evaluator.evaluateInto(state, eval, true);

      const double traceEta2 = (eta[0] + eta[1] + eta[2]) / nu;
      for (std::size_t s = 0; s < n; ++s)
      {
        double3& v = state.atoms[s].velocity;
        const double3& f = eval.forcesBySlot[s];
        const double invM = 1.0 / state.massesBySlot[s];
        const double dampX = (eta[0] + traceEta2) * v.x + eta[3] * v.y + eta[4] * v.z;
        const double dampY = (eta[1] + traceEta2) * v.y + eta[5] * v.z;
        const double dampZ = (eta[2] + traceEta2) * v.z;
        v += halfDtAccel * invM * f - halfDt * double3(dampX, dampY, dampZ);
      }

      const std::array<double, 6> baroF2 = computeBarostatForces(eval, state);
      for (std::size_t k = 0; k < 6; ++k)
      {
        eta[k] = (settings.barostatMode != FLBarostatMode::Triclinic && k >= 3)
                     ? 0.0
                     : (eta[k] + (halfDt / barostatMassW) * baroF2[k]);
      }
      if (settings.barostatMode == FLBarostatMode::Isotropic)
      {
        const double eIso = (eta[0] + eta[1] + eta[2]) / 3.0;
        eta[0] = eIso;
        eta[1] = eIso;
        eta[2] = eIso;
      }

      removeLinearMomentumRescale(state);
      (void)applyGlobalCSVR(state, settings.temperatureK, settings.tauThermostatFs, settings.dtFs, nptCsvrRng);

      if (step > settings.nptEquilibrationSteps)
      {
        const auto [keNow, tempNow] = computeComRelativeKineticEnergyAndTemp(state);
        (void)keNow;
        recordNptAveragingStep(step - settings.nptEquilibrationSteps, step, eval.energy.pe, tempNow, state.cell);
      }
    }
  }
  const double nptWallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tNpt0).count();
  if (nptBlocksOut.is_open()) nptBlocksOut.close();

  // Stage 3: Remap fractional coordinates to origin-zero mean cell <H> and run fixed-cell minimization (Sec. 5.2).
  const double invSamples = 1.0 / static_cast<double>(cellSamples);
  const FLCell meanCell(double3(0.0, 0.0, 0.0), sumLx.total() * invSamples, sumLy.total() * invSamples,
                        sumLz.total() * invSamples, sumXy.total() * invSamples, sumXz.total() * invSamples,
                        sumYz.total() * invSamples);

  const FLCell endNptCell = state.cell;
  state.cell = meanCell;
  for (std::size_t s = 0; s < n; ++s)
  {
    const double3 sWrapped = endNptCell.toFractional(state.atoms[s].position);
    state.atoms[s].position = meanCell.toCartesian(sWrapped);
    state.cell.wrapPositionAndUpdateImage(state.atoms[s].position, state.atoms[s].image);
    state.atoms[s].velocity = double3(0.0, 0.0, 0.0);
  }
  evaluator.invalidateNeighborList();

  FLThermalPreparationOutput out{};
  out.meanCell = meanCell;
  out.meanCellDeterminantVolumeA3 = meanCell.volume();
  out.externalPressureAtm = settings.externalPressureAtm;
  out.barostatMode = settings.barostatMode;
  out.msdThermostat = settings.msdThermostat;
  out.nptWallSeconds = runBarostat ? nptWallSec : 0.0;
  if (!runBarostat)
  {
    out.meanNptVolumeA3 = out.meanCellDeterminantVolumeA3;
    out.meanNptTemperatureK = settings.temperatureK;
  }
  else if (totalBlocksRecorded > 0)
  {
    const double invBlocks = 1.0 / static_cast<double>(totalBlocksRecorded);
    out.meanNptPEKJMolAtom = (allBlockPE.total() * invBlocks * Constants::SI::kcalToKJ) / static_cast<double>(n);
    out.meanNptTemperatureK = allBlockT.total() * invBlocks;
    out.meanNptVolumeA3 = allBlockV.total() * invBlocks;
  }

  const auto tQuench0 = std::chrono::steady_clock::now();
  out.meanCellFireSummary =
      minimizeFixedCellStructure(state, evaluator, settings.optimizer, 1.0e-6, 0.0, 0.05, 10000, 100000);
  out.quenchWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tQuench0).count();

  // Save exact minimized anchor state (`msd_reference.dump` / `thermal_reference.data`) BEFORE MSD dynamics (Sec. 6).
  const std::vector<FLAtomRecord> minimizedAnchorAtoms = state.atoms;
  std::vector<double3> anchorUnwrappedBySlot(n);
  for (std::size_t s = 0; s < n; ++s)
  {
    anchorUnwrappedBySlot[s] = state.unwrappedPositionBySlot(s);
  }

  if (outputDir.has_value())
  {
    {
      std::ofstream cellAvgOut(*outputDir / "cell_average.dat");
      std::print(cellAvgOut, "# Time-averaged data for fix cellmean\n");
      std::print(cellAvgOut, "{} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g}\n", totalNptSteps, meanCell.lx,
                 meanCell.ly, meanCell.lz, meanCell.xy, meanCell.xz, meanCell.yz);
    }
    {
      std::ofstream volOut(*outputDir / "volume.dat");
      std::print(volOut, "{:.17g}\n", out.meanCellDeterminantVolumeA3);
    }
    if (std::filesystem::exists(*outputDir / "npt_blocks.dat"))
    {
      const nlohmann::json tbJson = {
          {"source", "second NPT segment of FL"},          {"block_fs", static_cast<double>(blockSpan) * settings.dtFs},
          {"mean_PE_kJ_mol_atom", out.meanNptPEKJMolAtom}, {"mean_T_K", out.meanNptTemperatureK},
          {"mean_volume_A3", out.meanNptVolumeA3},         {"sha256", sha256HexFile(*outputDir / "npt_blocks.dat")}};
      std::ofstream tbOut(*outputDir / "thermal_blocks.json");
      tbOut << tbJson.dump(2) << '\n';
    }
    FLLammpsDataFile thermalRef = replicatedData;
    thermalRef.cell = meanCell;
    thermalRef.atoms = minimizedAnchorAtoms;
    writeLammpsDataFile(*outputDir / "thermal_reference.data", thermalRef,
                        "RASPA3 Frenkel-Ladd mean-cell minimized thermal reference");
    writeLammpsPositionDump(*outputDir / "msd_reference.dump", 0, meanCell, minimizedAnchorAtoms);
  }

  // Stage 4-5: Fixed-cell Velocity Verlet + momentum rescale + global CSVR for per-type 3D unwrapped MSD (Sec. 6).
  std::map<std::size_t, std::vector<std::size_t>> slotsByType;
  for (std::size_t s = 0; s < n; ++s)
  {
    slotsByType[state.atoms[s].type].push_back(s);
  }
  std::vector<std::size_t> sortedTypes;
  sortedTypes.reserve(slotsByType.size());
  for (const auto& [typeId, _] : slotsByType) sortedTypes.push_back(typeId);

  const auto tMsd0 = std::chrono::steady_clock::now();
  std::vector<double> meanMsdByType(sortedTypes.size(), 0.0);
  if (evaluator.deviceBackend != nullptr)
  {
    meanMsdByType =
        runFixedCellMSDGpuResident(state, evaluator, anchorUnwrappedBySlot, sortedTypes, settings.msdEquilibrationSteps,
                                   settings.msdAveragingSteps, settings.sampleIntervalSteps, settings.temperatureK,
                                   settings.tauThermostatFs, settings.dtFs, settings.seed, settings.msdThermostat);
  }
  else
  {
    std::vector<ExactAccumulator> msdSums(sortedTypes.size());
    std::size_t msdSampleCount = 0;

    RandomNumber msdVelRng(static_cast<std::size_t>(settings.seed));
    RandomNumber msdCsvrRng(static_cast<std::size_t>(settings.seed));
    initializeGaussianVelocities(state, settings.temperatureK, msdVelRng);
    FLEvaluationResult msdEval{};
    evaluator.evaluateInto(state, msdEval, false);

    const bool useProjLangMsd = (settings.msdThermostat == FLThermostatKind::ProjectedLangevin);
    std::vector<double3> msdForces =
        useProjLangMsd ? projectForcesMassWeighted(msdEval.forcesBySlot, state.massesBySlot) : msdEval.forcesBySlot;

    const std::size_t totalMsdSteps = settings.msdEquilibrationSteps + settings.msdAveragingSteps;
    for (std::size_t step = 1; step <= totalMsdSteps; ++step)
    {
      if (useProjLangMsd)
      {
        for (std::size_t s = 0; s < n; ++s)
        {
          const double invM = 1.0 / state.massesBySlot[s];
          state.atoms[s].velocity += (halfDtAccel * invM) * msdForces[s];
          state.atoms[s].position += halfDt * state.atoms[s].velocity;
        }
        applyProjectedLangevinOU(state, settings.temperatureK, settings.tauThermostatFs, settings.dtFs, settings.seed,
                                 step);
        for (std::size_t s = 0; s < n; ++s)
        {
          state.atoms[s].position += halfDt * state.atoms[s].velocity;
        }
        state.wrapAllPositions();
        evaluator.evaluateInto(state, msdEval, false);
        msdForces = projectForcesMassWeighted(msdEval.forcesBySlot, state.massesBySlot);
        double3 pSum{0.0, 0.0, 0.0};
        for (std::size_t s = 0; s < n; ++s)
        {
          const double m = state.massesBySlot[s];
          state.atoms[s].velocity += (halfDtAccel / m) * msdForces[s];
          pSum += m * state.atoms[s].velocity;
        }
        const double3 vComEps = pSum / state.totalMassU;
        for (std::size_t s = 0; s < n; ++s)
        {
          state.atoms[s].velocity -= vComEps;
        }
      }
      else
      {
        for (std::size_t s = 0; s < n; ++s)
        {
          const double invM = 1.0 / state.massesBySlot[s];
          state.atoms[s].velocity += (halfDtAccel * invM) * msdEval.forcesBySlot[s];
          state.atoms[s].position += settings.dtFs * state.atoms[s].velocity;
        }
        state.wrapAllPositions();
        evaluator.evaluateInto(state, msdEval, false);
        for (std::size_t s = 0; s < n; ++s)
        {
          const double invM = 1.0 / state.massesBySlot[s];
          state.atoms[s].velocity += (halfDtAccel * invM) * msdEval.forcesBySlot[s];
        }
        removeLinearMomentumRescale(state);
        (void)applyGlobalCSVR(state, settings.temperatureK, settings.tauThermostatFs, settings.dtFs, msdCsvrRng);
      }

      if (step > settings.msdEquilibrationSteps &&
          ((step - settings.msdEquilibrationSteps) % settings.sampleIntervalSteps) == 0)
      {
        for (std::size_t tIdx = 0; tIdx < sortedTypes.size(); ++tIdx)
        {
          const std::vector<std::size_t>& slots = slotsByType[sortedTypes[tIdx]];
          ExactAccumulator frameSqSum{};
          for (std::size_t s : slots)
          {
            const double3 disp = state.unwrappedPositionBySlot(s) - anchorUnwrappedBySlot[s];
            frameSqSum.add(disp.length_squared());
          }
          msdSums[tIdx].add(frameSqSum.total() / static_cast<double>(slots.size()));
        }
        ++msdSampleCount;
      }
    }
    for (std::size_t tIdx = 0; tIdx < sortedTypes.size(); ++tIdx)
    {
      meanMsdByType[tIdx] = msdSums[tIdx].total() / static_cast<double>(msdSampleCount);
    }
  }
  out.msdWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tMsd0).count();

  for (std::size_t tIdx = 0; tIdx < sortedTypes.size(); ++tIdx)
  {
    const std::size_t typeId = sortedTypes[tIdx];
    const std::vector<std::size_t>& slots = slotsByType[typeId];
    const double meanMsd = meanMsdByType[tIdx];
    const auto [springK, floored] = springFromMSD(meanMsd, settings.temperatureK);
    const double massU = state.massesBySlot[slots.front()];
    out.springsFromMSD.push_back(EinsteinTypeEntry{typeId, slots.size(), massU, springK, meanMsd});
    out.springFloorApplied.push_back(floored);
  }

  // Stage 6: Restore exact minimized MSD anchor coordinates & periodic images before defining springs (Sec. 6.4-6.5).
  state.atoms = minimizedAnchorAtoms;
  for (FLAtomRecord& atom : state.atoms) atom.velocity = double3(0.0, 0.0, 0.0);
  evaluator.invalidateNeighborList();
  (void)evaluator.evaluate(state);

  double maxRestoreDiff = 0.0;
  for (std::size_t s = 0; s < n; ++s)
  {
    const double3 d = state.unwrappedPositionBySlot(s) - anchorUnwrappedBySlot[s];
    maxRestoreDiff = std::max({maxRestoreDiff, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
  }
  out.anchorRestoreMaxAbsDiffA = maxRestoreDiff;
  if (!(maxRestoreDiff < 1.0e-8))
  {
    throw std::runtime_error("[FrenkelLadd]: anchor coordinate restoration exceeded 1e-8 A tolerance");
  }

  out.switchingReferenceData = replicatedData;
  out.switchingReferenceData.cell = meanCell;
  out.switchingReferenceData.atoms = state.atoms;

  std::string springRefDigest{};
  if (outputDir.has_value())
  {
    {
      std::ofstream fkOut(*outputDir / "force_k.dat");
      std::print(fkOut, "# type count mass_u k_kcal_mol_A2 mean_MSD_A2\n");
      for (const EinsteinTypeEntry& entry : out.springsFromMSD)
      {
        std::print(fkOut, "{} {} {:.17g} {:.17g} {:.17g}\n", entry.typeId, entry.count, entry.massU,
                   entry.springKcalMolA2, entry.msdA2);
      }
    }
    writeLammpsDataFile(*outputDir / "switching_reference.data", out.switchingReferenceData,
                        "RASPA3 Frenkel-Ladd switching reference (restored MSD anchor)");
    const std::filesystem::path springDumpPath = *outputDir / "spring_reference.dump";
    writeLammpsPositionDump(springDumpPath, 0, meanCell, state.atoms);
    springRefDigest = sha256HexFile(springDumpPath);

    // Cross-check written msd_reference.dump and spring_reference.dump (Sec. 6.5).
    const FLDumpFrame msdDump = readLammpsDumpFrame(*outputDir / "msd_reference.dump");
    const FLDumpFrame spDump = readLammpsDumpFrame(springDumpPath);
    if (msdDump.ids != spDump.ids || msdDump.types != spDump.types || msdDump.images != spDump.images)
    {
      throw std::runtime_error("[FrenkelLadd]: written msd_reference.dump and spring_reference.dump header mismatch");
    }
    double maxDumpDelta = 0.0;
    for (std::size_t k = 0; k < msdDump.positions.size(); ++k)
    {
      const double3 diff = msdDump.positions[k] - spDump.positions[k];
      maxDumpDelta = std::max({maxDumpDelta, std::abs(diff.x), std::abs(diff.y), std::abs(diff.z)});
    }
    if (!(maxDumpDelta < 1.0e-8))
    {
      throw std::runtime_error("[FrenkelLadd]: written dump anchor delta >= 1e-8 A");
    }
    out.anchorRestoreMaxAbsDiffA = maxDumpDelta;
  }

  out.anchoredSwitchingState = state;
  out.einsteinAnchor = FLEinsteinAnchor::fromStateAndTypeTable(
      out.anchoredSwitchingState, out.springsFromMSD, settings.nrep, out.meanCellDeterminantVolumeA3, springRefDigest);
  return out;
}

nlohmann::json FLContactDiagnostics::toJson() const
{
  nlohmann::json j = {{"metal_CN_not_five", this->metalCoordinationNotFive},
                      {"unusual_metal_CN", this->unusualMetalCoordination},
                      {"min_heavy_A", this->minHeavyHeavyA},
                      {"missing_trimer_COO", this->missingTrimerCarboxylate},
                      {"max_bond_A", this->maxBondLengthA},
                      {"max_bond_stretch_ratio", this->maxBondStretchRatio},
                      {"broken_bonds", this->brokenBonds},
                      {"metal_pairs_lost", this->metalPairsLost},
                      {"metal_pairs_gained", this->metalPairsGained},
                      {"contact_flag", this->contactFlag}};
  j["min_H_any_A"] =
      this->minHydrogenAnyA.has_value() ? nlohmann::json(*this->minHydrogenAnyA) : nlohmann::json(nullptr);
  j["min_metal_C_A"] =
      this->minMetalCarbonA.has_value() ? nlohmann::json(*this->minMetalCarbonA) : nlohmann::json(nullptr);
  j["min_unbonded_metal_C_A"] = this->minUnbondedMetalCarbonA.has_value()
                                    ? nlohmann::json(*this->minUnbondedMetalCarbonA)
                                    : nlohmann::json(nullptr);
  j["min_nonbonded_A"] =
      this->minNonbondedA.has_value() ? nlohmann::json(*this->minNonbondedA) : nlohmann::json(nullptr);
  return j;
}

std::pair<double, double> computeMinimumImageRmsdAndMaxDisp(const FLLammpsDataFile& referenceData,
                                                            const FLLammpsDataFile& targetData)
{
  const std::size_t n = referenceData.atoms.size();
  if (n == 0 || targetData.atoms.size() != n)
  {
    return {0.0, 0.0};
  }
  std::vector<double3> refFracById(n + 1);
  for (const FLAtomRecord& a : referenceData.atoms)
  {
    if (a.id >= 1 && a.id <= n)
    {
      refFracById[a.id] = referenceData.cell.toFractional(a.position);
    }
  }
  std::vector<double3> deltaFrac(n);
  double3 meanDeltaS{0.0, 0.0, 0.0};
  std::size_t validCount = 0;
  for (const FLAtomRecord& b : targetData.atoms)
  {
    if (b.id < 1 || b.id > n) continue;
    double3 ds = targetData.cell.toFractional(b.position) - refFracById[b.id];
    ds.x -= std::rint(ds.x);
    ds.y -= std::rint(ds.y);
    ds.z -= std::rint(ds.z);
    deltaFrac[b.id - 1] = ds;
    meanDeltaS += ds;
    ++validCount;
  }
  if (validCount == 0) return {0.0, 0.0};
  meanDeltaS = meanDeltaS / static_cast<double>(validCount);

  double sumSq = 0.0;
  double maxDisp = 0.0;
  for (std::size_t i = 0; i < n; ++i)
  {
    double3 ds = deltaFrac[i] - meanDeltaS;
    ds.x -= std::rint(ds.x);
    ds.y -= std::rint(ds.y);
    ds.z -= std::rint(ds.z);
    const double d = targetData.cell.rowMultiply(ds).length();
    sumSq += d * d;
    maxDisp = std::max(maxDisp, d);
  }
  return {std::sqrt(sumSq / static_cast<double>(n)), maxDisp};
}

FLContactDiagnostics assessStructureContacts(const FLLammpsDataFile& data, std::span<const std::string> siteTypeNames)
{
  const std::size_t n = data.atoms.size();
  if (n == 0) return FLContactDiagnostics{};

  std::vector<FLAtomRecord> atoms = data.atoms;
  std::ranges::sort(atoms, [](const FLAtomRecord& a, const FLAtomRecord& b) { return a.id < b.id; });

  auto isNonMetalOrMetalloidZ = [](std::size_t z) noexcept -> bool
  {
    switch (z)
    {
      case 1:
      case 2:
      case 5:
      case 6:
      case 7:
      case 8:
      case 9:
      case 10:
      case 14:
      case 15:
      case 16:
      case 17:
      case 18:
      case 32:
      case 33:
      case 34:
      case 35:
      case 36:
      case 51:
      case 52:
      case 53:
      case 54:
      case 85:
      case 86:
        return true;
      default:
        return false;
    }
  };
  auto isMetalZ = [&](std::size_t z) noexcept -> bool { return z > 0 && !isNonMetalOrMetalloidZ(z); };
  auto isDonorElementZ = [](std::size_t z) noexcept -> bool
  {
    return z == 7 || z == 8 || z == 9 || z == 15 || z == 16 || z == 17 || z == 33 || z == 34 || z == 35 || z == 52 ||
           z == 53;
  };

  auto inferZFromLabel = [](std::string_view label) -> std::size_t
  {
    if (label.empty() || label == "Du") return 0uz;
    std::string alpha;
    for (char ch : label)
    {
      if (std::isalpha(static_cast<unsigned char>(ch)))
      {
        alpha.push_back(ch);
        if (alpha.size() == 2uz) break;
      }
      else if (!alpha.empty())
      {
        break;
      }
    }
    if (alpha.empty()) return 0uz;
    alpha[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(alpha[0])));
    if (alpha.size() == 2uz)
    {
      alpha[1] = static_cast<char>(std::tolower(static_cast<unsigned char>(alpha[1])));
      if (alpha == "Lw") alpha = "Lr";
      const auto it2 = PredefinedElements::atomicNumberData.find(alpha);
      if (it2 != PredefinedElements::atomicNumberData.end() && it2->second > 0) return it2->second;
    }
    const std::string one(1, alpha[0]);
    const auto it1 = PredefinedElements::atomicNumberData.find(one);
    if (it1 != PredefinedElements::atomicNumberData.end() && it1->second > 0) return it1->second;
    return 0uz;
  };

  auto inferZFromMass = [](double massU) -> std::size_t
  {
    if (!(massU > 0.0)) return 0uz;
    // Disambiguate close isobaric pairs common in frameworks (Co 58.933 vs Ni 58.693; Ca 40.078 vs Ar 39.948).
    if (std::abs(massU - 58.933) < 0.12) return 27uz;
    if (std::abs(massU - 58.693) < 0.12) return 28uz;
    if (std::abs(massU - 40.078) < 0.18) return 20uz;

    std::size_t bestZ = 0uz;
    double bestDiff = 1.5;
    const std::size_t maxZ = std::min<std::size_t>(103uz, PredefinedElements::predefinedElements.size() - 1uz);
    for (std::size_t z = 1uz; z <= maxZ; ++z)
    {
      if (z == 2 || z == 10 || z == 18 || z == 36 || z == 54 || z == 86) continue;
      const double diff = std::abs(PredefinedElements::predefinedElements[z]._mass - massU);
      if (diff < bestDiff)
      {
        bestDiff = diff;
        bestZ = z;
      }
    }
    return bestZ;
  };

  const bool namesAreOneBasedTypes =
      (siteTypeNames.size() == data.atomTypes + 1uz && !siteTypeNames.empty() && siteTypeNames[0].empty());
  const bool namesAreZeroBasedTypes = (!namesAreOneBasedTypes && siteTypeNames.size() == data.atomTypes);
  const bool namesArePerAtom = (!namesAreOneBasedTypes && !namesAreZeroBasedTypes && siteTypeNames.size() == n);

  std::vector<double3> sf(n);
  std::vector<std::string> symbol(n);
  std::vector<std::size_t> atomicNum(n, 0uz);
  bool anyMissingLabel = false;

  for (std::size_t i = 0; i < n; ++i)
  {
    const double3 rawS = data.cell.toFractional(atoms[i].position);
    sf[i] = double3(wrapUnitInterval(rawS.x), wrapUnitInterval(rawS.y), wrapUnitInterval(rawS.z));
    const std::size_t t = atoms[i].type;
    if (namesAreOneBasedTypes && t >= 1uz && t < siteTypeNames.size())
    {
      symbol[i] = siteTypeNames[t];
    }
    else if (namesAreZeroBasedTypes && t >= 1uz && t <= siteTypeNames.size())
    {
      symbol[i] = siteTypeNames[t - 1uz];
    }
    else if (namesArePerAtom)
    {
      symbol[i] = siteTypeNames[i];
    }
    else if (const auto it = data.typeLabels.find(t); it != data.typeLabels.end() && !it->second.empty())
    {
      symbol[i] = it->second;
    }
    else
    {
      anyMissingLabel = true;
    }

    if (!symbol[i].empty())
    {
      atomicNum[i] = inferZFromLabel(symbol[i]);
    }
    if (atomicNum[i] == 0uz)
    {
      if (const auto mit = data.masses.find(t); mit != data.masses.end())
      {
        atomicNum[i] = inferZFromMass(mit->second);
        if (symbol[i].empty() && atomicNum[i] > 0uz)
        {
          symbol[i] = PredefinedElements::predefinedElements[atomicNum[i]]._chemicalSymbol;
        }
      }
    }
  }

  std::vector<std::set<std::size_t>> adj(n);
  for (const FLBondedRecord& bond : data.bonds)
  {
    if (bond.atomIds.size() < 2uz) continue;
    const std::size_t x = bond.atomIds[0] - 1uz;
    const std::size_t y = bond.atomIds[1] - 1uz;
    if (x >= n || y >= n || x == y) continue;
    adj[x].insert(y);
    adj[y].insert(x);
  }

  if (anyMissingLabel)
  {
    // Distinguish mu3-oxo trimer oxygens ("O_2_z": oxygen bonded to 3 metals and 0 non-metals) when labels were absent.
    for (std::size_t i = 0; i < n; ++i)
    {
      if (atomicNum[i] != 8uz || adj[i].size() != 3uz) continue;
      bool all3Metals = true;
      for (std::size_t nb : adj[i])
      {
        if (!isMetalZ(atomicNum[nb])) all3Metals = false;
      }
      if (all3Metals)
      {
        symbol[i] = "O_2_z";
      }
    }
  }

  std::vector<bool> isMetal(n, false);
  std::vector<bool> isCarbon(n, false);
  std::vector<bool> isHydrogen(n, false);
  std::vector<bool> isDonor(n, false);
  std::vector<double> rCov(n, 1.20);

  for (std::size_t i = 0; i < n; ++i)
  {
    const std::size_t z = atomicNum[i];
    isMetal[i] = isMetalZ(z);
    isCarbon[i] = (z == 6uz);
    isHydrogen[i] = (z == 1uz);
    isDonor[i] = isDonorElementZ(z);
    if (!isDonor[i] && !isMetal[i])
    {
      for (std::size_t nb : adj[i])
      {
        if (isMetalZ(atomicNum[nb]))
        {
          isDonor[i] = true;
          break;
        }
      }
    }
    if (z > 0uz && z < PredefinedElements::predefinedElements.size() &&
        PredefinedElements::predefinedElements[z]._covalentRadius > 0.1)
    {
      rCov[i] = PredefinedElements::predefinedElements[z]._covalentRadius;
    }
  }

  double maxBondA = 0.0;
  double maxStretchRatio = 0.0;
  std::size_t brokenBonds = 0uz;
  std::map<std::pair<std::size_t, std::size_t>, double> specifiedMetalLigandDist;

  for (const FLBondedRecord& bond : data.bonds)
  {
    if (bond.atomIds.size() < 2uz) continue;
    const std::size_t x = bond.atomIds[0] - 1uz;
    const std::size_t y = bond.atomIds[1] - 1uz;
    if (x >= n || y >= n || x == y) continue;
    double3 bd = sf[y] - sf[x];
    bd.x -= std::rint(bd.x);
    bd.y -= std::rint(bd.y);
    bd.z -= std::rint(bd.z);
    const double len = data.cell.rowMultiply(bd).length();
    maxBondA = std::max(maxBondA, len);
    const double covSum = std::max(0.5, rCov[x] + rCov[y]);
    maxStretchRatio = std::max(maxStretchRatio, len / covSum);
    const double breakThresh = std::max(3.10, 1.60 * covSum);
    if (len > breakThresh)
    {
      ++brokenBonds;
    }
    if ((isMetal[x] && isDonor[y]) || (isMetal[y] && isDonor[x]))
    {
      const std::size_t mIdx = isMetal[x] ? x : y;
      const std::size_t lIdx = isMetal[x] ? y : x;
      specifiedMetalLigandDist[{mIdx, lIdx}] = len;
    }
  }

  auto are12Or13Connected = [&](std::size_t i, std::size_t j) -> bool
  {
    if (adj[i].contains(j)) return true;
    for (std::size_t nb : adj[i])
    {
      if (adj[nb].contains(j)) return true;
    }
    return false;
  };

  constexpr double kBinSearchRadiusA = 3.25;
  const double3 widths = data.cell.perpendicularHeights();
  const int bxCount = std::max(1, static_cast<int>(std::floor(widths.x / kBinSearchRadiusA)));
  const int byCount = std::max(1, static_cast<int>(std::floor(widths.y / kBinSearchRadiusA)));
  const int bzCount = std::max(1, static_cast<int>(std::floor(widths.z / kBinSearchRadiusA)));

  std::optional<double> minHAny{};
  double minHeavy = std::numeric_limits<double>::max();
  std::optional<double> minMetalC{};
  std::optional<double> minUnbondedMetalC{};
  std::optional<double> minNonbonded{};
  std::vector<std::size_t> metalCoord(n, 0uz);
  std::set<std::pair<std::size_t, std::size_t>> measuredMetalLigand;

  const bool hasBondedTopology = !data.bonds.empty();

  auto inspectPair = [&](std::size_t i, std::size_t j)
  {
    double3 ds = sf[j] - sf[i];
    ds.x -= std::rint(ds.x);
    ds.y -= std::rint(ds.y);
    ds.z -= std::rint(ds.z);
    const double d = data.cell.rowMultiply(ds).length();
    if (isHydrogen[i] || isHydrogen[j])
    {
      minHAny = minHAny.has_value() ? std::min(*minHAny, d) : d;
    }
    else
    {
      minHeavy = std::min(minHeavy, d);
    }

    const bool directlyBonded = adj[i].contains(j);
    if (!directlyBonded && !are12Or13Connected(i, j))
    {
      minNonbonded = minNonbonded.has_value() ? std::min(*minNonbonded, d) : d;
    }

    if ((isMetal[i] && isCarbon[j]) || (isMetal[j] && isCarbon[i]))
    {
      minMetalC = minMetalC.has_value() ? std::min(*minMetalC, d) : d;
      if (!directlyBonded)
      {
        minUnbondedMetalC = minUnbondedMetalC.has_value() ? std::min(*minUnbondedMetalC, d) : d;
      }
    }

    if ((isMetal[i] && isDonor[j]) || (isMetal[j] && isDonor[i]))
    {
      const std::size_t mIdx = isMetal[i] ? i : j;
      const std::size_t lIdx = isMetal[i] ? j : i;
      const double covSum = rCov[mIdx] + rCov[lIdx];
      const bool isSpec = specifiedMetalLigandDist.contains({mIdx, lIdx});
      const double keepCut = std::clamp(1.36 * covSum, 2.60, 3.25);
      const double gainCut = hasBondedTopology ? std::min(2.40, 1.15 * covSum) : std::clamp(1.25 * covSum, 2.50, 2.90);
      if ((isSpec && d < keepCut) || (!isSpec && d < gainCut))
      {
        metalCoord[mIdx] += 1uz;
        measuredMetalLigand.emplace(mIdx, lIdx);
      }
    }
  };

  if (bxCount >= 3 && byCount >= 3 && bzCount >= 3)
  {
    std::map<std::tuple<int, int, int>, std::vector<std::size_t>> bins;
    for (std::size_t i = 0; i < n; ++i)
    {
      const int ix = std::clamp(static_cast<int>(std::floor(sf[i].x * static_cast<double>(bxCount))), 0, bxCount - 1);
      const int iy = std::clamp(static_cast<int>(std::floor(sf[i].y * static_cast<double>(byCount))), 0, byCount - 1);
      const int iz = std::clamp(static_cast<int>(std::floor(sf[i].z * static_cast<double>(bzCount))), 0, bzCount - 1);
      bins[{ix, iy, iz}].push_back(i);
    }
    for (const auto& [binKey, homeAtoms] : bins)
    {
      const auto [kx, ky, kz] = binKey;
      std::vector<std::size_t> neighbors;
      for (int dx = -1; dx <= 1; ++dx)
      {
        for (int dy = -1; dy <= 1; ++dy)
        {
          for (int dz = -1; dz <= 1; ++dz)
          {
            const std::tuple<int, int, int> nbKey{positiveModulo(kx + dx, bxCount), positiveModulo(ky + dy, byCount),
                                                  positiveModulo(kz + dz, bzCount)};
            if (nbKey > binKey)
            {
              if (const auto it = bins.find(nbKey); it != bins.end())
              {
                neighbors.insert(neighbors.end(), it->second.begin(), it->second.end());
              }
            }
          }
        }
      }
      for (std::size_t p = 0; p < homeAtoms.size(); ++p)
      {
        for (std::size_t q = p + 1; q < homeAtoms.size(); ++q) inspectPair(homeAtoms[p], homeAtoms[q]);
        for (std::size_t nb : neighbors) inspectPair(homeAtoms[p], nb);
      }
    }
  }
  else
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      for (std::size_t j = i + 1; j < n; ++j) inspectPair(i, j);
    }
  }

  std::vector<std::size_t> specifiedCoord(n, 0uz);
  for (const auto& [pairKey, _] : specifiedMetalLigandDist)
  {
    specifiedCoord[pairKey.first] += 1uz;
  }

  std::size_t missingTrimer = 0uz;
  for (std::size_t ox = 0; ox < n; ++ox)
  {
    if (symbol[ox] != "O_2_z") continue;
    const std::set<std::size_t>& trimer = adj[ox];
    if (trimer.size() != 3uz) continue;
    std::set<std::size_t> topoCarbons;
    std::set<std::size_t> intactCarbons;
    bool allTrimerMetalsAreMetals = true;
    for (std::size_t metal : trimer)
    {
      if (!isMetal[metal]) allTrimerMetalsAreMetals = false;
      for (std::size_t oNbr : adj[metal])
      {
        const bool oIntact = measuredMetalLigand.contains({metal, oNbr});
        for (std::size_t ca : adj[oNbr])
        {
          if (isCarbon[ca])
          {
            topoCarbons.insert(ca);
            if (oIntact) intactCarbons.insert(ca);
          }
        }
      }
    }
    if (allTrimerMetalsAreMetals && topoCarbons.size() == 6uz)
    {
      bool oxIntact = true;
      for (std::size_t metal : trimer)
      {
        if (!measuredMetalLigand.contains({metal, ox})) oxIntact = false;
      }
      if (!oxIntact || intactCarbons.size() != 6uz)
      {
        ++missingTrimer;
      }
    }
  }

  FLContactDiagnostics out{};
  for (std::size_t i = 0; i < n; ++i)
  {
    if (!isMetal[i]) continue;
    if (metalCoord[i] != 5uz) ++out.metalCoordinationNotFive;
    if (hasBondedTopology && specifiedCoord[i] > 0uz)
    {
      if (metalCoord[i] != specifiedCoord[i] || metalCoord[i] == 0uz)
      {
        ++out.unusualMetalCoordination;
      }
    }
    else if (!hasBondedTopology)
    {
      if (metalCoord[i] <= 1uz || metalCoord[i] >= 13uz)
      {
        ++out.unusualMetalCoordination;
      }
    }
  }
  out.minHydrogenAnyA = minHAny;
  out.minHeavyHeavyA = (minHeavy == std::numeric_limits<double>::max()) ? 0.0 : minHeavy;
  out.minMetalCarbonA = minMetalC;
  out.minUnbondedMetalCarbonA = minUnbondedMetalC;
  out.minNonbondedA = minNonbonded;
  out.missingTrimerCarboxylate = missingTrimer;
  out.maxBondLengthA = maxBondA;
  out.maxBondStretchRatio = maxStretchRatio;
  out.brokenBonds = brokenBonds;

  for (const auto& [pairKey, _] : specifiedMetalLigandDist)
  {
    if (!measuredMetalLigand.contains(pairKey)) ++out.metalPairsLost;
  }
  for (const auto& pairKey : measuredMetalLigand)
  {
    if (!specifiedMetalLigandDist.contains(pairKey)) ++out.metalPairsGained;
  }

  out.contactFlag =
      ((out.minHydrogenAnyA.has_value() && *out.minHydrogenAnyA < 0.85) ||
       (out.minHeavyHeavyA > 0.0 && out.minHeavyHeavyA < 1.10) ||
       (out.minNonbondedA.has_value() && *out.minNonbondedA < 1.35) ||
       (out.minUnbondedMetalCarbonA.has_value() && *out.minUnbondedMetalCarbonA < 2.20) || out.brokenBonds > 0uz ||
       out.metalPairsLost > 0uz || out.unusualMetalCoordination > 0uz || out.missingTrimerCarboxylate > 0uz);
  return out;
}
}  // namespace FrenkelLadd
