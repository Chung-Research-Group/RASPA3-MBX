#include <gtest/gtest.h>

import std;

import double3;
import double3x3;
import frenkel_ladd_analysis;
import frenkel_ladd_cif;
import frenkel_ladd_cuda;
import frenkel_ladd_driver;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import frenkel_ladd_preparation;
import frenkel_ladd_settings;
import int3;
import json;
import randomnumbers;

namespace
{
std::optional<std::filesystem::path> findReferenceArchiveRoot()
{
  if (const char* envDir = std::getenv("RASPA_FL_REFERENCE_DIR"); envDir != nullptr && *envDir != '\0')
  {
    const std::filesystem::path p(envDir);
    if (std::filesystem::exists(p / "case" / "pair1" / "forward.dat"))
    {
      return p;
    }
  }
  return std::nullopt;
}
}  // namespace

TEST(FrenkelLadd, sha256_matches_standard_vectors)
{
  EXPECT_EQ(FrenkelLadd::sha256HexString(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(FrenkelLadd::sha256HexString("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(FrenkelLadd, constant_difference_nonuniform_grids_and_schedule_symmetry)
{
  using namespace FrenkelLadd;

  // Sec. 13.1: D = +2 on ascending [0, 0.3, 1] with prepended zero-width duplicate (99, 0), and descending [1, 0.8, 0].
  const std::array<SwitchingSample, 4> forward = {SwitchingSample{99.0, 0.0}, SwitchingSample{2.0, 0.0},
                                                  SwitchingSample{2.0, 0.3}, SwitchingSample{2.0, 1.0}};
  const std::array<SwitchingSample, 3> backward = {SwitchingSample{2.0, 1.0}, SwitchingSample{2.0, 0.8},
                                                   SwitchingSample{2.0, 0.0}};

  const SwitchingPathIntegral iFwd = integrateSwitchingSamples(forward, true, 2uz);
  const SwitchingPathIntegral iRev = integrateSwitchingSamples(backward, false, 2uz);
  EXPECT_TRUE(iFwd.hadLeadingDuplicateLambda);
  EXPECT_NEAR(iFwd.integralKcalMol, 2.0, 1.0e-14);
  EXPECT_NEAR(iRev.integralKcalMol, -2.0, 1.0e-14);
  EXPECT_NEAR(0.5 * (iFwd.integralKcalMol - iRev.integralKcalMol), 2.0, 1.0e-14);
  EXPECT_NEAR(-0.5 * (iFwd.integralKcalMol + iRev.integralKcalMol), 0.0, 1.0e-14);

  const std::array<SwitchingSample, 3> piecewise = {SwitchingSample{3.0, 0.0}, SwitchingSample{1.0, 0.25},
                                                    SwitchingSample{0.0, 1.0}};
  EXPECT_NEAR(integrateSwitchingSamples(piecewise, true).integralKcalMol, 0.875, 1.0e-15);

  for (double t : {0.0, 0.125, 0.5, 0.8, 1.0})
  {
    EXPECT_NEAR(switchingSchedule(t) + switchingSchedule(1.0 - t), 1.0, 1.0e-13);
  }
  EXPECT_DOUBLE_EQ(lambdaAtStep(0uz, 30000uz, 400000uz), 0.0);
  EXPECT_DOUBLE_EQ(lambdaAtStep(30000uz, 30000uz, 400000uz), 0.0);
  EXPECT_NEAR(lambdaAtStep(230000uz, 30000uz, 400000uz), 0.5, 1.0e-14);
  EXPECT_DOUBLE_EQ(lambdaAtStep(430000uz, 30000uz, 400000uz), 1.0);
  EXPECT_DOUBLE_EQ(lambdaAtStep(460000uz, 30000uz, 400000uz), 1.0);
  EXPECT_NEAR(lambdaAtStep(660000uz, 30000uz, 400000uz), 0.5, 1.0e-14);
  EXPECT_DOUBLE_EQ(lambdaAtStep(860000uz, 30000uz, 400000uz), 0.0);
}

TEST(FrenkelLadd, rejects_invalid_switching_and_reference_inputs)
{
  using namespace FrenkelLadd;

  // Non-monotonic forward lambda
  EXPECT_THROW((void)integrateSwitchingSamples(std::array{SwitchingSample{1.0, 0.0}, SwitchingSample{1.0, 0.8},
                                                          SwitchingSample{1.0, 0.6}, SwitchingSample{1.0, 1.0}},
                                               true),
               std::invalid_argument);

  // Wrong direction for reverse path (ascending instead of descending)
  EXPECT_THROW((void)integrateSwitchingSamples(
                   std::array{SwitchingSample{1.0, 0.0}, SwitchingSample{1.0, 0.5}, SwitchingSample{1.0, 1.0}}, false),
               std::invalid_argument);

  // Wrong sample count without leading zero-width duplicate
  EXPECT_THROW((void)integrateSwitchingSamples(std::array{SwitchingSample{1.0, 0.0}, SwitchingSample{1.0, 0.1},
                                                          SwitchingSample{1.0, 0.2}, SwitchingSample{1.0, 1.0}},
                                               true, 2uz),
               std::invalid_argument);

  // Incomplete upper endpoint
  EXPECT_THROW((void)integrateSwitchingSamples(
                   std::array{SwitchingSample{1.0, 0.0}, SwitchingSample{1.0, 0.5}, SwitchingSample{1.0, 0.9}}, true),
               std::invalid_argument);

  // NaN integrand (must still fail under -ffast-math via volatile bit inspection)
  const double quietNan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(
      (void)integrateSwitchingSamples(
          std::array{SwitchingSample{1.0, 0.0}, SwitchingSample{quietNan, 0.5}, SwitchingSample{1.0, 1.0}}, true),
      std::invalid_argument);

  // Malformed stream with 3 columns or missing step in timestamped stream
  {
    std::istringstream badCols("1.0 0.0\n2.0 0.5 9.0\n3.0 1.0\n");
    EXPECT_THROW((void)integrateSwitchingStream(badCols, true), std::invalid_argument);
  }
  {
    std::istringstream missingStep("10 1.0 0.0\n12 1.0 0.5\n13 1.0 1.0\n");
    EXPECT_THROW((void)integrateTimestampedSwitchingStream(missingStep, true, 10uz, 2uz), std::invalid_argument);
  }

  // Invalid nrep = 0 and duplicate atom types
  const std::array<EinsteinTypeEntry, 1> singleType = {EinsteinTypeEntry{1uz, 1uz, 12.0, 20.0, 0.05}};
  EXPECT_THROW((void)computeEinsteinReference(singleType, 100.0, 300.0, 0uz), std::invalid_argument);

  const std::array<EinsteinTypeEntry, 2> dupTypes = {EinsteinTypeEntry{1uz, 1uz, 12.0, 20.0, 0.05},
                                                     EinsteinTypeEntry{1uz, 1uz, 12.0, 20.0, 0.05}};
  EXPECT_THROW((void)computeEinsteinReference(dupTypes, 100.0, 300.0, 1uz), std::invalid_argument);

  // Negative or zero MSD rejected by springFromMSD
  EXPECT_THROW((void)springFromMSD(0.0, 300.0), std::invalid_argument);
  EXPECT_THROW((void)springFromMSD(-0.01, 300.0), std::invalid_argument);

  // Zero kinetic energy rejected by global CSVR (Sec. 8.1)
  FLState zeroVelState{};
  zeroVelState.cell = FLCell(double3(0.0, 0.0, 0.0), 10.0, 10.0, 10.0);
  zeroVelState.atoms = {FLAtomRecord{1uz, 1uz, 1uz, 0.0, double3(1.0, 1.0, 1.0)},
                        FLAtomRecord{2uz, 1uz, 1uz, 0.0, double3(3.0, 1.0, 1.0)}};
  zeroVelState.massesBySlot = {12.0, 16.0};
  zeroVelState.totalMassU = 28.0;
  zeroVelState.idToSlot = {0uz, 0uz, 1uz};
  RandomNumber rng(42uz);
  EXPECT_THROW((void)applyGlobalCSVR(zeroVelState, 300.0, 100.0, 1.0, rng), std::runtime_error);
}

TEST(FrenkelLadd, three_atom_unequal_mass_projection_and_endpoint_forces)
{
  using namespace FrenkelLadd;

  // Sec. 13.2 exact 3-atom test: m = [2, 3, 5], k = [10, 20, 30], lambda = 0.4.
  FLState state{};
  state.cell = FLCell(double3(0.0, 0.0, 0.0), 20.0, 20.0, 20.0);
  const std::array<double3, 3> x0 = {double3(5.0, 5.0, 5.0), double3(8.0, 5.0, 5.0), double3(11.0, 5.0, 5.0)};
  const std::array<double3, 3> u = {double3(0.2, 0.0, 0.0), double3(-0.1, 0.1, 0.0), double3(-0.02, -0.06, 0.0)};
  const std::array<double, 3> masses = {2.0, 3.0, 5.0};

  // Verify sum(m_i * u_i) == (0, 0, 0).
  const double3 muSum = masses[0] * u[0] + masses[1] * u[1] + masses[2] * u[2];
  EXPECT_NEAR(muSum.length(), 0.0, 1.0e-15);

  FLEinsteinAnchor anchor{};
  anchor.nrep = 1uz;
  anchor.referenceVolumeA3 = 8000.0;
  anchor.typeTable = {EinsteinTypeEntry{1uz, 1uz, 2.0, 10.0, 0.1}, EinsteinTypeEntry{2uz, 1uz, 3.0, 20.0, 0.1},
                      EinsteinTypeEntry{3uz, 1uz, 5.0, 30.0, 0.1}};
  anchor.springByType = {0.0, 10.0, 20.0, 30.0};
  anchor.x0UnwrappedById = {double3(0.0, 0.0, 0.0), x0[0], x0[1], x0[2]};

  state.atoms = {FLAtomRecord{1uz, 1uz, 1uz, 0.0, x0[0] + u[0], int3(0, 0, 0)},
                 FLAtomRecord{2uz, 2uz, 2uz, 0.0, x0[1] + u[1], int3(0, 0, 0)},
                 FLAtomRecord{3uz, 2uz, 3uz, 0.0, x0[2] + u[2], int3(0, 0, 0)}};
  state.massesBySlot = {masses[0], masses[1], masses[2]};
  state.totalMassU = 10.0;
  state.idToSlot = {0uz, 0uz, 1uz, 2uz};

  const FLEinsteinEvaluation ec = evaluateEinsteinCrystal(state, anchor);
  EXPECT_NEAR(ec.totalEnergyKcalMol, 0.46, 1.0e-14);

  const std::array<double3, 3> fReal = {double3(1.0, 2.0, -1.0), double3(-1.0, 1.0, 2.0), double3(0.0, -3.0, -1.0)};
  const FLMixedForceResult mixed = computeMixedAndProjectedForces(state, 12.5, fReal, ec, 0.4);
  EXPECT_NEAR(mixed.dEnergyKcalMol, 12.5 - 0.46, 1.0e-14);
  EXPECT_NEAR((mixed.netForceBeforeProjection - double3(0.24, -0.08, 0.0)).length(), 0.0, 1.0e-14);
  EXPECT_NEAR(mixed.netForceAfterProjection.length(), 0.0, 1.0e-14);

  const std::array<double3, 3> expectedUsed = {double3(-0.248, 1.216, -0.6), double3(0.128, -0.176, 1.2),
                                               double3(0.120, -1.040, -0.6)};
  for (std::size_t i = 0; i < 3; ++i)
  {
    EXPECT_NEAR((mixed.projectedForcesBySlot[i] - expectedUsed[i]).length(), 0.0, 1.0e-14);
  }

  // Verify work along any COM-preserving displacement delta_r (sum m_i delta_r_i = 0) equals unprojected G . delta_r.
  const std::array<double3, 3> deltaR = {double3(0.03, -0.015, 0.01), double3(-0.01, 0.02, -0.02),
                                         double3(-0.006, -0.006, 0.008)};
  const double3 comShift = masses[0] * deltaR[0] + masses[1] * deltaR[1] + masses[2] * deltaR[2];
  ASSERT_NEAR(comShift.length(), 0.0, 1.0e-15);
  double workUnprojected = 0.0;
  double workProjected = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
  {
    workUnprojected += double3::dot(mixed.mixedForcesBeforeProjection[i], deltaR[i]);
    workProjected += double3::dot(mixed.projectedForcesBySlot[i], deltaR[i]);
  }
  EXPECT_NEAR(workProjected, workUnprojected, 1.0e-15);

  // Verify interpenetrated subnetworks (mol=1 vs mol=2) do NOT have separate per-subnetwork COM projection:
  // net force on subnetwork 1 (atom 1) is non-zero while global net force is zero.
  EXPECT_GT(mixed.projectedForcesBySlot[0].length(), 1.0);

  // Verify lambda = 0 (pure physical force projected) and lambda = 1 (pure spring force projected, zero F_real
  // leakage).
  const FLMixedForceResult atZero = computeMixedAndProjectedForces(state, 12.5, fReal, ec, 0.0);
  for (std::size_t i = 0; i < 3; ++i)
  {
    // Since sum(fReal) == (0, 0, 0), projected force at lambda = 0 equals fReal identically.
    EXPECT_NEAR((atZero.projectedForcesBySlot[i] - fReal[i]).length(), 0.0, 1.0e-15);
  }
  const std::array<double3, 3> hugeReal = {double3(999.0, -777.0, 555.0), double3(-444.0, 333.0, -222.0),
                                           double3(-555.0, 444.0, -333.0)};
  const FLMixedForceResult atOneA = computeMixedAndProjectedForces(state, 12.5, fReal, ec, 1.0);
  const FLMixedForceResult atOneB = computeMixedAndProjectedForces(state, 9999.0, hugeReal, ec, 1.0);
  for (std::size_t i = 0; i < 3; ++i)
  {
    // At lambda = 1, changing F_real has zero effect on F_used, while D still reflects unscaled U_real - U_EC.
    EXPECT_NEAR((atOneA.projectedForcesBySlot[i] - atOneB.projectedForcesBySlot[i]).length(), 0.0, 1.0e-15);
  }
  EXPECT_NEAR(atOneB.dEnergyKcalMol, 9999.0 - 0.46, 1.0e-12);
}

TEST(FrenkelLadd, two_atom_harmonic_exact_quadrature_spring_invariance_and_live_md)
{
  using namespace FrenkelLadd;

  // Sec. 13.3: m = (2, 5), k = (13, 33), h = 16, T = 300 K, V = 125 A^3, nrep = 1.
  const double m1 = 2.0;
  const double m2 = 5.0;
  const double k1 = 13.0;
  const double k2 = 33.0;
  const double h = 16.0;
  const double tempK = 300.0;
  const double g = (k1 * m2 * m2 + k2 * m1 * m1) / ((m1 + m2) * (m1 + m2));
  const double exactWork = 1.5 * Constants::SI::R_kcal * tempK * std::log(h / g);
  EXPECT_NEAR(exactWork, 0.48264528120883654, 1.0e-14);

  std::vector<SwitchingSample> fwdGrid;
  std::vector<SwitchingSample> revGrid;
  fwdGrid.reserve(16385);
  revGrid.reserve(16385);
  auto meanD = [&](double lam) -> double
  { return (1.5 * Constants::SI::R_kcal * tempK * (h - g)) / ((1.0 - lam) * h + lam * g); };
  for (std::size_t i = 0; i <= 16384; ++i)
  {
    const double lam = switchingSchedule(static_cast<double>(i) / 16384.0);
    fwdGrid.push_back(SwitchingSample{meanD(lam), lam});
  }
  for (std::size_t i = 0; i <= 16384; ++i)
  {
    const double lam = switchingSchedule(1.0 - static_cast<double>(i) / 16384.0);
    revGrid.push_back(SwitchingSample{meanD(lam), lam});
  }
  const double numericWork = 0.5 * (integrateSwitchingSamples(fwdGrid, true).integralKcalMol -
                                    integrateSwitchingSamples(revGrid, false).integralKcalMol);
  EXPECT_NEAR(numericWork, 0.48264528153291175, 1.0e-13);
  EXPECT_NEAR(numericWork, exactWork, 1.0e-8);

  // Auxiliary spring invariance: F_EC + F_COM + W_exact is independent of (k1, k2).
  auto invariantF = [&](double ka, double kb) -> double
  {
    const std::array<EinsteinTypeEntry, 2> table = {EinsteinTypeEntry{1uz, 1uz, m1, ka, 0.1},
                                                    EinsteinTypeEntry{2uz, 1uz, m2, kb, 0.2}};
    const EinsteinReferenceResult ref = computeEinsteinReference(table, 125.0, tempK, 1uz);
    const double gCurv = (ka * m2 * m2 + kb * m1 * m1) / ((m1 + m2) * (m1 + m2));
    return ref.fECTotalKcalMol + ref.fCOMTotalKcalMol + 1.5 * Constants::SI::R_kcal * tempK * std::log(h / gCurv);
  };
  const double fA = invariantF(13.0, 33.0);
  const double fB = invariantF(8.0, 140.0);
  EXPECT_NEAR(fA, -3.610795313973428, 1.0e-12);
  EXPECT_NEAR(fA, fB, 1.0e-12);

  // Live fixed-cell switching MD on the 2-atom 3D harmonic oscillator (equilibrium r0 = (2, 0, 0) A).
  FLState state{};
  state.cell = FLCell(double3(0.0, 0.0, 0.0), 5.0, 5.0, 5.0);
  state.atoms = {FLAtomRecord{1uz, 1uz, 1uz, 0.0, double3(1.5, 2.5, 2.5), int3(0, 0, 0)},
                 FLAtomRecord{2uz, 1uz, 2uz, 0.0, double3(3.5, 2.5, 2.5), int3(0, 0, 0)}};
  state.massesBySlot = {m1, m2};
  state.totalMassU = m1 + m2;
  state.idToSlot = {0uz, 0uz, 1uz};

  const std::array<EinsteinTypeEntry, 2> types = {EinsteinTypeEntry{1uz, 1uz, m1, k1, 0.1},
                                                  EinsteinTypeEntry{2uz, 1uz, m2, k2, 0.2}};
  const FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(state, types, 1uz, 125.0);
  const double3 r0Vec = state.unwrappedPositionById(2uz) - state.unwrappedPositionById(1uz);

  const FLPotentialCallback harmonicBond = [&](const FLState& st) -> std::pair<double, std::vector<double3>>
  {
    const std::size_t s1 = st.slotForAtomId(1uz);
    const std::size_t s2 = st.slotForAtomId(2uz);
    const double3 dr = (st.unwrappedPositionBySlot(s2) - st.unwrappedPositionBySlot(s1)) - r0Vec;
    const double energy = 0.5 * h * dr.length_squared();
    std::vector<double3> forces(2);
    forces[s1] = h * dr;
    forces[s2] = -h * dr;
    return {energy, std::move(forces)};
  };

  FLSwitchingSettings mdSettings{};
  mdSettings.temperatureK = tempK;
  mdSettings.dtFs = 1.0;
  mdSettings.tauThermostatFs = 25.0;
  mdSettings.endpointEquilibrationSteps = 2000uz;
  mdSettings.switchStepsEach = 15000uz;
  mdSettings.seed = 20261229ull;
  mdSettings.runPostSwitchQuench = false;

  const FLSwitchingRunOutput mdOut = runFixedCellSwitchingCustomPotential(state, harmonicBond, anchor, mdSettings);
  EXPECT_TRUE(mdOut.comCheck.passCOM);
  EXPECT_LT(mdOut.comCheck.maxEveryStepCOMDriftA, 1.0e-12);
  EXPECT_LT(mdOut.comCheck.maxResidualForceNormKcalMolA, 1.0e-13);
  EXPECT_FALSE(mdOut.analysis.validatedF);
  // Note: MD uses R_MD = 0.0019872067 while SI uses R_SI = 0.00198720425864; stochastic finite-time W agrees within
  // ~0.04 kcal/mol.
  EXPECT_NEAR(mdOut.analysis.wRealMinusECTotalKcalMol, exactWork, 0.06);
  std::cout << std::format(
      "[FL_BENCHMARK][2atom] exactWork={:.17g} gridWork={:.17g} fA={:.17g} fB={:.17g} mdW={:.17g} mdQ={:.17g} "
      "mdMaxCOM={:.17g} mdMaxNetF={:.17g}\n",
      exactWork, numericWork, fA, fB, mdOut.analysis.wRealMinusECTotalKcalMol, mdOut.analysis.qSignedTotalKcalMol,
      mdOut.comCheck.maxEveryStepCOMDriftA, mdOut.comCheck.maxResidualForceNormKcalMolA);
}

TEST(FrenkelLadd, triclinic_pbc_crossing_and_atom_slot_permutation_invariance)
{
  using namespace FrenkelLadd;

  // Sec. 2.2 unwrapped displacement check across multiple periodic crossings in a skewed triclinic cell.
  const FLCell triclinic(double3(0.0, 0.0, 0.0), 10.0, 11.0, 12.0, 1.5, -0.8, 0.6);
  const double3 x0 = triclinic.toCartesian(double3(0.99, 0.98, 0.01));
  double3 pos = x0;
  int3 img(0, 0, 0);

  // Move +0.2 A along x -> crosses tilted +x face once (sx: 0.99 -> 1.01, ix = 1), unwrapped displacement remains
  // (+0.2, 0, 0).
  pos.x += 0.2;
  triclinic.wrapPositionAndUpdateImage(pos, img);
  EXPECT_EQ(img.x, 1);
  EXPECT_NEAR((triclinic.unwrapPosition(pos, img) - x0 - double3(0.2, 0.0, 0.0)).length(), 0.0, 1.0e-13);

  // Cross simultaneously in +x, +y, and -z -> coupled xy/xz/yz tilt shifts wrap all 3 axes while unwrapped u stays
  // exact!
  pos += double3(10.5, 0.5, -0.3);
  triclinic.wrapPositionAndUpdateImage(pos, img);
  EXPECT_EQ(img.x, 2);
  EXPECT_EQ(img.y, 1);
  EXPECT_EQ(img.z, -1);
  const double3 expectedDisp(10.7, 0.5, -0.3);
  EXPECT_NEAR((triclinic.unwrapPosition(pos, img) - x0 - expectedDisp).length(), 0.0, 1.0e-13);

  // Verify storage-slot permutation invariance of multi-step switching MD across PBC boundaries.
  auto makeBoundaryState = [&](bool reverseSlotOrder) -> FLState
  {
    FLState st{};
    st.cell = triclinic;
    FLAtomRecord a1{1uz, 1uz, 1uz, 0.0, double3(0.02, 0.03, 0.04), int3(0, 0, 0)};
    FLAtomRecord a2{2uz, 1uz, 2uz, 0.0, double3(9.97, 10.96, 11.95), int3(-1, -1, -1)};
    FLAtomRecord a3{3uz, 2uz, 1uz, 0.0, double3(0.05, 5.50, 6.00), int3(0, 0, 0)};
    if (reverseSlotOrder)
    {
      st.atoms = {a3, a2, a1};
      st.massesBySlot = {12.0, 28.0, 12.0};
      st.idToSlot = {0uz, 2uz, 1uz, 0uz};
    }
    else
    {
      st.atoms = {a1, a2, a3};
      st.massesBySlot = {12.0, 28.0, 12.0};
      st.idToSlot = {0uz, 0uz, 1uz, 2uz};
    }
    st.totalMassU = 52.0;
    return st;
  };

  FLState stNormal = makeBoundaryState(false);
  FLState stPermuted = makeBoundaryState(true);
  const std::array<EinsteinTypeEntry, 2> types = {EinsteinTypeEntry{1uz, 2uz, 12.0, 15.0, 0.1},
                                                  EinsteinTypeEntry{2uz, 1uz, 28.0, 25.0, 0.08}};
  const FLEinsteinAnchor anchorA = FLEinsteinAnchor::fromStateAndTypeTable(stNormal, types, 1uz, triclinic.volume());
  const FLEinsteinAnchor anchorB = FLEinsteinAnchor::fromStateAndTypeTable(stPermuted, types, 1uz, triclinic.volume());

  auto tetherPotential = [](const FLState& st) -> std::pair<double, std::vector<double3>>
  {
    const std::size_t s1 = st.slotForAtomId(1uz);
    const std::size_t s2 = st.slotForAtomId(2uz);
    const std::size_t s3 = st.slotForAtomId(3uz);
    const double3 r12 = st.unwrappedPositionBySlot(s2) - st.unwrappedPositionBySlot(s1);
    const double3 r13 = st.unwrappedPositionBySlot(s3) - st.unwrappedPositionBySlot(s1);
    const double e = 10.0 * r12.length_squared() + 6.0 * r13.length_squared();
    std::vector<double3> f(3, double3(0.0, 0.0, 0.0));
    f[s1] = 20.0 * r12 + 12.0 * r13;
    f[s2] = -20.0 * r12;
    f[s3] = -12.0 * r13;
    return {e, std::move(f)};
  };

  FLSwitchingSettings cfg{};
  cfg.temperatureK = 600.0;  // large thermal motion to force repeated PBC boundary crossings
  cfg.dtFs = 1.0;
  cfg.tauThermostatFs = 20.0;
  cfg.endpointEquilibrationSteps = 50uz;
  cfg.switchStepsEach = 100uz;
  cfg.seed = 77777ull;
  cfg.runPostSwitchQuench = false;

  const FLSwitchingRunOutput outA = runFixedCellSwitchingCustomPotential(stNormal, tetherPotential, anchorA, cfg);
  const FLSwitchingRunOutput outB = runFixedCellSwitchingCustomPotential(stPermuted, tetherPotential, anchorB, cfg);

  EXPECT_NEAR(outA.analysis.fCorrectedKJMolAtom, outB.analysis.fCorrectedKJMolAtom, 1.0e-13);
  EXPECT_LT(outA.comCheck.maxEveryStepCOMDriftA, 1.0e-12);
  for (std::size_t id = 1; id <= 3; ++id)
  {
    EXPECT_NEAR((stNormal.unwrappedPositionById(id) - stPermuted.unwrappedPositionById(id)).length(), 0.0, 1.0e-13);
  }
}

TEST(FrenkelLadd, multi_pair_summary_and_failure_recording)
{
  using namespace FrenkelLadd;

  PairAnalysisResult p1{};
  p1.fCorrectedKJMolAtom = 24.80;
  const MultiPairSummary single = summarizeIndependentPairs(std::span(&p1, 1));
  EXPECT_EQ(single.pairCount, 1uz);
  EXPECT_FALSE(single.standardErrorKJMolAtom.has_value());
  EXPECT_FALSE(single.validatedF);

  PairAnalysisResult p2 = p1;
  PairAnalysisResult p3 = p1;
  p2.fCorrectedKJMolAtom = 24.83;
  p3.fCorrectedKJMolAtom = 24.86;
  const std::array<PairAnalysisResult, 3> trio = {p1, p2, p3};
  const MultiPairSummary multi = summarizeIndependentPairs(trio);
  EXPECT_NEAR(multi.meanFCorrectedKJMolAtom, 24.83, 1.0e-14);
  ASSERT_TRUE(multi.standardErrorKJMolAtom.has_value());
  EXPECT_NEAR(*multi.standardErrorKJMolAtom, 0.03 / std::sqrt(3.0), 1.0e-14);
  EXPECT_FALSE(multi.validatedF);

  // Verify failure.json is written with step/direction/seed on mid-trajectory error.
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "raspa3_fl_failure_record_test";
  std::filesystem::remove_all(tmpDir);

  FLState st{};
  st.cell = FLCell(double3(0.0, 0.0, 0.0), 10.0, 10.0, 10.0);
  st.atoms = {FLAtomRecord{1uz, 1uz, 1uz, 0.0, double3(2.0, 2.0, 2.0)},
              FLAtomRecord{2uz, 1uz, 1uz, 0.0, double3(4.0, 2.0, 2.0)}};
  st.massesBySlot = {12.0, 12.0};
  st.totalMassU = 24.0;
  st.idToSlot = {0uz, 0uz, 1uz};
  const std::array<EinsteinTypeEntry, 1> types = {EinsteinTypeEntry{1uz, 2uz, 12.0, 20.0, 0.05}};
  const FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(st, types, 1uz, 1000.0);

  std::size_t calls = 0;
  const FLPotentialCallback failingCb = [&](const FLState&) -> std::pair<double, std::vector<double3>>
  {
    ++calls;
    if (calls == 5)
    {
      throw std::runtime_error("synthetic mid-switching force failure");
    }
    return {0.0, {double3(0.0, 0.0, 0.0), double3(0.0, 0.0, 0.0)}};
  };

  FLSwitchingSettings cfg{};
  cfg.endpointEquilibrationSteps = 2uz;
  cfg.switchStepsEach = 10uz;
  cfg.seed = 12345ull;
  EXPECT_THROW((void)runFixedCellSwitchingCustomPotential(st, failingCb, anchor, cfg, tmpDir), std::runtime_error);
  ASSERT_TRUE(std::filesystem::exists(tmpDir / "failure.json"));
  {
    std::ifstream in(tmpDir / "failure.json");
    const nlohmann::json fj = nlohmann::json::parse(in);
    EXPECT_EQ(fj.at("status").get<std::string>(), "failed");
    EXPECT_EQ(fj.at("last_completed_step").get<std::size_t>(), 4uz);
    EXPECT_EQ(fj.at("direction").get<std::string>(), "forward_switching");
    EXPECT_EQ(fj.at("seed").get<std::uint64_t>(), 12345ull);
  }
  std::filesystem::remove_all(tmpDir);
}

TEST(FrenkelLadd, r2p_reference_pair1_replay_and_static_960_oracle)
{
  using namespace FrenkelLadd;

  const auto rootOpt = findReferenceArchiveRoot();
  if (!rootOpt.has_value())
  {
    GTEST_SKIP() << "Set RASPA_FL_REFERENCE_DIR to run full R2-P TiCo2_3c-1_sit archive verification";
  }
  const std::filesystem::path root = *rootOpt;

  // 1. Provenance SHA-256 verification.
  {
    std::ifstream provStream(root / "case" / "provenance.json");
    const nlohmann::json prov = nlohmann::json::parse(provStream);
    for (const auto& [relPath, expectedSha] : prov.at("source_sha256").items())
    {
      EXPECT_EQ(sha256HexFile(root / "case" / relPath), expectedSha.get<std::string>()) << relPath;
    }
  }

  // 2. Item 2: Re-integrate 400,002-row forward.dat & backward.dat directly without substituting numerical.json.
  const std::filesystem::path pair1Dir = root / "case" / "pair1";
  const PairAnalysisResult replay = analyzePairDirectory(pair1Dir, true);

  std::ifstream numStream(pair1Dir / "numerical.json");
  const nlohmann::json expectedNum = nlohmann::json::parse(numStream);

  EXPECT_EQ(replay.totalAtoms, 7680uz);
  EXPECT_EQ(replay.nrep, 8uz);
  EXPECT_EQ(replay.switchSamplesForward, 400002uz);
  EXPECT_EQ(replay.switchSamplesReverse, 400002uz);
  EXPECT_FALSE(replay.validatedF);
  EXPECT_NEAR(replay.totalMassU, 114425.43936, 1.0e-9);
  EXPECT_NEAR(replay.volumeA3, 179103.678735024, 1.0e-9);
  EXPECT_NEAR(replay.massWeightedComplianceA2MolPerKcal, 2.853541435454374e-06, 1.0e-18);

  EXPECT_NEAR(replay.fECTotalKcalMol, expectedNum.at("F_EC_total_kcal_mol").get<double>(), 1.0e-11);
  EXPECT_NEAR(replay.fCOMTotalKcalMol, expectedNum.at("F_COM_total_kcal_mol").get<double>(), 1.0e-12);
  EXPECT_NEAR(replay.iForwardTotalKcalMol, expectedNum.at("I_forward_total_kcal_mol").get<double>(), 1.0e-10);
  EXPECT_NEAR(replay.iReverseTotalKcalMol, expectedNum.at("I_reverse_total_kcal_mol").get<double>(), 1.0e-10);
  EXPECT_NEAR(replay.wRealMinusECTotalKcalMol, expectedNum.at("W_real_minus_EC_total_kcal_mol").get<double>(), 1.0e-10);
  EXPECT_NEAR(replay.qSignedTotalKcalMol, expectedNum.at("Q_signed_total_kcal_mol").get<double>(), 1.0e-10);
  EXPECT_NEAR(replay.fRawKJMolAtom, expectedNum.at("F_raw_kJ_mol_atom").get<double>(), 1.0e-13);
  EXPECT_NEAR(replay.fCOMKJMolAtom, expectedNum.at("F_COM_kJ_mol_atom").get<double>(), 1.0e-15);
  EXPECT_NEAR(replay.fCorrectedKJMolAtom, 24.829573083050338, 1.0e-13);
  EXPECT_NEAR(replay.absDissipationKJMolAtom, expectedNum.at("abs_dissipation_kJ_mol_atom").get<double>(), 1.0e-14);

  ASSERT_TRUE(replay.lambda1Endpoint.has_value());
  {
    std::ifstream epStream(pair1Dir / "einstein_endpoint.json");
    const nlohmann::json epExpected = nlohmann::json::parse(epStream);
    EXPECT_EQ(replay.lambda1Endpoint->sampleCount, epExpected.at("samples").get<std::size_t>());
    EXPECT_NEAR(replay.lambda1Endpoint->totalRatio, epExpected.at("total_ratio").get<double>(), 1.0e-11);
    for (std::size_t k = 0; k < replay.lambda1Endpoint->byTypeRatio.size(); ++k)
    {
      EXPECT_NEAR(replay.lambda1Endpoint->byTypeRatio[k], epExpected.at("by_type_ratio")[k].get<double>(), 1.0e-11);
    }
  }
  ASSERT_TRUE(replay.nptMeanPEKJMolAtom.has_value());
  {
    std::ifstream tbStream(pair1Dir / "thermal_blocks.json");
    const nlohmann::json tbExpected = nlohmann::json::parse(tbStream);
    EXPECT_NEAR(*replay.nptMeanPEKJMolAtom, tbExpected.at("mean_PE_kJ_mol_atom").get<double>(), 1.0e-12);
  }

  // 3. Item 3: 960-atom single-point energy components, all 2,880 forces, 6 pressure components, FD, and ID relabeling.
  const std::filesystem::path staticDir = root / "case" / "static";
  const FLLammpsDataFile startData = readLammpsDataFile(staticDir / "start.data");
  const FLForceFieldParameters ffParams =
      readLammpsForceFieldFiles(staticDir / "forcefield.styles.in", staticDir / "forcefield.coefficients.in");

  FLForceFieldEvaluator evaluator(startData, ffParams, 0.0);
  const FLState state = FLForceFieldEvaluator::makeInitialState(startData, ffParams);
  const FLEvaluationResult eval = evaluator.evaluate(state);

  std::ifstream winStream(staticDir / "windows_run0.json");
  const nlohmann::json winRef = nlohmann::json::parse(winStream);

  EXPECT_NEAR(eval.energy.ebond, winRef.at("ebond").get<double>(), 1.0e-10);
  EXPECT_NEAR(eval.energy.eangle, winRef.at("eangle").get<double>(), 1.0e-9);
  EXPECT_NEAR(eval.energy.edihed, winRef.at("edihed").get<double>(), 1.0e-10);
  EXPECT_NEAR(eval.energy.eimp, winRef.at("eimp").get<double>(), 1.0e-11);
  EXPECT_NEAR(eval.energy.evdwl, winRef.at("evdwl").get<double>(), 1.0e-10);
  EXPECT_DOUBLE_EQ(eval.energy.etail, 0.0);

  std::array<double, 9> cpuDat{};
  {
    std::ifstream cpuStream(staticDir / "cpu.dat");
    for (double& v : cpuDat) cpuStream >> v;
  }
  const double dEKJMolAtom =
      (std::abs(eval.energy.pe - cpuDat[0]) * Constants::SI::kcalToKJ) / static_cast<double>(state.atoms.size());
  EXPECT_LT(dEKJMolAtom, 1.0e-12);
  EXPECT_NEAR(state.cell.volume(), cpuDat[1], 1.0e-10);

  double maxPressDiffAtm = 0.0;
  for (std::size_t k = 0; k < 6; ++k)
  {
    maxPressDiffAtm = std::max(maxPressDiffAtm, std::abs(eval.pressureAtm[k] - cpuDat[2 + k]));
  }
  EXPECT_LT(maxPressDiffAtm, 1.0e-9);

  const FLDumpFrame cpuDump = readLammpsDumpFrame(staticDir / "cpu.dump");
  ASSERT_TRUE(cpuDump.hasForces);
  double maxForceCompDiff = 0.0;
  for (std::size_t k = 0; k < cpuDump.ids.size(); ++k)
  {
    const std::size_t slot = state.slotForAtomId(cpuDump.ids[k]);
    const double3 diff = eval.forcesBySlot[slot] - cpuDump.forces[k];
    maxForceCompDiff = std::max({maxForceCompDiff, std::abs(diff.x), std::abs(diff.y), std::abs(diff.z)});
  }
  EXPECT_LT(maxForceCompDiff, 1.0e-10);

  // Verify 4-thread parallel evaluation matches 1-thread evaluation across energy, all 2,880 forces, and 6 pressures.
  {
    FLForceFieldEvaluator mtEval(startData, ffParams, 2.0, 4uz);
    const FLEvaluationResult mtRes = mtEval.evaluate(state, true);
    EXPECT_NEAR(mtRes.energy.pe, eval.energy.pe, 1.0e-11);
    double maxMtForceDiff = 0.0;
    for (std::size_t s = 0; s < state.atoms.size(); ++s)
    {
      const double3 d = mtRes.forcesBySlot[s] - eval.forcesBySlot[s];
      maxMtForceDiff = std::max({maxMtForceDiff, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
    }
    EXPECT_LT(maxMtForceDiff, 1.0e-12);
    for (std::size_t k = 0; k < 6; ++k)
    {
      EXPECT_NEAR(mtRes.pressureAtm[k], eval.pressureAtm[k], 1.0e-9);
    }
  }

  // Central finite difference on atom ID 1 x-coordinate (+/- 1e-5 A).
  {
    const double hStep = 1.0e-5;
    FLState stPlus = state;
    FLState stMinus = state;
    stPlus.atoms[stPlus.slotForAtomId(1uz)].position.x += hStep;
    stMinus.atoms[stMinus.slotForAtomId(1uz)].position.x -= hStep;
    FLForceFieldEvaluator fdEval(startData, ffParams, 0.0);
    const double pePlus = fdEval.evaluate(stPlus).energy.pe;
    fdEval.invalidateNeighborList();
    const double peMinus = fdEval.evaluate(stMinus).energy.pe;
    const double fdForce1X = -(pePlus - peMinus) / (2.0 * hStep);
    EXPECT_NEAR(eval.forcesBySlot[state.slotForAtomId(1uz)].x, fdForce1X, 1.0e-7);
    std::cout << std::format(
        "[FL_BENCHMARK][static960] pe={:.17g} cpuPe={:.17g} dE_kJ_mol_atom={:.17g} vol={:.17g} maxPressDiffAtm={:.17g} "
        "maxForceDiff={:.17g} f1xAnalytic={:.17g} f1xFD={:.17g} fdDiff={:.17g}\n",
        eval.energy.pe, cpuDat[0], dEKJMolAtom, state.cell.volume(), maxPressDiffAtm, maxForceCompDiff,
        eval.forcesBySlot[state.slotForAtomId(1uz)].x, fdForce1X,
        std::abs(eval.forcesBySlot[state.slotForAtomId(1uz)].x - fdForce1X));
  }

  // Full 960-atom random ID relabeling & storage-order permutation test (Sec. 3.4 & Item 4).
  {
    std::vector<std::size_t> oldToNewId(961, 0);
    std::vector<std::size_t> perm(960);
    std::iota(perm.begin(), perm.end(), 1uz);
    std::mt19937_64 rng(20261229ull);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (std::size_t oldId = 1; oldId <= 960; ++oldId)
    {
      oldToNewId[oldId] = perm[oldId - 1];
    }

    FLLammpsDataFile relabeled = startData;
    for (FLAtomRecord& atom : relabeled.atoms) atom.id = oldToNewId[atom.id];
    std::shuffle(relabeled.atoms.begin(), relabeled.atoms.end(), rng);
    auto remapRecords = [&](std::vector<FLBondedRecord>& records)
    {
      for (FLBondedRecord& rec : records)
      {
        for (std::size_t& id : rec.atomIds) id = oldToNewId[id];
      }
    };
    remapRecords(relabeled.bonds);
    remapRecords(relabeled.angles);
    remapRecords(relabeled.dihedrals);
    remapRecords(relabeled.impropers);

    FLForceFieldEvaluator relabelEval(relabeled, ffParams, 0.0);
    const FLState relabelState = FLForceFieldEvaluator::makeInitialState(relabeled, ffParams);
    const FLEvaluationResult relabelRes = relabelEval.evaluate(relabelState);

    EXPECT_NEAR(relabelRes.energy.pe, eval.energy.pe, 1.0e-11);
    EXPECT_NEAR(relabelRes.energy.eimp, eval.energy.eimp, 1.0e-13);
    double maxRelabelForceDiff = 0.0;
    for (std::size_t oldId = 1; oldId <= 960; ++oldId)
    {
      const double3 fOrig = eval.forcesBySlot[state.slotForAtomId(oldId)];
      const double3 fNew = relabelRes.forcesBySlot[relabelState.slotForAtomId(oldToNewId[oldId])];
      const double3 d = fOrig - fNew;
      maxRelabelForceDiff = std::max({maxRelabelForceDiff, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
    }
    EXPECT_LT(maxRelabelForceDiff, 1.0e-11);
    std::cout << std::format("[FL_BENCHMARK][relabel960] dPe={:.17g} dEimp={:.17g} maxForceDiff={:.17g}\n",
                             std::abs(relabelRes.energy.pe - eval.energy.pe),
                             std::abs(relabelRes.energy.eimp - eval.energy.eimp), maxRelabelForceDiff);
  }
}

TEST(FrenkelLadd, r2p_replication_7680_stored_reference_smoke_md_and_preparation)
{
  using namespace FrenkelLadd;

  const auto rootOpt = findReferenceArchiveRoot();
  if (!rootOpt.has_value())
  {
    GTEST_SKIP() << "Set RASPA_FL_REFERENCE_DIR to run full R2-P TiCo2_3c-1_sit replication and MD tests";
  }
  const std::filesystem::path root = *rootOpt;
  const std::filesystem::path staticDir = root / "case" / "static";
  const std::filesystem::path pair1Dir = root / "case" / "pair1";

  const FLLammpsDataFile minData = readLammpsDataFile(staticDir / "minimum.data");
  const FLForceFieldParameters ffParams =
      readLammpsForceFieldFiles(staticDir / "forcefield.styles.in", staticDir / "forcefield.coefficients.in");

  // 1. Supercell selection & explicit periodic graph replication (960 -> 7,680 atoms) vs rep.dat & rep.dump.
  const FLReplicationPlan plan = chooseSupercellReplicas(minData.cell, minData.atoms.size());
  EXPECT_EQ(plan.factors, int3(2, 2, 2));
  EXPECT_EQ(plan.nrep, 8uz);
  EXPECT_EQ(plan.expectedAtomCount, 7680uz);

  const FLReplicationEquivalence repEq = replicatePeriodicGraphExplicit(minData, ffParams, plan.factors);
  EXPECT_TRUE(repEq.passedEquivalence);
  EXPECT_LT(repEq.dEnergyKJMolAtom, 1.0e-12);
  EXPECT_LT(repEq.maxForceDiffKcalMolA, 1.0e-9);

  std::array<double, 9> repDat{};
  {
    std::ifstream repStream(staticDir / "rep.dat");
    for (double& v : repDat) repStream >> v;
  }
  FLForceFieldEvaluator repEval(repEq.replicatedData, ffParams, 2.0);
  const FLState repState = FLForceFieldEvaluator::makeInitialState(repEq.replicatedData, ffParams);
  const FLEvaluationResult repRes = repEval.evaluate(repState);
  EXPECT_LT((std::abs(repRes.energy.pe - repDat[0]) * Constants::SI::kcalToKJ) / 7680.0, 1.0e-12);

  const FLDumpFrame repDump = readLammpsDumpFrame(staticDir / "rep.dump");
  double maxRepDumpForceDiff = 0.0;
  for (std::size_t k = 0; k < repDump.ids.size(); ++k)
  {
    const std::size_t slot = repState.slotForAtomId(repDump.ids[k]);
    const double3 d = repRes.forcesBySlot[slot] - repDump.forces[k];
    maxRepDumpForceDiff = std::max({maxRepDumpForceDiff, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
  }
  EXPECT_LT(maxRepDumpForceDiff, 1.0e-9);
  std::cout << std::format(
                   "[FL_BENCHMARK][rep7680] dE_vs_unit_kJ_mol_atom={:.17g} dF_vs_unit={:.17g} dV_vs_unit={:.17g} "
                   "repPe={:.17g} repDatPe={:.17g} dE_vs_repDat_kJ_mol_atom={:.17g} maxForceDiff_vs_repDump={:.17g}\n",
                   repEq.dEnergyKJMolAtom, repEq.maxForceDiffKcalMolA, repEq.volumeDiffPerReplicaA3, repRes.energy.pe,
                   repDat[0], (std::abs(repRes.energy.pe - repDat[0]) * Constants::SI::kcalToKJ) / 7680.0,
                   maxRepDumpForceDiff)
            << std::flush;

  // Structural contact screens on minimum.data and thermal_reference.data (Sec. 12.1).
  const std::array<std::string, 6> siteTypes = {"C_R", "Co4+2", "H_", "O_2", "O_2_z", "Ti6+4"};
  const FLContactDiagnostics minContacts = assessStructureContacts(minData, siteTypes);
  EXPECT_FALSE(minContacts.contactFlag);
  const FLLammpsDataFile thermalRefData = readLammpsDataFile(pair1Dir / "thermal_reference.data");
  const FLContactDiagnostics thermalContacts = assessStructureContacts(thermalRefData, siteTypes);
  EXPECT_FALSE(thermalContacts.contactFlag);

  // 2. Live 7,680-atom fixed-cell bidirectional switching MD from stored thermal reference (1.0 ps smoke schedule).
  const std::filesystem::path tmpSmokeDir =
      std::filesystem::temp_directory_path() / "raspa3_fl_r2p_7680_smoke_switching";
  std::filesystem::remove_all(tmpSmokeDir);

  FLSwitchingSettings smokeCfg{};
  smokeCfg.temperatureK = 300.0;
  smokeCfg.dtFs = 1.0;
  smokeCfg.tauThermostatFs = 100.0;
  smokeCfg.endpointEquilibrationSteps = 100uz;  // 0.1 ps
  smokeCfg.switchStepsEach = 200uz;             // 0.2 ps forward + 0.2 ps reverse (matches in.smoke.example)
  smokeCfg.seed = 29511403ull;
  smokeCfg.monitorStride = 20uz;
  smokeCfg.runPostSwitchQuench = true;
  smokeCfg.model = "R2-P-v1-cp01";

  const FLSwitchingRunOutput smokeOut = runFixedCellSwitchingFromStoredReference(pair1Dir, tmpSmokeDir, smokeCfg);
  EXPECT_TRUE(smokeOut.comCheck.passCOM);
  EXPECT_LT(smokeOut.comCheck.maxEveryStepCOMDriftA, 1.0e-10);
  EXPECT_LT(smokeOut.comCheck.maxResidualForceNormKcalMolA, 1.0e-10);
  EXPECT_EQ(smokeOut.comCheck.checkedSteps, 601uz);
  EXPECT_EQ(smokeOut.forwardSamples.size(), 201uz);
  EXPECT_EQ(smokeOut.backwardSamples.size(), 201uz);
  EXPECT_FALSE(smokeOut.analysis.validatedF);
  ASSERT_TRUE(smokeOut.postSwitchQuench.has_value());

  // Re-integrate the newly generated RASPA3 switching output directory independently and verify quenched structure.
  const PairAnalysisResult reanalyzedSmoke = analyzePairDirectory(tmpSmokeDir, true);
  EXPECT_NEAR(reanalyzedSmoke.fCorrectedKJMolAtom, smokeOut.analysis.fCorrectedKJMolAtom, 1.0e-13);
  EXPECT_FALSE(reanalyzedSmoke.validatedF);
  const FLLammpsDataFile postQuenched = readLammpsDataFile(tmpSmokeDir / "post_switch_quenched.data");
  EXPECT_FALSE(assessStructureContacts(postQuenched, siteTypes).contactFlag);
  std::cout
      << std::format(
             "[FL_BENCHMARK][smoke7680] fCorrected_kJ_mol_atom={:.17g} Q_kJ_mol_atom={:.17g} maxCOMDriftA={:.17g} "
             "maxNetForce={:.17g} checkedSteps={} validatedF={} quenchPe={:.17g}\n",
             smokeOut.analysis.fCorrectedKJMolAtom, smokeOut.analysis.absDissipationKJMolAtom,
             smokeOut.comCheck.maxEveryStepCOMDriftA, smokeOut.comCheck.maxResidualForceNormKcalMolA,
             smokeOut.comCheck.checkedSteps, smokeOut.analysis.validatedF, smokeOut.postSwitchQuench->finalPEKcalMol)
      << std::flush;
  std::filesystem::remove_all(tmpSmokeDir);

  // 3. Item 5: Live C++ 0 K cell+atom relaxation and triclinic NPH+CSVR + FIRE + type-MSD anchor preparation smoke test
  // on the 960-atom R2-P unit cell (minHeight > 25.9 A > 2 * 12.5 A cutoff).
  const std::filesystem::path tmpPrepDir = std::filesystem::temp_directory_path() / "raspa3_fl_r2p_960_prep_smoke";
  std::filesystem::remove_all(tmpPrepDir);

  FLLammpsDataFile perturbedMin = minData;
  perturbedMin.cell =
      FLCell(minData.cell.origin, minData.cell.lx * 1.002, minData.cell.ly * 0.998, minData.cell.lz * 1.001,
             minData.cell.xy + 0.02, minData.cell.xz - 0.01, minData.cell.yz + 0.01);
  for (std::size_t i = 0; i < perturbedMin.atoms.size(); ++i)
  {
    const double3 s = minData.cell.toFractional(minData.atoms[i].position);
    perturbedMin.atoms[i].position = perturbedMin.cell.toCartesian(s);
  }
  const FLZeroKelvinRelaxationSummary zeroK =
      relaxZeroKelvinStructureAndCell(perturbedMin, ffParams, tmpPrepDir / "static", 4uz, 6uz);
  EXPECT_NEAR(zeroK.u0KJMolAtom, 15.527698540129, 0.05);
  EXPECT_LT(zeroK.maxAtomForceKcalMolA, 0.05);
  EXPECT_FALSE(zeroK.minimumSha256.empty());

  FLThermalPreparationSettings prepCfg{};
  prepCfg.temperatureK = 300.0;
  prepCfg.dtFs = 1.0;
  prepCfg.tauThermostatFs = 100.0;
  prepCfg.tauBarostatFs = 1000.0;
  prepCfg.nptEquilibrationSteps = 30uz;
  prepCfg.nptAveragingSteps = 30uz;
  prepCfg.msdEquilibrationSteps = 20uz;
  prepCfg.msdAveragingSteps = 30uz;
  prepCfg.sampleIntervalSteps = 10uz;
  prepCfg.nptBlockSteps = 10uz;
  prepCfg.seed = 29511402ull;
  prepCfg.nrep = 1uz;

  const FLThermalPreparationOutput prepOut =
      prepareThermalCellAndSprings(minData, ffParams, prepCfg, tmpPrepDir / "pair");
  EXPECT_GT(prepOut.meanCellDeterminantVolumeA3, 20000.0);
  EXPECT_EQ(prepOut.springsFromMSD.size(), 6uz);
  EXPECT_LT(prepOut.anchorRestoreMaxAbsDiffA, 1.0e-12);
  for (const EinsteinTypeEntry& entry : prepOut.springsFromMSD)
  {
    EXPECT_GT(entry.msdA2, 0.0);
    EXPECT_GE(entry.springKcalMolA2, 10.0);
  }
  std::cout << std::format(
                   "[FL_BENCHMARK][prep960] zeroK_u0_kJ_mol_atom={:.17g} zeroK_maxF={:.17g} prep_meanVolA3={:.17g} "
                   "prep_anchorRestoreMaxDiffA={:.17g}\n",
                   zeroK.u0KJMolAtom, zeroK.maxAtomForceKcalMolA, prepOut.meanCellDeterminantVolumeA3,
                   prepOut.anchorRestoreMaxAbsDiffA)
            << std::flush;
  std::filesystem::remove_all(tmpPrepDir);
}

TEST(FrenkelLadd, cuda_gpu_single_point_gate_and_resident_switching_equivalence)
{
  using namespace FrenkelLadd;

  if (!isCudaGpuAvailable())
  {
    GTEST_SKIP() << "CUDA GPU unavailable: " << cudaGpuStatusString();
  }

  const auto rootOpt = findReferenceArchiveRoot();
  if (!rootOpt.has_value())
  {
    GTEST_SKIP() << "Set RASPA_FL_REFERENCE_DIR to run CUDA GPU R2-P verification";
  }
  const std::filesystem::path root = *rootOpt;
  const std::filesystem::path staticDir = root / "case" / "static";
  const std::filesystem::path pair1Dir = root / "case" / "pair1";

  // 1. 960-atom unit-cell single-point CPU vs GPU gate (Sec. 12.1: |dU|/N <= 1e-6 kJ/mol-atom, max |dF| <= 1e-8)
  {
    const FLLammpsDataFile startData = readLammpsDataFile(staticDir / "start.data");
    const FLForceFieldParameters ff =
        readLammpsForceFieldFiles(staticDir / "forcefield.styles.in", staticDir / "forcefield.coefficients.in");
    const FLState st960 = FLForceFieldEvaluator::makeInitialState(startData, ff);

    FLForceFieldEvaluator cpuEval(startData, ff, 0.0, 1uz);
    FLForceFieldEvaluator gpuEval(startData, ff, 0.0, 1uz);
    attachCudaForceFieldBackend(gpuEval);

    const FLEvaluationResult cpuRes = cpuEval.evaluate(st960, true);
    const FLEvaluationResult gpuRes = gpuEval.evaluate(st960, true);

    const double dUKJMolAtom = (std::abs(cpuRes.energy.pe - gpuRes.energy.pe) * Constants::SI::kcalToKJ) /
                               static_cast<double>(st960.atoms.size());
    double maxForceDiff = 0.0;
    for (std::size_t s = 0; s < st960.atoms.size(); ++s)
    {
      const double3 df = cpuRes.forcesBySlot[s] - gpuRes.forcesBySlot[s];
      maxForceDiff = std::max({maxForceDiff, std::abs(df.x), std::abs(df.y), std::abs(df.z)});
    }
    double maxPressDiff = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
    {
      maxPressDiff = std::max(maxPressDiff, std::abs(cpuRes.pressureAtm[k] - gpuRes.pressureAtm[k]));
    }
    EXPECT_LT(dUKJMolAtom, 1.0e-11);
    EXPECT_LT(maxForceDiff, 1.0e-10);
    EXPECT_LT(maxPressDiff, 1.0e-9);
    std::cout << std::format(
        "[FL_BENCHMARK][gpu_sp960] device='{}' dU_kJ_mol_atom={:.17g} maxForceDiff={:.17g} maxPressDiffAtm={:.17g}\n",
        cudaGpuStatusString(), dUKJMolAtom, maxForceDiff, maxPressDiff);
  }

  // 2. 7,680-atom thermal reference single-point CPU (8 threads) vs GPU gate + live resident switching MD
  {
    FLLammpsDataFile swData = readLammpsDataFile(pair1Dir / "switching_reference.data");
    const FLDumpFrame springDump = readLammpsDumpFrame(pair1Dir / "spring_reference.dump");
    applyDumpCoordinatesAndImages(swData, springDump);
    const FLForceFieldParameters ff =
        readLammpsForceFieldFiles(pair1Dir / "forcefield.styles.in", pair1Dir / "forcefield.coefficients.in");
    const FLState st7680 = FLForceFieldEvaluator::makeInitialState(swData, ff);

    FLForceFieldEvaluator cpuEval(swData, ff, 2.0, 8uz);
    FLForceFieldEvaluator gpuEval(swData, ff, 2.0, 1uz);
    attachCudaForceFieldBackend(gpuEval);

    const FLEvaluationResult cpuRes = cpuEval.evaluate(st7680, true);
    const FLEvaluationResult gpuRes = gpuEval.evaluate(st7680, true);

    const double dUKJMolAtom = (std::abs(cpuRes.energy.pe - gpuRes.energy.pe) * Constants::SI::kcalToKJ) /
                               static_cast<double>(st7680.atoms.size());
    double maxForceDiff = 0.0;
    for (std::size_t s = 0; s < st7680.atoms.size(); ++s)
    {
      const double3 df = cpuRes.forcesBySlot[s] - gpuRes.forcesBySlot[s];
      maxForceDiff = std::max({maxForceDiff, std::abs(df.x), std::abs(df.y), std::abs(df.z)});
    }
    double maxPressDiff = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
    {
      maxPressDiff = std::max(maxPressDiff, std::abs(cpuRes.pressureAtm[k] - gpuRes.pressureAtm[k]));
    }
    EXPECT_LT(dUKJMolAtom, 1.0e-11);
    EXPECT_LT(maxForceDiff, 1.0e-10);
    EXPECT_LT(maxPressDiff, 1.0e-9);
    std::cout << std::format(
        "[FL_BENCHMARK][gpu_sp7680] dU_kJ_mol_atom={:.17g} maxForceDiff={:.17g} maxPressDiffAtm={:.17g}\n", dUKJMolAtom,
        maxForceDiff, maxPressDiff);

    const std::filesystem::path tmpCpuDir = std::filesystem::temp_directory_path() / "raspa3_fl_cpu8_smoke_cmp";
    const std::filesystem::path tmpGpuDir = std::filesystem::temp_directory_path() / "raspa3_fl_gpu_smoke_cmp";
    std::filesystem::remove_all(tmpCpuDir);
    std::filesystem::remove_all(tmpGpuDir);

    FLSwitchingSettings cpuCfg{};
    cpuCfg.temperatureK = 300.0;
    cpuCfg.dtFs = 1.0;
    cpuCfg.tauThermostatFs = 100.0;
    cpuCfg.endpointEquilibrationSteps = 100uz;
    cpuCfg.switchStepsEach = 200uz;
    cpuCfg.seed = 29511403ull;
    cpuCfg.monitorStride = 20uz;
    cpuCfg.runPostSwitchQuench = true;
    cpuCfg.numThreads = 8uz;
    cpuCfg.useGPU = false;
    cpuCfg.model = "R2-P-v1-cp01";

    FLSwitchingSettings gpuCfg = cpuCfg;
    gpuCfg.numThreads = 1uz;
    gpuCfg.useGPU = true;

    const FLSwitchingRunOutput cpuOut = runFixedCellSwitchingFromStoredReference(pair1Dir, tmpCpuDir, cpuCfg);
    const FLSwitchingRunOutput gpuOut = runFixedCellSwitchingFromStoredReference(pair1Dir, tmpGpuDir, gpuCfg);

    EXPECT_TRUE(gpuOut.comCheck.passCOM);
    EXPECT_LT(gpuOut.comCheck.maxEveryStepCOMDriftA, 1.0e-10);
    EXPECT_LT(gpuOut.comCheck.maxResidualForceNormKcalMolA, 1.0e-9);
    EXPECT_EQ(gpuOut.comCheck.checkedSteps, 601uz);
    EXPECT_FALSE(gpuOut.analysis.validatedF);
    ASSERT_TRUE(gpuOut.postSwitchQuench.has_value());

    const PairAnalysisResult replayGpu = analyzePairDirectory(tmpGpuDir, true);
    EXPECT_NEAR(replayGpu.fCorrectedKJMolAtom, gpuOut.analysis.fCorrectedKJMolAtom, 1.0e-13);

    const std::array<std::string, 6> siteTypes = {"C_R", "Co4+2", "H_", "O_2", "O_2_z", "Ti6+4"};
    const FLLammpsDataFile postQuenched = readLammpsDataFile(tmpGpuDir / "post_switch_quenched.data");
    EXPECT_FALSE(assessStructureContacts(postQuenched, siteTypes).contactFlag);

    // Same seed + exact pre-drawn CSVR variates: 600-step 7,680-atom CPU & GPU free energies match closely
    const double dfCpuGpu = std::abs(cpuOut.analysis.fCorrectedKJMolAtom - gpuOut.analysis.fCorrectedKJMolAtom);
    EXPECT_LT(dfCpuGpu, 1.0e-4);
    std::cout << std::format(
        "[FL_BENCHMARK][gpu_md7680] fCpu={:.17g} fGpu={:.17g} df_kJ_mol_atom={:.17g} gpuMaxCOM={:.17g} "
        "gpuMaxNetF={:.17g}\n",
        cpuOut.analysis.fCorrectedKJMolAtom, gpuOut.analysis.fCorrectedKJMolAtom, dfCpuGpu,
        gpuOut.comCheck.maxEveryStepCOMDriftA, gpuOut.comCheck.maxResidualForceNormKcalMolA);

    std::filesystem::remove_all(tmpCpuDir);
    std::filesystem::remove_all(tmpGpuDir);
  }
}

TEST(FrenkelLadd, cuda_gpu_partial_warp_overflow_recovery_and_exact_failure_step)
{
  using namespace FrenkelLadd;

  if (!isCudaGpuAvailable())
  {
    GTEST_SKIP() << "CUDA GPU unavailable: " << cudaGpuStatusString();
  }

  // 1. Partial-warp non-multiple-of-8 atom count (N = 13, N % 8 == 5) in a shifted-origin triclinic cell with all
  // bonded styles (harmonic bond, cosine/periodic + Fourier angles, periodic dihedral, 3-axis Fourier improper) + LJ.
  {
    FLLammpsDataFile data{};
    data.atomTypes = 2uz;
    data.bondTypes = 1uz;
    data.angleTypes = 2uz;
    data.dihedralTypes = 1uz;
    data.improperTypes = 1uz;
    data.cell = FLCell(double3(10.0, -5.0, 3.0), 18.0, 19.0, 20.0, 1.5, -1.0, 0.8);
    data.masses = {{1uz, 12.011}, {2uz, 15.999}};

    const std::array<double3, 13> fracCoords = {
        double3(0.18, 0.20, 0.22), double3(0.26, 0.22, 0.24), double3(0.33, 0.30, 0.23), double3(0.41, 0.31, 0.31),
        double3(0.25, 0.13, 0.31), double3(0.55, 0.25, 0.25), double3(0.72, 0.28, 0.27), double3(0.15, 0.62, 0.35),
        double3(0.38, 0.66, 0.38), double3(0.68, 0.64, 0.42), double3(0.22, 0.35, 0.72), double3(0.52, 0.48, 0.74),
        double3(0.84, 0.81, 0.79)};
    for (std::size_t i = 0; i < 13; ++i)
    {
      const std::size_t id = i + 1;
      const std::size_t tp = (i < 8) ? 1uz : 2uz;
      data.atoms.push_back(FLAtomRecord{id, 1uz, tp, 0.0, data.cell.toCartesian(fracCoords[i]), int3(0, 0, 0)});
    }
    data.bonds = {{1uz, 1uz, {1uz, 2uz}}, {2uz, 1uz, {2uz, 3uz}}, {3uz, 1uz, {3uz, 4uz}}, {4uz, 1uz, {2uz, 5uz}}};
    data.angles = {{1uz, 1uz, {1uz, 2uz, 3uz}}, {2uz, 2uz, {3uz, 2uz, 5uz}}, {3uz, 1uz, {2uz, 3uz, 4uz}}};
    data.dihedrals = {{1uz, 1uz, {1uz, 2uz, 3uz, 4uz}}};
    data.impropers = {
        {1uz, 1uz, {2uz, 1uz, 3uz, 5uz}}, {2uz, 1uz, {2uz, 3uz, 5uz, 1uz}}, {3uz, 1uz, {2uz, 5uz, 1uz, 3uz}}};

    FLForceFieldParameters ff{};
    ff.cutoffA = 6.5;
    ff.geometricMixing = true;
    ff.shiftPotential = true;
    ff.tailCorrection = false;
    ff.masses = data.masses;
    ff.pairSelf = {{1uz, FLPairSelfCoeff{0.085, 3.35}}, {2uz, FLPairSelfCoeff{0.115, 2.95}}};
    ff.bonds = {{1uz, FLBondCoeff{280.0, 1.52}}};
    ff.angles = {{1uz, FLAngleCoeff{FLAngleStyle::CosinePeriodic, 75.0, 1.0, 0.0, 0.0, 3}},
                 {2uz, FLAngleCoeff{FLAngleStyle::Fourier, 60.0, 1.0, 0.5, 0.25, 1}}};
    ff.dihedrals = {{1uz, FLDihedralCoeff{4.5, -1, 2}}};
    ff.impropers = {{1uz, FLImproperCoeff{12.0, 1.0, -1.0, 0.5, 0}}};

    const FLState st13 = FLForceFieldEvaluator::makeInitialState(data, ff);
    FLForceFieldEvaluator cpuEval(data, ff, 0.5, 1uz);
    FLForceFieldEvaluator gpuEval(data, ff, 0.5, 1uz);
    attachCudaForceFieldBackend(gpuEval);

    const FLEvaluationResult cpuRes = cpuEval.evaluate(st13, true);
    const FLEvaluationResult gpuRes = gpuEval.evaluate(st13, true);

    EXPECT_NEAR(gpuRes.energy.ebond, cpuRes.energy.ebond, 1.0e-12);
    EXPECT_NEAR(gpuRes.energy.eangle, cpuRes.energy.eangle, 1.0e-12);
    EXPECT_NEAR(gpuRes.energy.edihed, cpuRes.energy.edihed, 1.0e-12);
    EXPECT_NEAR(gpuRes.energy.eimp, cpuRes.energy.eimp, 1.0e-12);
    EXPECT_NEAR(gpuRes.energy.evdwl, cpuRes.energy.evdwl, 1.0e-12);
    EXPECT_NEAR(gpuRes.energy.pe, cpuRes.energy.pe, 1.0e-12);

    double maxForceDiff = 0.0;
    for (std::size_t s = 0; s < st13.atoms.size(); ++s)
    {
      const double3 df = cpuRes.forcesBySlot[s] - gpuRes.forcesBySlot[s];
      maxForceDiff = std::max({maxForceDiff, std::abs(df.x), std::abs(df.y), std::abs(df.z)});
    }
    EXPECT_LT(maxForceDiff, 1.0e-12);
    for (std::size_t k = 0; k < 6; ++k)
    {
      EXPECT_NEAR(gpuRes.pressureAtm[k], cpuRes.pressureAtm[k], 1.0e-10);
    }
  }

  // 2. Deterministic mid-chunk neighbor-table overflow recovery (errChunk == 5) during GPU-resident switching MD
  // on N = 13 atoms: step 0 fits inside capacity == 1 without overflowing, then spring-driven displacement mid-chunk
  // brings a second neighbor inside r_c + skin, triggering errChunk == 5 -> 2x reallocation + exact chunk replay.
  {
    FLLammpsDataFile data{};
    data.atomTypes = 1uz;
    data.cell = FLCell(double3(0.0, 0.0, 0.0), 40.0, 40.0, 40.0);
    data.masses = {{1uz, 12.0}};

    // Atom 1 at (5,5,5) and Atom 3 at (5,9,5) are 4.0 A apart (< buildRadius = 6.7 A -> 1 neighbor at j = 0).
    // Atom 2 starts at (11.80,5,5), 6.80 A from Atom 1 (> 6.70 A at j = 0 -> 0 neighbors at j = 0), while its
    // Einstein anchor sits at (10.0,5,5), pulling Atom 2 inside 6.70 A of Atom 1 mid-chunk as lambda increases.
    data.atoms.push_back(FLAtomRecord{1uz, 1uz, 1uz, 0.0, double3(5.0, 5.0, 5.0)});
    data.atoms.push_back(FLAtomRecord{2uz, 1uz, 1uz, 0.0, double3(11.80, 5.0, 5.0)});
    data.atoms.push_back(FLAtomRecord{3uz, 1uz, 1uz, 0.0, double3(5.0, 9.0, 5.0)});
    for (std::size_t k = 0; k < 10; ++k)
    {
      const double x = 22.0 + static_cast<double>(k % 2) * 9.0;
      const double y = 5.0 + static_cast<double>((k / 2) % 3) * 11.0;
      const double z = 18.0 + static_cast<double>(k / 6) * 11.0;
      data.atoms.push_back(FLAtomRecord{4uz + k, 1uz, 1uz, 0.0, double3(x, y, z)});
    }

    FLForceFieldParameters ff{};
    ff.cutoffA = 6.5;
    ff.geometricMixing = true;
    ff.shiftPotential = true;
    ff.tailCorrection = false;
    ff.masses = data.masses;
    ff.pairSelf = {{1uz, FLPairSelfCoeff{0.05, 3.0}}};

    const FLState initState = FLForceFieldEvaluator::makeInitialState(data, ff);
    const std::array<EinsteinTypeEntry, 1> types = {EinsteinTypeEntry{1uz, 13uz, 12.0, 200.0, 0.02}};
    FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(initState, types, 1uz, data.cell.volume());
    anchor.x0UnwrappedById[2] = double3(10.0, 5.0, 5.0);

    FLForceFieldEvaluator gpuOverflowEval(data, ff, 0.2, 1uz);
    attachCudaForceFieldBackend(gpuOverflowEval);
    (void)gpuOverflowEval.evaluate(initState, false);
    const auto [initialCap, step0MaxObs] = getCudaNeighborTableStats(gpuOverflowEval);
    (void)initialCap;
    ASSERT_EQ(step0MaxObs, 1);
    setCudaMaxNeighborsCapacity(gpuOverflowEval, 1);  // exact fit for step 0; guaranteed overflow mid-chunk

    FLForceFieldEvaluator gpuPresizedEval(data, ff, 0.2, 1uz);
    attachCudaForceFieldBackend(gpuPresizedEval);
    setCudaMaxNeighborsCapacity(gpuPresizedEval, 32);

    FLForceFieldEvaluator cpuRefEval(data, ff, 0.2, 1uz);

    FLSwitchingSettings swCfg{};
    swCfg.temperatureK = 50.0;
    swCfg.dtFs = 1.0;
    swCfg.tauThermostatFs = 100.0;
    swCfg.endpointEquilibrationSteps = 2uz;
    swCfg.switchStepsEach = 40uz;
    swCfg.seed = 424242ull;
    swCfg.monitorStride = 10uz;
    swCfg.runPostSwitchQuench = false;
    swCfg.useGPU = true;

    FLState stOverflow = initState;
    FLState stPresized = initState;
    FLState stCpu = initState;

    const FLSwitchingRunOutput outOverflow =
        runFixedCellSwitchingGpuResident(stOverflow, gpuOverflowEval, anchor, swCfg);
    const FLSwitchingRunOutput outPresized =
        runFixedCellSwitchingGpuResident(stPresized, gpuPresizedEval, anchor, swCfg);

    FLSwitchingSettings cpuSwCfg = swCfg;
    cpuSwCfg.useGPU = false;
    const FLSwitchingRunOutput outCpu = runFixedCellSwitching(stCpu, cpuRefEval, anchor, cpuSwCfg);

    const auto [afterCap, afterMaxObs] = getCudaNeighborTableStats(gpuOverflowEval);
    EXPECT_GE(afterCap, 2);
    EXPECT_GE(afterMaxObs, 2);
    EXPECT_NEAR(outOverflow.analysis.fCorrectedKJMolAtom, outPresized.analysis.fCorrectedKJMolAtom, 1.0e-12);
    EXPECT_NEAR(outOverflow.analysis.fCorrectedKJMolAtom, outCpu.analysis.fCorrectedKJMolAtom, 1.0e-11);
    for (std::size_t id = 1; id <= 13; ++id)
    {
      EXPECT_NEAR((stOverflow.unwrappedPositionById(id) - stPresized.unwrappedPositionById(id)).length(), 0.0, 1.0e-12);
    }
  }

  // 3. Exact failing-step localization in failure.json when a hard kernel error occurs inside a 4,096-step GPU chunk:
  // with omega^2 = 4 * k * ftm2v = 2 - sqrt(2), r0 = 0, m = 1, dt = 1, a bonded pair starting 1 A apart hits r = 0
  // at exact step j = 2 (steps 0 and 1 succeed).
  {
    FLLammpsDataFile data{};
    data.atomTypes = 1uz;
    data.bondTypes = 1uz;
    data.cell = FLCell(double3(0.0, 0.0, 0.0), 30.0, 30.0, 30.0);
    data.masses = {{1uz, 1.0}};
    data.atoms = {FLAtomRecord{1uz, 1uz, 1uz, 0.0, double3(5.0, 5.0, 5.0)},
                  FLAtomRecord{2uz, 1uz, 1uz, 0.0, double3(6.0, 5.0, 5.0)},
                  FLAtomRecord{3uz, 2uz, 1uz, 0.0, double3(18.0, 5.0, 5.0)},
                  FLAtomRecord{4uz, 2uz, 1uz, 0.0, double3(5.0, 18.0, 5.0)}};
    data.bonds = {{1uz, 1uz, {1uz, 2uz}}};

    const double omegaSq = 2.0 - std::sqrt(2.0);
    const double kCollapseAtStep2 = omegaSq / (4.0 * Constants::MD::ftm2v);

    FLForceFieldParameters ff{};
    ff.cutoffA = 5.0;
    ff.masses = data.masses;
    ff.pairSelf = {{1uz, FLPairSelfCoeff{0.0, 1.0}}};
    ff.bonds = {{1uz, FLBondCoeff{kCollapseAtStep2, 0.0}}};

    const FLState initState = FLForceFieldEvaluator::makeInitialState(data, ff);
    const std::array<EinsteinTypeEntry, 1> types = {EinsteinTypeEntry{1uz, 4uz, 1.0, 10.0, 0.05}};
    const FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(initState, types, 1uz, data.cell.volume());

    FLForceFieldEvaluator gpuFailEval(data, ff, 0.5, 1uz);
    attachCudaForceFieldBackend(gpuFailEval);

    const std::filesystem::path tmpFailDir = std::filesystem::temp_directory_path() / "raspa3_fl_gpu_exact_fail_step";
    std::filesystem::remove_all(tmpFailDir);

    FLSwitchingSettings failCfg{};
    failCfg.temperatureK = 1.0e-30;
    failCfg.dtFs = 1.0;
    failCfg.tauThermostatFs = 1.0e20;
    failCfg.endpointEquilibrationSteps = 10uz;
    failCfg.switchStepsEach = 10uz;
    failCfg.seed = 98765ull;
    failCfg.useGPU = true;

    FLState stFail = initState;
    EXPECT_THROW((void)runFixedCellSwitchingGpuResident(stFail, gpuFailEval, anchor, failCfg, tmpFailDir),
                 std::runtime_error);
    ASSERT_TRUE(std::filesystem::exists(tmpFailDir / "failure.json"));
    {
      std::ifstream in(tmpFailDir / "failure.json");
      const nlohmann::json fj = nlohmann::json::parse(in);
      EXPECT_EQ(fj.at("status").get<std::string>(), "failed");
      EXPECT_EQ(fj.at("last_completed_step").get<std::size_t>(), 2uz);
      EXPECT_EQ(fj.at("direction").get<std::string>(), "equilibration_lambda0");
      EXPECT_EQ(fj.at("seed").get<std::uint64_t>(), 98765ull);
    }
    std::filesystem::remove_all(tmpFailDir);
  }
}

TEST(FrenkelLadd, projected_langevin_method_id_slot_invariance_equipartition_and_gpu)
{
  using namespace FrenkelLadd;

  const FLCell triclinic(double3(1.0, -2.0, 0.5), 14.0, 15.0, 16.0, 1.2, -0.8, 0.6);
  auto makeThreeAtomState = [&](bool reverseSlots) -> FLState
  {
    FLState st{};
    st.cell = triclinic;
    FLAtomRecord a1{1uz, 1uz, 1uz, 0.0, double3(1.05, -1.90, 0.55), int3(0, 0, 0)};
    FLAtomRecord a2{2uz, 1uz, 2uz, 0.0, double3(14.90, 12.80, 16.40), int3(-1, -1, -1)};
    FLAtomRecord a3{3uz, 2uz, 3uz, 0.0, double3(4.20, 5.10, 6.30), int3(0, 0, 0)};
    if (reverseSlots)
    {
      st.atoms = {a3, a2, a1};
      st.massesBySlot = {47.867, 12.0107, 1.00794};
      st.idToSlot = {0uz, 2uz, 1uz, 0uz};
    }
    else
    {
      st.atoms = {a1, a2, a3};
      st.massesBySlot = {1.00794, 12.0107, 47.867};
      st.idToSlot = {0uz, 0uz, 1uz, 2uz};
    }
    st.totalMassU = 1.00794 + 12.0107 + 47.867;
    return st;
  };

  const std::array<EinsteinTypeEntry, 3> types3 = {
      EinsteinTypeEntry{1uz, 1uz, 1.00794, 23.5, 0.076},
      EinsteinTypeEntry{2uz, 1uz, 12.0107, 52.5, 0.034},
      EinsteinTypeEntry{3uz, 1uz, 47.867, 74.5, 0.024},
  };

  auto harmPotential = [](const FLState& st) -> std::pair<double, std::vector<double3>>
  {
    const std::size_t s1 = st.slotForAtomId(1uz);
    const std::size_t s2 = st.slotForAtomId(2uz);
    const std::size_t s3 = st.slotForAtomId(3uz);
    const double3 r12 = st.unwrappedPositionBySlot(s2) - st.unwrappedPositionBySlot(s1);
    const double3 r23 = st.unwrappedPositionBySlot(s3) - st.unwrappedPositionBySlot(s2);
    const double e = 8.0 * r12.length_squared() + 12.0 * r23.length_squared();
    std::vector<double3> f(3, double3(0.0, 0.0, 0.0));
    f[s1] = 16.0 * r12;
    f[s2] = -16.0 * r12 + 24.0 * r23;
    f[s3] = -24.0 * r23;
    return {e, std::move(f)};
  };

  // 1. Separate method-ID contract: ProjectedLangevin must reject baseline "R2-P-v1-cp01".
  {
    FLState st = makeThreeAtomState(false);
    const FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(st, types3, 1uz, triclinic.volume());
    FLSwitchingSettings badCfg{};
    badCfg.endpointEquilibrationSteps = 10uz;
    badCfg.switchStepsEach = 20uz;
    badCfg.thermostat = FLThermostatKind::ProjectedLangevin;
    badCfg.model = std::string(kBaselineCsvrModelId);
    EXPECT_THROW((void)runFixedCellSwitchingCustomPotential(st, harmPotential, anchor, badCfg), std::invalid_argument);
  }

  // 2. Storage-slot permutation invariance + machine-precision COM preservation on unequal masses (1 : 12 : 48 u).
  {
    FLState stA = makeThreeAtomState(false);
    FLState stB = makeThreeAtomState(true);
    const FLEinsteinAnchor anchorA = FLEinsteinAnchor::fromStateAndTypeTable(stA, types3, 1uz, triclinic.volume());
    const FLEinsteinAnchor anchorB = FLEinsteinAnchor::fromStateAndTypeTable(stB, types3, 1uz, triclinic.volume());

    FLSwitchingSettings cfg{};
    cfg.temperatureK = 450.0;
    cfg.dtFs = 1.0;
    cfg.tauThermostatFs = 40.0;
    cfg.endpointEquilibrationSteps = 60uz;
    cfg.switchStepsEach = 120uz;
    cfg.seed = 20261230ull;
    cfg.thermostat = FLThermostatKind::ProjectedLangevin;
    cfg.model = std::string(kProjectedLangevinModelId);

    const FLSwitchingRunOutput outA = runFixedCellSwitchingCustomPotential(stA, harmPotential, anchorA, cfg);
    const FLSwitchingRunOutput outB = runFixedCellSwitchingCustomPotential(stB, harmPotential, anchorB, cfg);

    EXPECT_TRUE(outA.comCheck.passCOM);
    EXPECT_LT(outA.comCheck.maxEveryStepCOMDriftA, 1.0e-12);
    EXPECT_LT(outA.comCheck.maxResidualForceNormKcalMolA, 1.0e-12);
    EXPECT_EQ(outA.analysis.model, std::string(kProjectedLangevinModelId));
    EXPECT_NEAR(outA.analysis.fCorrectedKJMolAtom, outB.analysis.fCorrectedKJMolAtom, 1.0e-13);
    for (std::size_t id = 1; id <= 3; ++id)
    {
      EXPECT_NEAR((stA.unwrappedPositionById(id) - stB.unwrappedPositionById(id)).length(), 0.0, 1.0e-13);
    }
  }

  // 3. Conditional equipartition on uncoupled unequal-mass Einstein crystal (lambda = 1) + CPU vs CUDA GPU BAOAB match:
  // Pair 24 atoms into 12 harmonic dimers (8 H, 8 C, 8 Ti) whose real bond stiffnesses differ sharply from their
  // Einstein springs (stiff H-H -> cold H at lambda = 1; soft Ti-Ti -> hot Ti at lambda = 1, mirroring Sec. 12.2).
  // GlobalCSVR leaves uncoupled per-type energies frozen out of equipartition at lambda = 1, whereas ProjectedLangevin
  // thermalizes every species to the exact COM-conditioned target <U_{EC,a}> = (3/2) R T (n_a - A_a / sum_b A_b).
  {
    FLLammpsDataFile data{};
    data.atomTypes = 3uz;
    data.bondTypes = 3uz;
    data.cell = FLCell(double3(0.0, 0.0, 0.0), 60.0, 60.0, 60.0);
    data.masses = {{1uz, 1.00794}, {2uz, 12.0107}, {3uz, 47.867}};
    for (std::size_t dimer = 0; dimer < 12; ++dimer)
    {
      const std::size_t tp = (dimer / 4) + 1;
      const double baseX = 6.0 + 12.0 * static_cast<double>(dimer % 4);
      const double baseY = 8.0 + 16.0 * static_cast<double>(dimer / 4);
      const std::size_t idA = 2 * dimer + 1;
      const std::size_t idB = 2 * dimer + 2;
      data.atoms.push_back(FLAtomRecord{idA, 1uz, tp, 0.0, double3(baseX, baseY, 10.0)});
      data.atoms.push_back(FLAtomRecord{idB, 1uz, tp, 0.0, double3(baseX + 2.0, baseY, 10.0)});
      data.bonds.push_back(FLBondedRecord{dimer + 1, tp, {idA, idB}});
    }

    FLForceFieldParameters ff{};
    ff.cutoffA = 5.0;
    ff.masses = data.masses;
    ff.pairSelf = {
        {1uz, FLPairSelfCoeff{0.0, 3.0}}, {2uz, FLPairSelfCoeff{0.0, 3.0}}, {3uz, FLPairSelfCoeff{0.0, 3.0}}};
    ff.bonds = {{1uz, FLBondCoeff{350.0, 2.0}}, {2uz, FLBondCoeff{45.0, 2.0}}, {3uz, FLBondCoeff{4.0, 2.0}}};

    const FLState initState = FLForceFieldEvaluator::makeInitialState(data, ff);
    const std::array<EinsteinTypeEntry, 3> types24 = {
        EinsteinTypeEntry{1uz, 8uz, 1.00794, 23.5, 0.076},
        EinsteinTypeEntry{2uz, 8uz, 12.0107, 52.5, 0.034},
        EinsteinTypeEntry{3uz, 8uz, 47.867, 74.5, 0.024},
    };
    const FLEinsteinAnchor anchor24 =
        FLEinsteinAnchor::fromStateAndTypeTable(initState, types24, 1uz, data.cell.volume());

    FLSwitchingSettings csvrCfg{};
    csvrCfg.temperatureK = 300.0;
    csvrCfg.dtFs = 1.0;
    csvrCfg.tauThermostatFs = 25.0;
    csvrCfg.endpointEquilibrationSteps = 10000uz;
    csvrCfg.switchStepsEach = 150uz;
    csvrCfg.seed = 31415926ull;
    csvrCfg.monitorStride = 10uz;
    csvrCfg.runPostSwitchQuench = false;
    csvrCfg.thermostat = FLThermostatKind::GlobalCSVR;
    csvrCfg.model = std::string(kBaselineCsvrModelId);

    FLForceFieldEvaluator csvrEval(data, ff, 0.5, 1uz);
    FLState stCsvr = initState;
    const FLSwitchingRunOutput csvrOut = runFixedCellSwitching(stCsvr, csvrEval, anchor24, csvrCfg);
    ASSERT_TRUE(csvrOut.lambda1Endpoint.has_value());
    double maxCsvrTypeSkew = 0.0;
    for (double ratio : csvrOut.lambda1Endpoint->byTypeRatio)
    {
      maxCsvrTypeSkew = std::max(maxCsvrTypeSkew, std::abs(ratio - 1.0));
    }
    EXPECT_GT(maxCsvrTypeSkew, 0.30);

    FLSwitchingSettings langCfg = csvrCfg;
    langCfg.thermostat = FLThermostatKind::ProjectedLangevin;
    langCfg.model = std::string(kProjectedLangevinModelId);

    FLForceFieldEvaluator cpuEval(data, ff, 0.5, 1uz);
    FLState stCpu = initState;
    const FLSwitchingRunOutput cpuOut = runFixedCellSwitching(stCpu, cpuEval, anchor24, langCfg);

    EXPECT_TRUE(cpuOut.comCheck.passCOM);
    EXPECT_LT(cpuOut.comCheck.maxEveryStepCOMDriftA, 1.0e-12);
    ASSERT_TRUE(cpuOut.lambda1Endpoint.has_value());
    EXPECT_NEAR(cpuOut.lambda1Endpoint->totalRatio, 1.0, 0.04);
    for (double ratio : cpuOut.lambda1Endpoint->byTypeRatio)
    {
      EXPECT_NEAR(ratio, 1.0, 0.08);
    }

    if (isCudaGpuAvailable())
    {
      FLForceFieldEvaluator gpuEval(data, ff, 0.5, 1uz);
      attachCudaForceFieldBackend(gpuEval);
      FLState stGpu = initState;
      FLSwitchingSettings gpuCfg = langCfg;
      gpuCfg.useGPU = true;
      const FLSwitchingRunOutput gpuOut = runFixedCellSwitching(stGpu, gpuEval, anchor24, gpuCfg);

      EXPECT_TRUE(gpuOut.comCheck.passCOM);
      EXPECT_LT(gpuOut.comCheck.maxEveryStepCOMDriftA, 1.0e-12);
      EXPECT_NEAR(gpuOut.analysis.fCorrectedKJMolAtom, cpuOut.analysis.fCorrectedKJMolAtom, 1.0e-10);
      ASSERT_TRUE(gpuOut.lambda1Endpoint.has_value());
      EXPECT_NEAR(gpuOut.lambda1Endpoint->totalRatio, cpuOut.lambda1Endpoint->totalRatio, 1.0e-10);
    }
  }
}

TEST(FrenkelLadd, cpu_multithreaded_microtile_force_only_and_pure_nve_equivalence)
{
  using namespace FrenkelLadd;

  // 1. Non-multiple-of-4 atom count (N = 13) in a shifted-origin triclinic cell across 1T, 4T, and 16T:
  // verifies force-only (computeEnergy = false) vs full evaluation and multi-threaded Pure NVE trajectory agreement.
  {
    FLLammpsDataFile data{};
    data.atomTypes = 2uz;
    data.bondTypes = 1uz;
    data.angleTypes = 2uz;
    data.dihedralTypes = 1uz;
    data.improperTypes = 1uz;
    data.cell = FLCell(double3(4.0, -3.0, 2.0), 18.0, 19.0, 20.0, 1.5, -1.0, 0.8);
    data.masses = {{1uz, 12.011}, {2uz, 15.999}};

    const std::array<double3, 13> fracCoords = {
        double3(0.18, 0.20, 0.22), double3(0.26, 0.22, 0.24), double3(0.33, 0.30, 0.23), double3(0.41, 0.31, 0.31),
        double3(0.25, 0.13, 0.31), double3(0.55, 0.25, 0.25), double3(0.72, 0.28, 0.27), double3(0.15, 0.62, 0.35),
        double3(0.38, 0.66, 0.38), double3(0.68, 0.64, 0.42), double3(0.22, 0.35, 0.72), double3(0.52, 0.48, 0.74),
        double3(0.84, 0.81, 0.79)};
    for (std::size_t i = 0; i < 13; ++i)
    {
      const std::size_t id = i + 1uz;
      const std::size_t tp = (i < 8uz) ? 1uz : 2uz;
      data.atoms.push_back(FLAtomRecord{id, 1uz, tp, 0.0, data.cell.toCartesian(fracCoords[i]), int3(0, 0, 0)});
    }
    data.bonds = {{1uz, 1uz, {1uz, 2uz}}, {2uz, 1uz, {2uz, 3uz}}, {3uz, 1uz, {3uz, 4uz}}, {4uz, 1uz, {2uz, 5uz}}};
    data.angles = {{1uz, 1uz, {1uz, 2uz, 3uz}}, {2uz, 2uz, {3uz, 2uz, 5uz}}, {3uz, 1uz, {2uz, 3uz, 4uz}}};
    data.dihedrals = {{1uz, 1uz, {1uz, 2uz, 3uz, 4uz}}};
    data.impropers = {
        {1uz, 1uz, {2uz, 1uz, 3uz, 5uz}}, {2uz, 1uz, {2uz, 3uz, 5uz, 1uz}}, {3uz, 1uz, {2uz, 5uz, 1uz, 3uz}}};

    FLForceFieldParameters ff{};
    ff.cutoffA = 6.5;
    ff.geometricMixing = true;
    ff.shiftPotential = true;
    ff.tailCorrection = false;
    ff.masses = data.masses;
    ff.pairSelf = {{1uz, FLPairSelfCoeff{0.085, 3.35}}, {2uz, FLPairSelfCoeff{0.115, 2.95}}};
    ff.bonds = {{1uz, FLBondCoeff{280.0, 1.52}}};
    ff.angles = {{1uz, FLAngleCoeff{FLAngleStyle::CosinePeriodic, 75.0, 1.0, 0.0, 0.0, 3}},
                 {2uz, FLAngleCoeff{FLAngleStyle::Fourier, 60.0, 1.0, 0.5, 0.25, 1}}};
    ff.dihedrals = {{1uz, FLDihedralCoeff{4.5, -1, 2}}};
    ff.impropers = {{1uz, FLImproperCoeff{12.0, 1.0, -1.0, 0.5, 0}}};

    const FLState initState = FLForceFieldEvaluator::makeInitialState(data, ff);
    FLForceFieldEvaluator eval1(data, ff, 1.2, 1uz);
    const FLEvaluationResult refFull = eval1.evaluate(initState, true);

    for (std::size_t th : {1uz, 4uz, 16uz})
    {
      FLForceFieldEvaluator evalT(data, ff, 1.2, th);
      FLEvaluationResult resFull{};
      FLEvaluationResult resForceOnly{};
      evalT.evaluateInto(initState, resFull, true, true);
      evalT.evaluateInto(initState, resForceOnly, false, false);

      EXPECT_NEAR(resFull.energy.pe, refFull.energy.pe, 1.0e-12);
      for (std::size_t k = 0; k < 6; ++k)
      {
        EXPECT_NEAR(resFull.pressureAtm[k], refFull.pressureAtm[k], 1.0e-10);
      }
      for (std::size_t s = 0; s < initState.atoms.size(); ++s)
      {
        const double3 dFull = resFull.forcesBySlot[s] - refFull.forcesBySlot[s];
        const double3 dFast = resForceOnly.forcesBySlot[s] - refFull.forcesBySlot[s];
        EXPECT_LT(std::max({std::abs(dFull.x), std::abs(dFull.y), std::abs(dFull.z)}), 1.0e-12);
        EXPECT_LT(std::max({std::abs(dFast.x), std::abs(dFast.y), std::abs(dFast.z)}), 1.0e-12);
      }
    }

    FLState stNve1 = initState;
    FLState stNve16 = initState;
    FLForceFieldEvaluator nveEval1(data, ff, 1.2, 1uz);
    FLForceFieldEvaluator nveEval16(data, ff, 1.2, 16uz);
    const FLPureNVEBenchmarkResult r1 = runPureNVEFixedCell(stNve1, nveEval1, 80uz, 250.0, 0.5, 29511404ull);
    const FLPureNVEBenchmarkResult r16 = runPureNVEFixedCell(stNve16, nveEval16, 80uz, 250.0, 0.5, 29511404ull);

    EXPECT_NEAR(r1.initialPEKcalMol + r1.initialKEKcalMol, r16.initialPEKcalMol + r16.initialKEKcalMol, 1.0e-12);
    EXPECT_NEAR(r1.finalPEKcalMol + r1.finalKEKcalMol, r16.finalPEKcalMol + r16.finalKEKcalMol, 1.0e-9);
    for (std::size_t id = 1; id <= 13; ++id)
    {
      EXPECT_LT((stNve1.unwrappedPositionById(id) - stNve16.unwrappedPositionById(id)).length(), 1.0e-10);
    }
  }

  // 2. 7,680-atom R2-P supercell 16-thread micro-tile force-only vs 1-thread full evaluation gate
  const auto rootOpt = findReferenceArchiveRoot();
  if (rootOpt.has_value())
  {
    const std::filesystem::path pair1Dir = *rootOpt / "case" / "pair1";
    FLLammpsDataFile swData = readLammpsDataFile(pair1Dir / "switching_reference.data");
    const FLDumpFrame springDump = readLammpsDumpFrame(pair1Dir / "spring_reference.dump");
    applyDumpCoordinatesAndImages(swData, springDump);
    const FLForceFieldParameters ff =
        readLammpsForceFieldFiles(pair1Dir / "forcefield.styles.in", pair1Dir / "forcefield.coefficients.in");
    const FLState st7680 = FLForceFieldEvaluator::makeInitialState(swData, ff);

    FLForceFieldEvaluator eval1(swData, ff, 2.0, 1uz);
    FLForceFieldEvaluator eval16(swData, ff, 2.0, 16uz);
    const FLEvaluationResult ref1 = eval1.evaluate(st7680, true);
    FLEvaluationResult full16{};
    FLEvaluationResult fast16{};
    eval16.evaluateInto(st7680, full16, true, true);
    eval16.evaluateInto(st7680, fast16, false, false);

    EXPECT_NEAR(full16.energy.pe, ref1.energy.pe, 1.0e-10);
    double maxDiffFull = 0.0;
    double maxDiffFast = 0.0;
    for (std::size_t s = 0; s < st7680.atoms.size(); ++s)
    {
      const double3 df = full16.forcesBySlot[s] - ref1.forcesBySlot[s];
      const double3 dq = fast16.forcesBySlot[s] - ref1.forcesBySlot[s];
      maxDiffFull = std::max({maxDiffFull, std::abs(df.x), std::abs(df.y), std::abs(df.z)});
      maxDiffFast = std::max({maxDiffFast, std::abs(dq.x), std::abs(dq.y), std::abs(dq.z)});
    }
    EXPECT_LT(maxDiffFull, 1.0e-11);
    EXPECT_LT(maxDiffFast, 1.0e-11);
    for (std::size_t k = 0; k < 6; ++k)
    {
      EXPECT_NEAR(full16.pressureAtm[k], ref1.pressureAtm[k], 1.0e-8);
    }
  }
}

TEST(FrenkelLadd, cuda_gpu_dual_list_multiblock_postforce_and_graph_pure_nve)
{
  using namespace FrenkelLadd;

  if (!isCudaGpuAvailable())
  {
    GTEST_SKIP() << "CUDA GPU unavailable: " << cudaGpuStatusString();
  }

  // Build a 300-atom (> 2 x 128-thread post-force blocks, non-multiple of 8: 300 % 8 == 4) triclinic lattice of
  // 75 bonded 4-atom star molecules (sp2 centers with 3-axis improper groups + harmonic bonds + angles) + LJ,
  // with skin = 2.0 A (>= 1.2 A so GPU dual-list pruning is active) and >= 140 steps (>= 64-step CUDA Graph batch).
  FLLammpsDataFile data{};
  data.atomTypes = 2uz;
  data.bondTypes = 1uz;
  data.angleTypes = 1uz;
  data.improperTypes = 1uz;
  data.cell = FLCell(double3(-2.0, 1.5, 0.5), 32.0, 32.0, 24.0, 1.2, -0.8, 0.6);
  data.masses = {{1uz, 12.011}, {2uz, 1.008}};

  std::size_t nextAtomId = 1uz;
  std::size_t nextBondId = 1uz;
  std::size_t nextAngleId = 1uz;
  std::size_t nextImpId = 1uz;
  for (std::size_t ix = 0; ix < 5; ++ix)
  {
    for (std::size_t iy = 0; iy < 5; ++iy)
    {
      for (std::size_t iz = 0; iz < 3; ++iz)
      {
        const double3 c =
            data.cell.toCartesian(double3((static_cast<double>(ix) + 0.5) / 5.0, (static_cast<double>(iy) + 0.5) / 5.0,
                                          (static_cast<double>(iz) + 0.5) / 3.0));
        const std::size_t idC = nextAtomId++;
        const std::size_t id1 = nextAtomId++;
        const std::size_t id2 = nextAtomId++;
        const std::size_t id3 = nextAtomId++;
        data.atoms.push_back(FLAtomRecord{idC, 1uz, 1uz, 0.0, c});
        data.atoms.push_back(FLAtomRecord{id1, 1uz, 2uz, 0.0, c + double3(1.10, 0.0, 0.03)});
        data.atoms.push_back(FLAtomRecord{id2, 1uz, 2uz, 0.0, c + double3(-0.55, 0.9526, -0.02)});
        data.atoms.push_back(FLAtomRecord{id3, 1uz, 2uz, 0.0, c + double3(-0.55, -0.9526, 0.01)});

        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {idC, id1}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {idC, id2}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {idC, id3}});

        data.angles.push_back(FLBondedRecord{nextAngleId++, 1uz, {id1, idC, id2}});
        data.angles.push_back(FLBondedRecord{nextAngleId++, 1uz, {id2, idC, id3}});
        data.angles.push_back(FLBondedRecord{nextAngleId++, 1uz, {id3, idC, id1}});

        data.impropers.push_back(FLBondedRecord{nextImpId++, 1uz, {idC, id1, id2, id3}});
        data.impropers.push_back(FLBondedRecord{nextImpId++, 1uz, {idC, id2, id3, id1}});
        data.impropers.push_back(FLBondedRecord{nextImpId++, 1uz, {idC, id3, id1, id2}});
      }
    }
  }

  FLForceFieldParameters ff{};
  ff.cutoffA = 7.5;
  ff.geometricMixing = true;
  ff.shiftPotential = true;
  ff.tailCorrection = false;
  ff.masses = data.masses;
  ff.pairSelf = {{1uz, FLPairSelfCoeff{0.070, 3.40}}, {2uz, FLPairSelfCoeff{0.020, 2.50}}};
  ff.bonds = {{1uz, FLBondCoeff{320.0, 1.10}}};
  ff.angles = {{1uz, FLAngleCoeff{FLAngleStyle::CosinePeriodic, 60.0, -1.0, 0.0, 0.0, 3}}};
  ff.impropers = {{1uz, FLImproperCoeff{2.0, 1.0, -1.0, 0.0, 0}}};

  const FLState initState = FLForceFieldEvaluator::makeInitialState(data, ff);

  // 1. Pure NVE with dual-list pruning (skin = 2.0 A) and 64-step CUDA Graph + fused double half-kick (150 steps)
  {
    FLForceFieldEvaluator cpuEval(data, ff, 2.0, 4uz);
    FLForceFieldEvaluator gpuEval(data, ff, 2.0, 1uz);
    attachCudaForceFieldBackend(gpuEval);

    FLState stCpu = initState;
    FLState stGpu = initState;
    const FLPureNVEBenchmarkResult rCpu = runPureNVEFixedCell(stCpu, cpuEval, 150uz, 300.0, 0.5, 77777ull);
    const FLPureNVEBenchmarkResult rGpu = runPureNVEFixedCellGpuResident(stGpu, gpuEval, 150uz, 300.0, 0.5, 77777ull);

    EXPECT_NEAR(rGpu.initialPEKcalMol, rCpu.initialPEKcalMol, 1.0e-10);
    EXPECT_NEAR(rGpu.initialKEKcalMol, rCpu.initialKEKcalMol, 1.0e-12);
    EXPECT_NEAR(rGpu.finalPEKcalMol + rGpu.finalKEKcalMol, rCpu.finalPEKcalMol + rCpu.finalKEKcalMol, 1.0e-5);
    EXPECT_NEAR(rGpu.finalPEKcalMol, rCpu.finalPEKcalMol, 1.0e-4);
  }

  // 2. Multi-block post-force + 64-step CUDA Graph switching equivalence for GlobalCSVR and ProjectedLangevin
  const std::array<EinsteinTypeEntry, 2> types2 = {
      EinsteinTypeEntry{1uz, 75uz, 12.011, 55.0, 0.032},
      EinsteinTypeEntry{2uz, 225uz, 1.008, 25.0, 0.070},
  };
  const FLEinsteinAnchor anchor = FLEinsteinAnchor::fromStateAndTypeTable(initState, types2, 1uz, data.cell.volume());

  for (const bool useLang : {false, true})
  {
    FLSwitchingSettings cfg{};
    cfg.temperatureK = 300.0;
    cfg.dtFs = 0.5;
    cfg.tauThermostatFs = 50.0;
    cfg.endpointEquilibrationSteps = 20uz;
    cfg.switchStepsEach = 55uz;  // totalSteps = 150 >= 2 * 64 graph batches + 22 remainder steps
    cfg.seed = 88888ull;
    cfg.monitorStride = 15uz;
    cfg.runPostSwitchQuench = false;
    cfg.thermostat = useLang ? FLThermostatKind::ProjectedLangevin : FLThermostatKind::GlobalCSVR;
    cfg.model = std::string(useLang ? kProjectedLangevinModelId : kBaselineCsvrModelId);

    FLForceFieldEvaluator cpuEval(data, ff, 2.0, 4uz);
    FLState stCpu = initState;
    const FLSwitchingRunOutput outCpu = runFixedCellSwitching(stCpu, cpuEval, anchor, cfg);

    FLForceFieldEvaluator gpuEval(data, ff, 2.0, 1uz);
    attachCudaForceFieldBackend(gpuEval);
    FLState stGpu = initState;
    FLSwitchingSettings gpuCfg = cfg;
    gpuCfg.useGPU = true;
    const FLSwitchingRunOutput outGpu = runFixedCellSwitchingGpuResident(stGpu, gpuEval, anchor, gpuCfg);

    EXPECT_TRUE(outGpu.comCheck.passCOM);
    EXPECT_LT(outGpu.comCheck.maxEveryStepCOMDriftA, 1.0e-11);
    EXPECT_LT(outGpu.comCheck.maxResidualForceNormKcalMolA, 1.0e-9);
    EXPECT_NEAR(outGpu.analysis.fCorrectedKJMolAtom, outCpu.analysis.fCorrectedKJMolAtom, 1.0e-5);
  }
}

TEST(FrenkelLadd, workflow_gpu_resident_fire_lbfgs_nph_msd_and_full_pipeline)
{
  using namespace FrenkelLadd;

  if (!isCudaGpuAvailable())
  {
    GTEST_SKIP() << "CUDA GPU unavailable: " << cudaGpuStatusString();
  }

  // Build a 3D periodic cross-linked 686-atom (7x7x7 BCC-like 2-atom basis, 686 % 8 == 6 partial warp, 6 multi-SM
  // blocks) triclinic framework with zero floppy dangling modes, covalent bonds (< 3.0 A) crossing all periodic
  // boundaries, and dual-list skin >= 1.2 A.
  FLLammpsDataFile data{};
  data.atomTypes = 2uz;
  data.bondTypes = 2uz;
  data.angleTypes = 1uz;
  data.cell = FLCell(double3(0.0, 0.0, 0.0), 16.8, 16.8, 16.8, 0.5, -0.3, 0.25);
  data.masses = {{1uz, 28.085}, {2uz, 15.999}};

  std::mt19937_64 pertRng(20261230ull);
  std::normal_distribution<double> noise(0.0, 0.045);

  auto gridNodeId = [](std::size_t ix, std::size_t iy, std::size_t iz) -> std::size_t
  { return 1uz + 2uz * ((ix * 7uz + iy) * 7uz + iz); };

  for (std::size_t ix = 0; ix < 7; ++ix)
  {
    for (std::size_t iy = 0; iy < 7; ++iy)
    {
      for (std::size_t iz = 0; iz < 7; ++iz)
      {
        const double3 sNode((static_cast<double>(ix) + 0.01) / 7.0, (static_cast<double>(iy) + 0.02) / 7.0,
                            (static_cast<double>(iz) + 0.015) / 7.0);
        const double3 sBody((static_cast<double>(ix) + 0.51) / 7.0, (static_cast<double>(iy) + 0.52) / 7.0,
                            (static_cast<double>(iz) + 0.515) / 7.0);
        const double3 rNode = data.cell.toCartesian(sNode);
        const double3 rBody = data.cell.toCartesian(sBody);
        auto jitter = [&]() { return double3(noise(pertRng), noise(pertRng), noise(pertRng)); };
        const std::size_t idA = gridNodeId(ix, iy, iz);
        const std::size_t idB = idA + 1uz;
        FLAtomRecord recA{idA, 1uz, 1uz, 0.0, rNode + jitter(), int3(0, 0, 0)};
        FLAtomRecord recB{idB, 1uz, 2uz, 0.0, rBody + jitter(), int3(0, 0, 0)};
        data.cell.wrapPositionAndUpdateImage(recA.position, recA.image);
        data.cell.wrapPositionAndUpdateImage(recB.position, recB.image);
        data.atoms.push_back(recA);
        data.atoms.push_back(recB);
      }
    }
  }

  std::size_t nextBondId = 1uz;
  std::size_t nextAngleId = 1uz;
  for (std::size_t ix = 0; ix < 7; ++ix)
  {
    for (std::size_t iy = 0; iy < 7; ++iy)
    {
      for (std::size_t iz = 0; iz < 7; ++iz)
      {
        const std::size_t id0 = gridNodeId(ix, iy, iz);
        const std::size_t idB = id0 + 1uz;
        const std::size_t idX = gridNodeId((ix + 1) % 7, iy, iz);
        const std::size_t idY = gridNodeId(ix, (iy + 1) % 7, iz);
        const std::size_t idZ = gridNodeId(ix, iy, (iz + 1) % 7);
        const std::size_t idXYZ = gridNodeId((ix + 1) % 7, (iy + 1) % 7, (iz + 1) % 7);
        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {id0, idX}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {id0, idY}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 1uz, {id0, idZ}});
        // 4 tetrahedral cross-links on body-center atom idB (~2.08 A < 3.0 A) so every atom is stiff in 3D:
        data.bonds.push_back(FLBondedRecord{nextBondId++, 2uz, {idB, id0}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 2uz, {idB, idX}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 2uz, {idB, idY}});
        data.bonds.push_back(FLBondedRecord{nextBondId++, 2uz, {idB, idXYZ}});
        data.angles.push_back(FLBondedRecord{nextAngleId++, 1uz, {idX, id0, idY}});
        data.angles.push_back(FLBondedRecord{nextAngleId++, 1uz, {idY, id0, idZ}});
      }
    }
  }

  FLForceFieldParameters ff{};
  ff.cutoffA = 4.2;
  ff.geometricMixing = true;
  ff.shiftPotential = true;
  ff.tailCorrection = false;
  ff.masses = data.masses;
  ff.pairSelf = {{1uz, FLPairSelfCoeff{0.045, 2.10}}, {2uz, FLPairSelfCoeff{0.035, 1.85}}};
  ff.bonds = {{1uz, FLBondCoeff{180.0, 2.40}}, {2uz, FLBondCoeff{220.0, 2.08}}};
  ff.angles = {{1uz, FLAngleCoeff{FLAngleStyle::CosinePeriodic, 45.0, 1.0, 0.0, 0.0, 4}}};

  const FLState perturbedState = FLForceFieldEvaluator::makeInitialState(data, ff);

  // 1. CPU FIRE vs GPU-resident FIRE vs CPU L-BFGS vs GPU L-BFGS fixed-cell minimization agreement
  FLState stCpuFire = perturbedState;
  FLState stGpuFire = perturbedState;
  FLState stCpuLbfgs = perturbedState;
  FLState stGpuLbfgs = perturbedState;

  FLForceFieldEvaluator cpuEval(data, ff, 1.3, 4uz);
  FLForceFieldEvaluator gpuEval(data, ff, 1.3, 1uz);
  attachCudaForceFieldBackend(gpuEval);

  const FLMinimizationSummary sumCpuFire = minimizeFixedCellFIRE(stCpuFire, cpuEval, 0.0, 1.0e-3, 0.05, 2500, 25000);
  const FLMinimizationSummary sumGpuFire = minimizeFixedCellFIRE(stGpuFire, gpuEval, 0.0, 1.0e-3, 0.05, 2500, 25000);
  const FLMinimizationSummary sumCpuLbfgs = minimizeFixedCellLBFGS(stCpuLbfgs, cpuEval, 0.0, 1.0e-3, 0.05, 600, 6000);
  const FLMinimizationSummary sumGpuLbfgs = minimizeFixedCellLBFGS(stGpuLbfgs, gpuEval, 0.0, 1.0e-3, 0.05, 600, 6000);

  EXPECT_TRUE(sumCpuFire.converged);
  EXPECT_TRUE(sumGpuFire.converged);
  EXPECT_TRUE(sumCpuLbfgs.converged);
  EXPECT_TRUE(sumGpuLbfgs.converged);
  EXPECT_EQ(sumGpuFire.optimizer, "fire_cuda_gpu");
  EXPECT_EQ(sumGpuLbfgs.optimizer, "lbfgs_cuda_gpu");
  EXPECT_LT(sumGpuFire.maxAtomForceNormKcalMolA, 1.0e-3);
  EXPECT_LT(sumGpuLbfgs.maxAtomForceNormKcalMolA, 1.0e-3);
  EXPECT_NEAR(sumGpuFire.finalPEKcalMol, sumCpuFire.finalPEKcalMol, 1.0e-4);
  EXPECT_NEAR(sumGpuLbfgs.finalPEKcalMol, sumCpuLbfgs.finalPEKcalMol, 1.0e-4);
  EXPECT_NEAR(sumGpuLbfgs.finalPEKcalMol, sumGpuFire.finalPEKcalMol, 1.0e-3);
  EXPECT_LT(sumGpuLbfgs.evaluations, sumGpuFire.evaluations);

  // 2. GPU-resident Triclinic NPH + GPU-resident Quench + GPU-resident MSD thermal preparation
  {
    FLLammpsDataFile relaxedData = data;
    relaxedData.cell = stGpuLbfgs.cell;
    relaxedData.atoms = stGpuLbfgs.atoms;

    FLThermalPreparationSettings prepCpu{};
    prepCpu.temperatureK = 200.0;
    prepCpu.dtFs = 0.5;
    prepCpu.tauThermostatFs = 50.0;
    prepCpu.tauBarostatFs = 500.0;
    prepCpu.nptEquilibrationSteps = 40uz;
    prepCpu.nptAveragingSteps = 80uz;
    prepCpu.msdEquilibrationSteps = 40uz;
    prepCpu.msdAveragingSteps = 100uz;
    prepCpu.sampleIntervalSteps = 10uz;
    prepCpu.nptBlockSteps = 40uz;
    prepCpu.seed = 314159ull;
    prepCpu.numThreads = 4uz;
    prepCpu.useGPU = false;
    prepCpu.optimizer = FLOptimizerKind::FIRE;

    FLThermalPreparationSettings prepGpu = prepCpu;
    prepGpu.useGPU = true;

    const FLThermalPreparationOutput outPrepCpu = prepareThermalCellAndSprings(relaxedData, ff, prepCpu);
    const FLThermalPreparationOutput outPrepGpu = prepareThermalCellAndSprings(relaxedData, ff, prepGpu);

    EXPECT_NEAR(outPrepGpu.meanCellDeterminantVolumeA3, outPrepCpu.meanCellDeterminantVolumeA3, 5.0e-2);
    EXPECT_NEAR(outPrepGpu.meanNptTemperatureK, outPrepCpu.meanNptTemperatureK, 5.0e-2);
    EXPECT_LT(outPrepGpu.anchorRestoreMaxAbsDiffA, 1.0e-12);
    ASSERT_EQ(outPrepGpu.springsFromMSD.size(), 2uz);
    for (std::size_t k = 0; k < 2; ++k)
    {
      EXPECT_GT(outPrepGpu.springsFromMSD[k].msdA2, 0.0);
      EXPECT_GT(outPrepGpu.springsFromMSD[k].springKcalMolA2, 0.0);
      EXPECT_NEAR(outPrepGpu.springsFromMSD[k].msdA2, outPrepCpu.springsFromMSD[k].msdA2, 1.0e-3);
    }
  }

  // 3. End-to-end FrenkelLaddDriver Mode::FullPipeline on reference archive (short smoke schedule on GPU)
  if (const auto rootOpt = findReferenceArchiveRoot(); rootOpt.has_value())
  {
    const std::filesystem::path root = *rootOpt;
    const std::filesystem::path tmpPipeDir = std::filesystem::temp_directory_path() / "raspa3_fl_fullpipeline_gpu_ut";
    std::filesystem::remove_all(tmpPipeDir);

    const nlohmann::json flCfg = {
        {"Mode", "FullPipeline"},
        {"DataFile", (root / "case" / "static" / "minimum.data").string()},
        {"StylesFile", (root / "case" / "static" / "forcefield.styles.in").string()},
        {"CoefficientsFile", (root / "case" / "static" / "forcefield.coefficients.in").string()},
        {"OutputDirectory", tmpPipeDir.string()},
        {"RunZeroKelvinRelaxation", false},
        {"RunExplicitReplication", true},
        {"RunPostSwitchQuench", true},
        {"Device", "GPU"},
        {"Threads", 4},
        {"Thermostat", "ProjectedLangevin"},
        {"Optimizer", "LBFGS"},
        {"Temperature", 300.0},
        {"TimeStepFs", 1.0},
        {"NPTDurationPsEach", 0.04},
        {"MSDDurationPsEach", 0.04},
        {"EndpointEquilibrationPs", 0.02},
        {"SwitchDurationPsEach", 0.08},
        {"Seed", 29511404}};

    FrenkelLaddDriver drv(FrenkelLaddDriver::parseSettingsJson(flCfg, root));
    drv.run();

    ASSERT_TRUE(drv.resultJson.contains("pipeline"));
    const nlohmann::json& pipe = drv.resultJson.at("pipeline");
    ASSERT_TRUE(pipe.contains("geometry"));
    ASSERT_TRUE(pipe.contains("workflow_timings_sec"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipeDir / "pair1" / "geometry.json"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipeDir / "pair1" / "numerical.json"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipeDir / "pair1" / "post_switch_quenched.data"));
    EXPECT_FALSE(pipe["geometry"]["post_switch_quenched"]["contact_flag"].get<bool>());
    EXPECT_TRUE(pipe["geometry"]["basin_preserved"].get<bool>());
    EXPECT_FALSE(drv.resultJson["validated_F"].get<bool>());

    std::filesystem::remove_all(tmpPipeDir);
  }
}

TEST(FrenkelLadd, cif_uff4mof_default_r2p_oracle_symmetry_and_full_pipeline)
{
  using namespace FrenkelLadd;

  constexpr double kRadToDeg = 180.0 / std::numbers::pi;
  auto cellToCifLengthsAngles = [&](const FLCell& c) -> std::array<double, 6>
  {
    const double a = c.lx;
    const double b = std::sqrt(c.xy * c.xy + c.ly * c.ly);
    const double cLen = std::sqrt(c.xz * c.xz + c.yz * c.yz + c.lz * c.lz);
    const double cosGamma = std::clamp(c.xy / b, -1.0, 1.0);
    const double cosBeta = std::clamp(c.xz / cLen, -1.0, 1.0);
    const double cosAlpha = std::clamp((c.xy * c.xz + c.ly * c.yz) / (b * cLen), -1.0, 1.0);
    return {
        a, b, cLen, std::acos(cosAlpha) * kRadToDeg, std::acos(cosBeta) * kRadToDeg, std::acos(cosGamma) * kRadToDeg};
  };

  // 1. Coordinate-only TiCo2_3c-1_sit (960 atoms) CIF + default UFF4MOF + dry_fit.json exact oracle check
  if (const auto rootOpt = findReferenceArchiveRoot(); rootOpt.has_value())
  {
    const std::filesystem::path root = *rootOpt;
    const FLLammpsDataFile refData = readLammpsDataFile(root / "case" / "static" / "start.data");
    const FLForceFieldParameters refFF = readLammpsForceFieldFiles(
        root / "case" / "static" / "forcefield.styles.in", root / "case" / "static" / "forcefield.coefficients.in");
    FLForceFieldEvaluator refEval(refData, refFF, 0.0, 4uz);
    const FLState refState = FLForceFieldEvaluator::makeInitialState(refData, refFF);
    const FLEvaluationResult refRes = refEval.evaluate(refState);

    // Build a pure coordinate-only crystallographic CIF (zero _geom_bond_* and zero _atom_site_description labels!)
    const auto [aLen, bLen, cLen, alphaDeg, betaDeg, gammaDeg] = cellToCifLengthsAngles(refData.cell);
    auto elementForMass = [](double massU) -> std::string_view
    {
      if (std::abs(massU - 1.00794) < 1.0e-2) return "H";
      if (std::abs(massU - 12.0107) < 1.0e-2) return "C";
      if (std::abs(massU - 15.9994) < 1.0e-2) return "O";
      if (std::abs(massU - 47.867) < 1.0e-2) return "Ti";
      if (std::abs(massU - 58.933195) < 1.0e-2) return "Co";
      return "C";
    };

    std::vector<FLAtomRecord> sortedAtoms = refData.atoms;
    std::ranges::sort(sortedAtoms, [](const FLAtomRecord& x, const FLAtomRecord& y) { return x.id < y.id; });

    std::ostringstream cifOut;
    std::print(cifOut, "data_TiCo2_3c_1_sit\n");
    std::print(cifOut, "_cell_length_a {:.17g}\n_cell_length_b {:.17g}\n_cell_length_c {:.17g}\n", aLen, bLen, cLen);
    std::print(cifOut, "_cell_angle_alpha {:.17g}\n_cell_angle_beta {:.17g}\n_cell_angle_gamma {:.17g}\n", alphaDeg,
               betaDeg, gammaDeg);
    std::print(cifOut, "_symmetry_space_group_name_H-M 'P 1'\n");
    std::print(cifOut,
               "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_"
               "fract_z\n");
    for (const FLAtomRecord& atom : sortedAtoms)
    {
      const std::string_view el = elementForMass(refData.masses.at(atom.type));
      const double3 ru = refData.cell.unwrapPosition(atom.position, atom.image);
      const double3 s = refData.cell.toFractional(ru);
      std::print(cifOut, "{}{} {} {:.17g} {:.17g} {:.17g}\n", el, atom.id, el, s.x - std::floor(s.x),
                 s.y - std::floor(s.y), s.z - std::floor(s.z));
    }

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "raspa3_fl_cif_oracle_ut";
    std::filesystem::remove_all(tmpDir);
    std::filesystem::create_directories(tmpDir);
    const std::filesystem::path cifPath = tmpDir / "TiCo2_3c-1_sit.cif";
    {
      std::ofstream out(cifPath);
      out << cifOut.str();
    }

    FLCifBuildOptions buildOpts{};
    buildOpts.forceFieldName = "UFF4MOF";
    {
      std::ifstream fitIn(root / "case" / "dry_fit.json");
      buildOpts.overrides = nlohmann::json::parse(fitIn);
    }
    const FLCifBuildResult cifBuilt = buildFrameworkFromCIF(cifPath, buildOpts);

    ASSERT_EQ(cifBuilt.data.atoms.size(), 960uz);
    EXPECT_EQ(cifBuilt.data.atomTypes, 6uz);
    EXPECT_EQ(cifBuilt.data.bonds.size(), 1224uz);
    EXPECT_EQ(cifBuilt.data.angles.size(), 2376uz);
    EXPECT_EQ(cifBuilt.data.dihedrals.size(), 2304uz);
    EXPECT_EQ(cifBuilt.data.impropers.size(), 1296uz);

    FLForceFieldEvaluator cifEval(cifBuilt.data, cifBuilt.ffParams, 0.0, 4uz);
    const FLState cifState = FLForceFieldEvaluator::makeInitialState(cifBuilt.data, cifBuilt.ffParams);
    const FLEvaluationResult cifRes = cifEval.evaluate(cifState);

    EXPECT_NEAR(cifRes.energy.ebond, refRes.energy.ebond, 1.0e-8);
    EXPECT_NEAR(cifRes.energy.eangle, refRes.energy.eangle, 1.0e-8);
    EXPECT_NEAR(cifRes.energy.edihed, refRes.energy.edihed, 1.0e-9);
    EXPECT_NEAR(cifRes.energy.eimp, refRes.energy.eimp, 1.0e-9);
    EXPECT_NEAR(cifRes.energy.evdwl, refRes.energy.evdwl, 1.0e-9);
    EXPECT_NEAR(cifRes.energy.pe, refRes.energy.pe, 1.0e-8);
    for (std::size_t k = 0; k < 6; ++k)
    {
      EXPECT_NEAR(cifRes.pressureAtm[k], refRes.pressureAtm[k], 1.0e-6);
    }
    double maxForceDiff = 0.0;
    for (std::size_t id = 1; id <= 960; ++id)
    {
      const double3 df =
          cifRes.forcesBySlot[cifState.slotForAtomId(id)] - refRes.forcesBySlot[refState.slotForAtomId(id)];
      maxForceDiff = std::max({maxForceDiff, std::abs(df.x), std::abs(df.y), std::abs(df.z)});
    }
    EXPECT_LT(maxForceDiff, 1.0e-8);

    // Verify FrenkelLaddDriver SinglePoint accepting DataFile=".cif" + FitFile directly on GPU (when available) or CPU
    const nlohmann::json drvCfg = {{"Mode", "SinglePoint"},
                                   {"DataFile", cifPath.string()},
                                   {"ForceField", "UFF4MOF"},
                                   {"FitFile", (root / "case" / "dry_fit.json").string()},
                                   {"Device", isCudaGpuAvailable() ? "GPU" : "CPU"},
                                   {"Threads", 4}};
    FrenkelLaddDriver drv(FrenkelLaddDriver::parseSettingsJson(drvCfg, tmpDir));
    drv.run();
    EXPECT_NEAR(drv.resultJson["energy_kcal_mol"]["pe"].get<double>(), refRes.energy.pe, 1.0e-8);
    EXPECT_EQ(drv.resultJson["cif_topology"]["force_field"].get<std::string>(), "UFF4MOF");
    EXPECT_TRUE(drv.resultJson["cif_topology"]["r2p_fit_applied"].get<bool>());

    std::filesystem::remove_all(tmpDir);
  }

  // 2. Space-group symmetry expansion (F m -3 m, 192 ops -> 424 atoms) + pure default UFF4MOF on IRMOF-1.cif
  const std::filesystem::path repoRoot = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
  const std::filesystem::path irmofCif =
      repoRoot / "examples" / "non_basic" / "11_flexible_irmof_1_variable_cell_minimization" / "IRMOF-1.cif";
  ASSERT_TRUE(std::filesystem::exists(irmofCif));

  const FLCifBuildResult irmofBuilt = buildFrameworkFromCIF(irmofCif);
  EXPECT_TRUE(irmofBuilt.summaryJson.at("symmetry_expanded").get<bool>());
  ASSERT_EQ(irmofBuilt.data.atoms.size(), 424uz);
  // 5 unique UFF4MOF types in IRMOF-1: C_R (192), H_ (96), O_2 (96), O_3_f (8), Zn3f2 (32)
  EXPECT_EQ(irmofBuilt.data.atomTypes, 5uz);
  EXPECT_EQ(std::ranges::count(irmofBuilt.siteTypeNames, "Zn3f2"), 32);
  EXPECT_EQ(std::ranges::count(irmofBuilt.siteTypeNames, "O_3_f"), 8);
  EXPECT_EQ(std::ranges::count(irmofBuilt.siteTypeNames, "O_2"), 96);
  EXPECT_EQ(std::ranges::count(irmofBuilt.siteTypeNames, "C_R"), 192);
  EXPECT_EQ(std::ranges::count(irmofBuilt.siteTypeNames, "H_"), 96);

  FLForceFieldEvaluator irmofCpu(irmofBuilt.data, irmofBuilt.ffParams, 1.5, 4uz);
  const FLState irmofState = FLForceFieldEvaluator::makeInitialState(irmofBuilt.data, irmofBuilt.ffParams);
  const FLEvaluationResult irmofCpuRes = irmofCpu.evaluate(irmofState);
  EXPECT_TRUE(std::isfinite(irmofCpuRes.energy.pe));
  EXPECT_GT(irmofBuilt.data.bonds.size(), 400uz);
  EXPECT_GT(irmofBuilt.data.angles.size(), 800uz);
  EXPECT_GT(irmofBuilt.data.dihedrals.size(), 500uz);
  EXPECT_GT(irmofBuilt.data.impropers.size(), 500uz);

  if (isCudaGpuAvailable())
  {
    FLForceFieldEvaluator irmofGpu(irmofBuilt.data, irmofBuilt.ffParams, 1.5, 1uz);
    attachCudaForceFieldBackend(irmofGpu);
    const FLEvaluationResult irmofGpuRes = irmofGpu.evaluate(irmofState);
    EXPECT_NEAR(irmofGpuRes.energy.pe, irmofCpuRes.energy.pe, 1.0e-10);
  }

  // Run end-to-end FullPipeline directly from IRMOF-1.cif with pure default UFF4MOF (short smoke schedule)
  {
    const std::filesystem::path tmpPipe = std::filesystem::temp_directory_path() / "raspa3_fl_irmof1_cif_pipeline_ut";
    std::filesystem::remove_all(tmpPipe);
    const nlohmann::json pipeCfg = {{"Mode", "FullPipeline"},
                                    {"CIFFile", irmofCif.string()},
                                    {"OutputDirectory", tmpPipe.string()},
                                    {"RunZeroKelvinRelaxation", false},
                                    {"RunExplicitReplication", false},
                                    {"RunPostSwitchQuench", true},
                                    {"Device", isCudaGpuAvailable() ? "GPU" : "CPU"},
                                    {"Threads", 4},
                                    {"Thermostat", "ProjectedLangevin"},
                                    {"Optimizer", "FIRE"},
                                    {"Temperature", 300.0},
                                    {"TimeStepFs", 1.0},
                                    {"NPTDurationPsEach", 0.02},
                                    {"MSDDurationPsEach", 0.02},
                                    {"EndpointEquilibrationPs", 0.01},
                                    {"SwitchDurationPsEach", 0.02},
                                    {"Seed", 20261230}};
    FrenkelLaddDriver pipeDrv(FrenkelLaddDriver::parseSettingsJson(pipeCfg, tmpPipe));
    pipeDrv.run();

    EXPECT_TRUE(std::filesystem::exists(tmpPipe / "static" / "start.from_cif.data"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipe / "static" / "forcefield.styles.in"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipe / "static" / "forcefield.coefficients.in"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipe / "static" / "cif_topology.json"));
    EXPECT_TRUE(std::filesystem::exists(tmpPipe / "pair1" / "numerical.json"));
    EXPECT_TRUE(std::isfinite(pipeDrv.resultJson.at("F_COM_corrected_kJ_mol_atom").get<double>()));
    EXPECT_TRUE(pipeDrv.resultJson.at("pipeline").at("geometry").at("basin_preserved").get<bool>());
    EXPECT_FALSE(pipeDrv.resultJson.at("validated_F").get<bool>());

    std::filesystem::remove_all(tmpPipe);
  }
}

TEST(FrenkelLadd, extensible_uff4mof_overrides_and_functional_forms_cpu_gpu)
{
  using namespace FrenkelLadd;

  // Perturbed planar sp2 C2H4-like dimer + neighbor inside a triclinic periodic cell so bonds, angles, dihedrals,
  // 3-axis impropers, and nonbonded Lorentz-Berthelot + cross-pair LJ terms are all non-zero and well away from
  // symmetry extrema.
  const std::string cifText = R"CIF(
data_custom_ff_test
_cell_length_a 16.0
_cell_length_b 15.5
_cell_length_c 16.2
_cell_angle_alpha 86.0
_cell_angle_beta  88.0
_cell_angle_gamma 84.0
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_Cartn_x
_atom_site_Cartn_y
_atom_site_Cartn_z
C1  C  5.02  5.05  5.12
C2  C  6.39  5.11  4.94
O1  O  4.33  6.16  5.29
H1  H  4.48  4.11  5.22
O2  O  7.09  6.18  4.72
H2  H  6.95  4.16  5.03
H3  H  3.41  6.01  5.58
H4  H  8.03  6.02  4.96
)CIF";

  FLCifBuildOptions opts{};
  opts.forceFieldName = "UFF4MOF";
  opts.overrides = {
      {"cutoff_A", 7.0},
      {"mixing_rule", "lorentz_berthelot"},
      {"shift_potential", true},
      {"atom_types",
       {{"C_custom", {{"inherit", "C_2"}, {"D1", 0.125}, {"x1", 3.92}}},
        {"O_custom", {{"inherit", "O_3"}, {"D1", 0.072}, {"x1", 3.48}}}}},
      {"atom_type_overrides", {{"C1", "C_custom"}, {"C2", "C_custom"}, {"O1", "O_custom"}, {"O2", "O_custom"}}},
      {"pair_overrides", {{{"types", {"C_custom", "H_"}}, {"epsilon", 0.088}, {"sigma", 3.12}}}},
      {"bond_overrides",
       {{{"types", {"C_custom", "C_custom"}}, {"style", "morse"}, {"d0", 115.0}, {"alpha", 2.05}, {"r0", 1.34}},
        {{"types", {"C_custom", "O_custom"}},
         {"style", "quartic"},
         {"r0", 1.36},
         {"k2", 340.0},
         {"k3", -420.0},
         {"k4", 510.0}},
        {{"types", {"O_custom", "H_"}}, {"style", "morse"}, {"d0", 104.0}, {"alpha", 2.18}, {"r0", 0.97}}}},
      {"angle_overrides",
       {{{"types", {"O_custom", "C_custom", "C_custom"}}, {"style", "harmonic"}, {"k", 85.0}, {"theta0_deg", 121.5}},
        {{"types", {"H_", "C_custom", "C_custom"}}, {"style", "cosine_squared"}, {"k", 72.0}, {"theta0_deg", 118.5}},
        {{"types", {"C_custom", "O_custom", "H_"}}, {"style", "harmonic"}, {"k", 62.0}, {"theta0_deg", 108.5}}}},
      {"dihedral_overrides",
       {{{"types", {"*", "C_custom", "C_custom", "*"}},
         {"style", "opls"},
         {"k1", 1.8},
         {"k2", 6.4},
         {"k3", 0.9},
         {"k4", -0.5}},
        {{"types", {"*", "C_custom", "O_custom", "H_"}},
         {"style", "opls"},
         {"k1", 0.7},
         {"k2", 1.5},
         {"k3", 1.1},
         {"k4", 0.3}}}},
      {"improper_overrides",
       {{{"center_type", "C_custom"}, {"style", "harmonic_angle"}, {"k", 18.0}, {"chi0_deg", 2.5}}}}};

  const FLCifBuildResult built = buildFrameworkFromCIFString(cifText, opts, "custom_ff_test.cif");
  ASSERT_EQ(built.data.atoms.size(), 8uz);
  EXPECT_FALSE(built.ffParams.geometricMixing);
  EXPECT_EQ(built.ffParams.pairCross.size(), 1uz);
  EXPECT_EQ(built.data.impropers.size(), 6uz);  // two 3-connected C_custom centers * 3 axes

  FLForceFieldEvaluator cpu1(built.data, built.ffParams, 1.4, 1uz);
  FLForceFieldEvaluator cpu4(built.data, built.ffParams, 1.4, 4uz);
  const FLState st0 = FLForceFieldEvaluator::makeInitialState(built.data, built.ffParams);
  const FLEvaluationResult res1 = cpu1.evaluate(st0);
  const FLEvaluationResult res4 = cpu4.evaluate(st0);

  EXPECT_GT(std::abs(res1.energy.ebond), 1.0e-3);
  EXPECT_GT(std::abs(res1.energy.eangle), 1.0e-3);
  EXPECT_GT(std::abs(res1.energy.edihed), 1.0e-3);
  EXPECT_GT(std::abs(res1.energy.eimp), 1.0e-3);
  EXPECT_GT(std::abs(res1.energy.evdwl), 1.0e-4);
  EXPECT_NEAR(res4.energy.pe, res1.energy.pe, 1.0e-12);

  // 1. Central finite-difference verification of all analytical force components across Morse, Quartic, HarmonicTheta,
  // CosineSquared, OPLS dihedrals, HarmonicAngle impropers, and Lorentz-Berthelot + cross-pair LJ!
  constexpr double kStepH = 1.0e-6;
  for (std::size_t slot = 0; slot < st0.atoms.size(); ++slot)
  {
    for (int axis = 0; axis < 3; ++axis)
    {
      FLState stPlus = st0;
      FLState stMinus = st0;
      if (axis == 0)
      {
        stPlus.atoms[slot].position.x += kStepH;
        stMinus.atoms[slot].position.x -= kStepH;
      }
      else if (axis == 1)
      {
        stPlus.atoms[slot].position.y += kStepH;
        stMinus.atoms[slot].position.y -= kStepH;
      }
      else
      {
        stPlus.atoms[slot].position.z += kStepH;
        stMinus.atoms[slot].position.z -= kStepH;
      }
      const double ePlus = cpu1.evaluate(stPlus, false).energy.pe;
      const double eMinus = cpu1.evaluate(stMinus, false).energy.pe;
      const double fdForce = -(ePlus - eMinus) / (2.0 * kStepH);
      const double anaForce = (axis == 0)   ? res1.forcesBySlot[slot].x
                              : (axis == 1) ? res1.forcesBySlot[slot].y
                                            : res1.forcesBySlot[slot].z;
      EXPECT_NEAR(anaForce, fdForce, 1.0e-7) << "slot=" << slot << " axis=" << axis;
    }
  }

  // 2. Round-trip writeLammpsForceFieldFiles -> readLammpsForceFieldFiles equivalence
  {
    const std::filesystem::path tmpFFDir = std::filesystem::temp_directory_path() / "raspa3_fl_ext_ff_io_ut";
    std::filesystem::remove_all(tmpFFDir);
    std::filesystem::create_directories(tmpFFDir);
    const std::filesystem::path sPath = tmpFFDir / "forcefield.styles.in";
    const std::filesystem::path cPath = tmpFFDir / "forcefield.coefficients.in";
    writeLammpsForceFieldFiles(sPath, cPath, built.ffParams);
    const FLForceFieldParameters rereadFF = readLammpsForceFieldFiles(sPath, cPath);
    FLForceFieldEvaluator rereadEval(built.data, rereadFF, 1.4, 1uz);
    const FLEvaluationResult rereadRes = rereadEval.evaluate(st0);
    EXPECT_NEAR(rereadRes.energy.pe, res1.energy.pe, 1.0e-11);
    for (std::size_t s = 0; s < st0.atoms.size(); ++s)
    {
      EXPECT_NEAR((rereadRes.forcesBySlot[s] - res1.forcesBySlot[s]).length(), 0.0, 1.0e-11);
    }
    std::filesystem::remove_all(tmpFFDir);
  }

  // 3. CPU vs RTX 4090 CUDA GPU parity for all new functional forms (single-point + resident NVE MD)
  if (isCudaGpuAvailable())
  {
    FLForceFieldEvaluator gpuEval(built.data, built.ffParams, 1.4, 1uz);
    attachCudaForceFieldBackend(gpuEval);
    const FLEvaluationResult gpuRes = gpuEval.evaluate(st0);

    EXPECT_NEAR(gpuRes.energy.ebond, res1.energy.ebond, 1.0e-11);
    EXPECT_NEAR(gpuRes.energy.eangle, res1.energy.eangle, 1.0e-11);
    EXPECT_NEAR(gpuRes.energy.edihed, res1.energy.edihed, 1.0e-11);
    EXPECT_NEAR(gpuRes.energy.eimp, res1.energy.eimp, 1.0e-11);
    EXPECT_NEAR(gpuRes.energy.evdwl, res1.energy.evdwl, 1.0e-11);
    EXPECT_NEAR(gpuRes.energy.pe, res1.energy.pe, 1.0e-11);
    for (std::size_t k = 0; k < 6; ++k)
    {
      EXPECT_NEAR(gpuRes.pressureAtm[k], res1.pressureAtm[k], 1.0e-8);
    }
    for (std::size_t s = 0; s < st0.atoms.size(); ++s)
    {
      EXPECT_NEAR((gpuRes.forcesBySlot[s] - res1.forcesBySlot[s]).length(), 0.0, 1.0e-11);
    }

    FLState stNveCpu = st0;
    FLState stNveGpu = st0;
    const FLPureNVEBenchmarkResult nveCpu = runPureNVEFixedCell(stNveCpu, cpu1, 50uz, 250.0, 0.5, 424242ull);
    const FLPureNVEBenchmarkResult nveGpu = runPureNVEFixedCell(stNveGpu, gpuEval, 50uz, 250.0, 0.5, 424242ull);
    EXPECT_NEAR(nveGpu.finalPEKcalMol, nveCpu.finalPEKcalMol, 1.0e-10);
    EXPECT_NEAR(nveGpu.finalKEKcalMol, nveCpu.finalKEKcalMol, 1.0e-10);
  }

  // 4. Multi-block CIF (leading data_global metadata loop) + explicit _geom_bond_* & _atom_site_description CIF path
  {
    const std::string prebondedMultiBlockCif = R"CIF(
data_global
loop_
_audit_author_name
'Author A'
'Author B'

data_prebonded_dimer
_cell_length_a 15.0
_cell_length_b 15.0
_cell_length_c 15.0
_cell_angle_alpha 90.0
_cell_angle_beta  90.0
_cell_angle_gamma 90.0
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_description
_atom_site_Cartn_x
_atom_site_Cartn_y
_atom_site_Cartn_z
C1  C  C_R  5.00  5.00  5.00
C2  C  C_R  6.40  5.00  5.00
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_ccdc_geom_bond_type
C1  C2  A
)CIF";
    const FLCifBuildResult preBuilt = buildFrameworkFromCIFString(prebondedMultiBlockCif, {}, "multi_prebonded.cif");
    EXPECT_EQ(preBuilt.summaryJson.at("data_block").get<std::string>(), "prebonded_dimer");
    EXPECT_EQ(preBuilt.summaryJson.at("bond_perception").get<std::string>(), "cif_geom_bond_loop");
    ASSERT_EQ(preBuilt.data.atoms.size(), 2uz);
    ASSERT_EQ(preBuilt.data.bonds.size(), 1uz);
    EXPECT_EQ(preBuilt.siteTypeNames[0], "C_R");
    EXPECT_NEAR(preBuilt.ffParams.bonds.at(1uz).r0A, 1.3792564054008, 1.0e-9);
  }
}
