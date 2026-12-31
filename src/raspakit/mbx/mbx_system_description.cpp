module;

#include "mbx/system_descriptor.hpp"

module mbx_system_description;

import std;

import finite_value;
import json;
import system;
import framework;
import component;
import forcefield;
import mc_moves_move_types;
import mbx_state;

namespace
{
// Only an explicit request keeps direct pair sums. An inherited request (PrintEnergyTerms) keeps the previous
// behavior: the GPU paths stay on and the component CSV is skipped with a warning at production entry.
bool wantsHostGuestLog(const System& system)
{
  const bool hasAngular =
      std::ranges::any_of(system.forceField.orientationRows, [](const auto& row) { return row.angular; });
  if (!hasAngular) return false;
  const auto option = system.mbx.acceleration.requested.find("PrintHostGuestTerms");
  return option != system.mbx.acceleration.requested.end() && option->second;
}

// At loose residual thresholds the accepted-state guess can affect the
// converged energy. Only opt in automatically for a known tight solve.
bool tightDipoleTolerance(const System& system)
{
  constexpr double maxResidualSquared = 1.0e-22;
  const auto settings = nlohmann::json::parse(system.mbx.settings, nullptr, false);
  if (!settings.is_object() || !settings.contains("MBX") || !settings.at("MBX").is_object()) return false;
  const auto& mbx = settings.at("MBX");
  const auto tolerance = mbx.find("dipole_tolerance");
  if (tolerance == mbx.end() || !tolerance->is_number()) return false;
  const double limit = tolerance->get<double>();
  return isFiniteValue(limit) && limit > 0.0 && limit <= maxResidualSquared;
}
}  // namespace

raspa_mbx::SystemDescriptor describeMBXSystem(const System& system)
{
  raspa_mbx::SystemDescriptor d;
  d.components = system.components.size();
  if (d.single()) d.model = raspa_mbx::modelTraits(system.components.front().name);
  if (!system.components.empty())
  {
    d.guestRigid = system.components.front().rigid;
    d.guestSwappable = system.components.front().swappable;
  }
  d.molecules = system.numberOfIntegerMolecules();
  d.framework = system.framework.has_value();
  d.frameworkRigid = system.framework && system.framework->rigid;
  d.externalField = system.hasExternalField;
  d.anisotropicVolumeMoves =
      !(system.mc_moves_probabilities.getProbability(Move::Types::AnisotropicVolumeChange) == 0.0);
  d.blockLength = system.mbx.cbmcBlockLength.value_or(0);
  d.tightDipoleTolerance = tightDipoleTolerance(system);
  d.hostGuestLog = wantsHostGuestLog(system);
  return d;
}
