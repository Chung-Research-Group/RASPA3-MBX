#include <gtest/gtest.h>

#include "../../src/raspakit/mbx/gpu-pme/electrostatics_dispatch.h"
#include "../../src/raspakit/mbx/system_descriptor.hpp"

import std;
import json;
import stringutils;

// The MBX acceleration plan reads the input, a description of the system and the answers of a probe. Here the
// probe is a device that the test describes, so every route of the plan runs on a machine without one.
namespace
{
#include "../../src/raspakit/mbx/acceleration_plan.inc"

using Descriptor = raspa_mbx::SystemDescriptor;

// A build and a machine that have everything, until a test takes something away.
struct Device final : raspa_mbx::AccelerationProbe
{
  bool present{true}, integrator{true}, dedicated{true}, reciprocal{true}, graph{true}, base{true}, waterBase{true};
  std::set<std::string, std::less<>> environmentOn{"MBX_GPU_ELECTROSTATICS", "MBX_GPU_FRAMEWORK_FIELD"};
  mutable std::vector<std::string> asked;

  void requestCUDA() const override { asked.emplace_back("requestCUDA"); }
  void requireDevice() const override
  {
    asked.emplace_back("requireDevice");
    if (!present) throw std::runtime_error("MBXUseGPUPME requires RASPA built with -DBUILD_MBX_GPU_PME=ON");
  }
  bool environment(const char* name) const override { return environmentOn.contains(std::string_view(name)); }
  bool hostIntegrator() const override { return integrator; }
  bool dedicatedElectrostatics(bool, bool, bool, bool) const override
  {
    asked.emplace_back("dedicatedElectrostatics");
    return dedicated;
  }
  bool reciprocalDispersion() const override { return reciprocal; }
  bool conditionalWaterGraph() const override { return graph; }
  bool dispersionBase() const override { return base; }
  bool waterDispersionBase() const override
  {
    asked.emplace_back("waterDispersionBase");
    return waterBase;
  }
};

// 64 rigid molecules of one species in a box, with a tight dipole tolerance.
Descriptor bulk(std::string_view species)
{
  Descriptor d;
  d.components = 1;
  d.model = raspa_mbx::modelTraits(species);
  d.guestRigid = true;
  d.molecules = 64;
  d.tightDipoleTolerance = true;
  d.trials = {{.deviceCompatible = true, .rigidCO2 = species == "co2"}};
  return d;
}

// The same species in a rigid framework, with insertion and deletion by CBMC.
Descriptor adsorbed(std::string_view species)
{
  Descriptor d = bulk(species);
  d.framework = d.frameworkRigid = true;
  d.guestSwappable = true;
  d.trials.front().usesCBMC = true;
  return d;
}

struct Planned
{
  MBXPlan plan;
  nlohmann::json input;

  // The automatic settings in the order of their selection, with their values.
  std::string settings() const
  {
    std::string out;
    for (const std::string& key : plan.automatic) out += (out.empty() ? "" : " ") + key + "=" + input.at(key).dump();
    return out;
  }
  std::string notes() const
  {
    std::string out;
    for (const std::string& note : plan.notes) out += (out.empty() ? "" : "|") + note;
    return out;
  }
  std::string reasons() const
  {
    std::string out;
    if (!plan.routeWhy.empty()) out += "[no dedicated route: " + plan.routeWhy + "]";
    for (const auto& entry : plan.leftOff)
    {
      out += "[" + entry.why + ":";
      for (const std::string& key : entry.switches) out += " " + key;
      out += "]";
    }
    return out;
  }
};

Planned plan(nlohmann::json input, const Descriptor& d, const Device& device = {}, bool hostMD = false)
{
  Planned p{.plan = {}, .input = std::move(input)};
  p.plan.prepare(p.input, true, d.framework, device);
  if (p.input.contains("MBXFrameworkTopology")) p.plan.selectFramework(p.input, d, device, hostMD);
  p.plan.resolve(p.input, d, device);
  return p;
}

struct Case
{
  std::string name;
  Descriptor d;
  nlohmann::json input{{"MBXAcceleration", "Auto"}};
  Device device{};
  bool hostMD{};
};

std::vector<Case> representativeSystems()
{
  std::vector<Case> cases;
  const auto add = [&](std::string name, Descriptor d, auto&& change)
  {
    Case c{.name = std::move(name), .d = std::move(d)};
    change(c);
    cases.push_back(std::move(c));
  };
  const auto asIs = [](Case&) {};
  const auto flexibleWater = [](Case& c)
  {
    c.input["MBXFlexibleWater"] = true;
    c.d.guestRigid = false;
  };
  const auto noFrameworkFieldVariable = [](Case& c) { c.device.environmentOn.erase("MBX_GPU_FRAMEWORK_FIELD"); };

  add("rigid bulk water", bulk("h2o"), asIs);
  add("rigid bulk water, ESP", bulk("h2o"), [](Case& c) { c.input["MBXElectrostatics"] = "ESP"; });
  add("rigid bulk water, loose dipole tolerance", bulk("h2o"), [](Case& c) { c.d.tightDipoleTolerance = false; });
  add("rigid bulk water, binary continuation", bulk("h2o"), [](Case& c) { c.d.binaryRestart = true; });
  add("rigid bulk water, Strict", bulk("h2o"), [](Case& c) { c.input["MBXAcceleration"] = "Strict"; });
  add("rigid bulk water, variable number", bulk("h2o"), [](Case& c) { c.d.guestSwappable = true; });
  add("rigid bulk water, transition matrix", bulk("h2o"), [](Case& c) { c.d.transitionMatrix = true; });
  add("flexible bulk water", bulk("h2o"), flexibleWater);
  add("flexible bulk water, ESP", bulk("h2o"),
      [&](Case& c)
      {
        flexibleWater(c);
        c.input["MBXElectrostatics"] = "ESP";
      });
  add("water in a rigid framework", adsorbed("h2o"), asIs);
  add("water in a rigid framework, transition matrix", adsorbed("h2o"), [](Case& c) { c.d.transitionMatrix = true; });
  add("water in a rigid framework, no framework-field variable", adsorbed("h2o"), noFrameworkFieldVariable);
  // (a host topology moves the atoms of a framework that the classical part holds rigid)
  add("water in a framework with a host topology, hybrid MC/MD", adsorbed("h2o"),
      [](Case& c)
      {
        c.input["MBXFrameworkTopology"] = "host.topology";
        c.hostMD = true;
      });
  add("water in a flexible framework", adsorbed("h2o"), [](Case& c) { c.d.frameworkRigid = false; });
  add("co2 in a rigid framework", adsorbed("co2"), asIs);
  add("co2 in a rigid framework, no framework-field variable", adsorbed("co2"), noFrameworkFieldVariable);
  add("co2cm590 in a rigid framework", adsorbed("co2cm590"), asIs);
  add("bulk co2", bulk("co2"), asIs);
  add("bulk co2, device electrostatics asked", bulk("co2"),
      [](Case& c) { c.input["MBXGPUBulkCO2Electrostatics"] = true; });
  add("water and co2 in a rigid framework", adsorbed("h2o"),
      [](Case& c)
      {
        c.d.components = 2;
        c.d.model = {};
        c.d.trials.push_back({.deviceCompatible = true, .usesCBMC = true, .rigidCO2 = true});
      });
  add("another species in a rigid framework", adsorbed("ch4"), asIs);
  add("rigid bulk water, no device", bulk("h2o"), [](Case& c) { c.device.present = false; });
  add("rigid bulk water, MBXDevice CPU", bulk("h2o"), [](Case& c) { c.input["MBXDevice"] = "CPU"; });
  add("rigid bulk water, MBXCache Off", bulk("h2o"), [](Case& c) { c.input["MBXCache"] = "Off"; });
  return cases;
}

struct Expected
{
  const char* name;
  const char* route;
  const char* settings;
  const char* notes;
  const char* reasons;
};

// The route, the automatic settings and the notes are those of the plan before it read a descriptor and before
// the registry (acceleration_plan.inc of 17b1200b), written out by running that plan on these systems. The
// reasons came with the registry.
const Expected expected[] = {
    {"rigid bulk water", "Water CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionWarmStart=true MBXGPURigidWaterPressureVirial=true "
     "MBXGPUInductionConditionalGraph=true MBXGPUInductionDeviceConvergence=true "
     "MBXGPUInductionPollInterval=0 MBXGPUInductionBatchedChecks=false MBXGPUInductionGeometryGuess=true "
     "MBXGPUWaterDampingTable=true MBXGPUPrelayoutInfluence=true MBXGPUWaterPairTensorReuse=true "
     "MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true MBXGPUWaterPCGFusion=true "
     "MBXGPUOptimizedPMEInterpolation=true MBXGPUWaterPermanentPairReuse=true "
     "MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXDimerLinearSearch=true "
     "MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true MBXLocalWaterClusters=true "
     "MBXWaterTrimerCache=true MBXGPUWaterTrimers=true MBXWaterTrimerIncidentList=true "
     "MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true MBXGPUWaterDimerWarps=true "
     "MBXGPUWaterConcurrentPIP=true",
     "", ""},
    {"rigid bulk water, ESP", "Water CUDA ESP",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true MBXGPUWaterESP=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionWarmStart=true MBXGPUInductionDeviceConvergence=true MBXGPUInductionPollInterval=0 "
     "MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true MBXGPUPrelayoutInfluence=true "
     "MBXGPUWaterPairTensorReuse=true MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true "
     "MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true MBXGPUWaterPermanentPairReuse=true "
     "MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXDimerLinearSearch=true "
     "MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true MBXGPURigidWaterDispersionRebuilds=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true "
     "MBXGPUWaterDimerWarps=true MBXGPUWaterConcurrentPIP=true",
     "", ""},
    {"rigid bulk water, loose dipole tolerance", "Water CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPURigidWaterPressureVirial=true MBXGPUInductionConditionalGraph=true "
     "MBXGPUInductionDeviceConvergence=true MBXGPUInductionPollInterval=0 "
     "MBXGPUInductionBatchedChecks=false MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true "
     "MBXGPUPrelayoutInfluence=true MBXGPUWaterPairTensorReuse=true MBXGPUWaterPMEFirst=true "
     "MBXGPUWaterPolarizableSitesOnly=true MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true "
     "MBXGPUWaterPermanentPairReuse=true MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true "
     "MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true "
     "MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true "
     "MBXGPUWaterDimerWarps=true MBXGPUWaterConcurrentPIP=true",
     "", "[needs a dipole_tolerance of 1e-22 or tighter in the MBX settings: MBXGPUInductionWarmStart]"},
    {"rigid bulk water, binary continuation", "Water CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true MBXGPUPrelayoutInfluence=true "
     "MBXGPUWaterPairTensorReuse=true MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true "
     "MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true MBXGPUWaterPermanentPairReuse=true "
     "MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXDimerLinearSearch=true "
     "MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true MBXLocalWaterClusters=true "
     "MBXWaterTrimerCache=true MBXGPUWaterTrimers=true MBXWaterTrimerIncidentList=true "
     "MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true MBXGPUWaterDimerWarps=true "
     "MBXGPUWaterConcurrentPIP=true",
     "",
     "[a binary continuation keeps the choices of its checkpoint: MBXGPUInductionWarmStart "
     "MBXGPURigidWaterPressureVirial MBXGPUInductionConditionalGraph MBXGPUInductionDeviceConvergence "
     "MBXGPUInductionBatchedChecks]"},
    {"rigid bulk water, Strict", "Water CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionPollInterval=2 MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true "
     "MBXGPUPrelayoutInfluence=true MBXGPUWaterPairTensorReuse=true MBXGPUWaterPMEFirst=true "
     "MBXGPUWaterPolarizableSitesOnly=true MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true "
     "MBXGPUWaterPermanentPairReuse=true MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true "
     "MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true "
     "MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true "
     "MBXGPUWaterDimerWarps=true MBXGPUWaterConcurrentPIP=true",
     "",
     "[Strict takes the dedicated route without schedules that depend on the state or on a tolerance: "
     "MBXGPUInductionWarmStart MBXGPURigidWaterPressureVirial MBXGPUInductionConditionalGraph "
     "MBXGPUInductionDeviceConvergence]"},
    {"rigid bulk water, variable number", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true", "",
     "[no dedicated route: bulk water with a variable number of molecules (swap moves or a transition "
     "matrix)]"},
    {"rigid bulk water, transition matrix", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true", "",
     "[no dedicated route: bulk water with a variable number of molecules (swap moves or a transition "
     "matrix)]"},
    {"flexible bulk water", "Water CUDA PME",
     "MBXUseGPUPME=true MBXGPUFlexibleWaterElectrostatics=true MBXReuseStateEnergy=true "
     "MBXGPUReciprocalDispersion=true MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true "
     "MBXGPUInductionGraph=true MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true "
     "MBXGPUPrelayoutInfluence=true MBXGPUWaterPairTensorReuse=true MBXGPUInductionWarmStart=true "
     "MBXGPUInductionDeviceConvergence=true MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true "
     "MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true MBXGPUWaterPermanentPairReuse=true "
     "MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXGPUFusedDimerRows=true "
     "MBXAcceptedDimerCache=true MBXLocalRealSpaceDispersion=true MBXLocalWaterClusters=true "
     "MBXWaterTrimerCache=true MBXGPUWaterTrimers=true MBXWaterTrimerIncidentList=true "
     "MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true MBXGPUWaterDimerWarps=true "
     "MBXGPUWaterConcurrentPIP=true",
     "", ""},
    {"flexible bulk water, ESP", "Water CUDA ESP",
     "MBXUseGPUPME=true MBXGPUFlexibleWaterElectrostatics=true MBXReuseStateEnergy=true "
     "MBXGPUReciprocalDispersion=true MBXGPUWaterESP=true MBXGPUInductionMolecularPCG=true "
     "MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true MBXGPUInductionGeometryGuess=true "
     "MBXGPUWaterDampingTable=true MBXGPUPrelayoutInfluence=true MBXGPUWaterPairTensorReuse=true "
     "MBXGPUFlexibleWaterPressureVirial=true MBXGPUInductionWarmStart=true "
     "MBXGPUInductionDeviceConvergence=true MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true "
     "MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true MBXGPUWaterPermanentPairReuse=true "
     "MBXGPUWaterIncrementalField=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXGPUFusedDimerRows=true "
     "MBXAcceptedDimerCache=true MBXLocalRealSpaceDispersion=true MBXLocalWaterClusters=true "
     "MBXWaterTrimerCache=true MBXGPUWaterTrimers=true MBXWaterTrimerIncidentList=true "
     "MBXGPUWaterTrimerParallelPIP=true MBXGPUPackedTermResults=true MBXGPUWaterDimerWarps=true "
     "MBXGPUWaterConcurrentPIP=true",
     "", ""},
    {"water in a rigid framework", "Water in framework CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true "
     "MBXGPUInductionMolecularPCG=false MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true "
     "MBXGPUDimerList=true MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true",
     "",
     "[not selected automatically for water in a framework: MBXGPUInductionStreamOverlap "
     "MBXGPUInductionGraph MBXGPUInductionWarmStart MBXGPURigidWaterPressureVirial "
     "MBXGPUInductionConditionalGraph MBXGPUInductionDeviceConvergence MBXGPUInductionGraphReuse "
     "MBXGPUInductionGeometryGuess MBXGPUWaterDampingTable MBXGPUPrelayoutInfluence "
     "MBXGPUWaterPairTensorReuse MBXGPUInductionBatchedChecks MBXGPUWaterPMEFirst "
     "MBXGPUWaterPolarizableSitesOnly MBXGPUWaterPCGFusion MBXGPUOptimizedPMEInterpolation "
     "MBXGPUWaterPermanentPairReuse MBXGPUWaterIncrementalField MBXLocalMonomerEnergy "
     "MBXGPUPackedTermResults MBXGPUWaterDimerWarps MBXGPUWaterConcurrentPIP]"},
    {"water in a rigid framework, transition matrix", "Water in framework CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true "
     "MBXGPUInductionMolecularPCG=false MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true "
     "MBXGPUDimerList=true MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true",
     "",
     "[not selected automatically for water in a framework: MBXGPUInductionStreamOverlap "
     "MBXGPUInductionGraph MBXGPUInductionWarmStart MBXGPURigidWaterPressureVirial "
     "MBXGPUInductionConditionalGraph MBXGPUInductionDeviceConvergence MBXGPUInductionGraphReuse "
     "MBXGPUInductionGeometryGuess MBXGPUWaterDampingTable MBXGPUPrelayoutInfluence "
     "MBXGPUWaterPairTensorReuse MBXGPUInductionBatchedChecks MBXGPUWaterPMEFirst "
     "MBXGPUWaterPolarizableSitesOnly MBXGPUWaterPCGFusion MBXGPUOptimizedPMEInterpolation "
     "MBXGPUWaterPermanentPairReuse MBXGPUWaterIncrementalField MBXLocalMonomerEnergy "
     "MBXGPUPackedTermResults MBXGPUWaterDimerWarps MBXGPUWaterConcurrentPIP]"},
    {"water in a rigid framework, no framework-field variable", "Water in framework CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true "
     "MBXGPUInductionMolecularPCG=false MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true "
     "MBXGPUDimerList=true MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true",
     "",
     "[not selected automatically for water in a framework: MBXGPUInductionStreamOverlap "
     "MBXGPUInductionGraph MBXGPUInductionWarmStart MBXGPURigidWaterPressureVirial "
     "MBXGPUInductionConditionalGraph MBXGPUInductionDeviceConvergence MBXGPUInductionGraphReuse "
     "MBXGPUInductionGeometryGuess MBXGPUWaterDampingTable MBXGPUPrelayoutInfluence "
     "MBXGPUWaterPairTensorReuse MBXGPUInductionBatchedChecks MBXGPUWaterPMEFirst "
     "MBXGPUWaterPolarizableSitesOnly MBXGPUWaterPCGFusion MBXGPUOptimizedPMEInterpolation "
     "MBXGPUWaterPermanentPairReuse MBXGPUWaterIncrementalField MBXLocalMonomerEnergy "
     "MBXGPUPackedTermResults MBXGPUWaterDimerWarps MBXGPUWaterConcurrentPIP]"},
    {"water in a framework with a host topology, hybrid MC/MD", "Water in framework CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUFrameworkInternal=true MBXHMCReuseUFFEnergy=true "
     "MBXHMCRollback=true MBXHMCDeferEwald=true MBXHMCDeferBareHost=true MBXGPUJointIntegration=true "
     "MBXGPUHMCHostGuest=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true "
     "MBXGPUInductionMolecularPCG=false MBXGPUAcceptedDimerCache=true MBXGPUDimerList=true "
     "MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXDimerModelCutoff=true "
     "MBXLocalWaterClusters=true MBXWaterTrimerCache=true MBXGPUWaterTrimers=true "
     "MBXWaterTrimerIncidentList=true MBXGPUWaterTrimerParallelPIP=true",
     "",
     "[not selected automatically for water in a framework: MBXGPUInductionStreamOverlap "
     "MBXGPUInductionGraph MBXGPUInductionWarmStart MBXGPURigidWaterPressureVirial "
     "MBXGPUInductionConditionalGraph MBXGPUInductionDeviceConvergence MBXGPUInductionGraphReuse "
     "MBXGPUInductionGeometryGuess MBXGPUWaterDampingTable MBXGPUPrelayoutInfluence "
     "MBXGPUWaterPairTensorReuse MBXGPUInductionBatchedChecks MBXGPUWaterPMEFirst "
     "MBXGPUWaterPolarizableSitesOnly MBXGPUWaterPCGFusion MBXGPUOptimizedPMEInterpolation "
     "MBXGPUWaterPermanentPairReuse MBXGPUWaterIncrementalField MBXLocalMonomerEnergy "
     "MBXGPUPackedTermResults MBXGPUWaterDimerWarps MBXGPUWaterConcurrentPIP][water in a framework: only a "
     "new Auto run with a rigid framework and without a host topology takes the dispersion delta of the "
     "device: MBXGPULocalRealSpaceDispersion]"},
    {"water in a flexible framework", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true",
     "", "[no dedicated route: the framework is flexible]"},
    {"co2 in a rigid framework", "Framework guest CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXParallelCO2CBMC=true MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true "
     "MBXGPUCBMCReusePacking=true MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true "
     "MBXGPUInductionGraph=true MBXGPUInductionPollInterval=2 MBXGPUInductionGraphReuse=true "
     "MBXGPUCO2DampingTable=true MBXGPUCO2PCGFusion=true MBXLocalMonomerEnergy=true "
     "MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true "
     "MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXLocalCO2Clusters=true MBXGPUCO2Trimers=true "
     "MBXGPUPackedTermResults=true",
     "", ""},
    {"co2 in a rigid framework, no framework-field variable", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXParallelCO2CBMC=true MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true "
     "MBXGPUCBMCReusePacking=true",
     "", "[no dedicated route: MBX_GPU_FRAMEWORK_FIELD is not 1]"},
    {"co2cm590 in a rigid framework", "Framework guest CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true "
     "MBXGPUInductionMolecularPCG=false MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionGraphReuse=true MBXGPUCO2DampingTable=true MBXLocalMonomerEnergy=true "
     "MBXGPUAcceptedDimerCache=true MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true "
     "MBXDimerLinearSearch=true MBXGPUFusedDimerRows=true MBXLocalCO2Clusters=true "
     "MBXGPUPackedTermResults=true",
     "", "[needs molecular PCG on the device: MBXGPUCO2PCGFusion]"},
    {"bulk co2", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true", "",
     "[no dedicated route: bulk carbon dioxide takes the device route only with "
     "MBXGPUBulkCO2Electrostatics]"},
    {"bulk co2, device electrostatics asked", "Bulk CO2 CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXGPUReciprocalDispersion=true "
     "MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true MBXGPUInductionGraph=true "
     "MBXGPUInductionPollInterval=2 MBXGPUInductionGraphReuse=true MBXGPUCO2DampingTable=true "
     "MBXGPUCO2PCGFusion=true MBXLocalMonomerEnergy=true MBXGPUAcceptedDimerCache=true "
     "MBXGPULocalRealSpaceDispersion=true MBXGPUDimerList=true MBXDimerLinearSearch=true "
     "MBXGPUFusedDimerRows=true MBXLocalCO2Clusters=true MBXGPUCO2Trimers=true "
     "MBXGPUPackedTermResults=true",
     "", ""},
    {"water and co2 in a rigid framework", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXParallelCO2CBMC=true MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true "
     "MBXGPUCBMCReusePacking=true",
     "", "[no dedicated route: more than one component: a dedicated route takes one species]"},
    {"another species in a rigid framework", "Native MBX + eligible reciprocal PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=true MBXCacheFrameworkField=true "
     "MBXReuseFrameworkSiteFields=true MBXGPUReciprocalDispersion=true MBXGPUFrameworkPairDifference=true "
     "MBXGPUCBMCTrialEnergies=true MBXGPUCBMCBufferedTransfers=true MBXGPUCBMCReusePacking=true",
     "", "[no dedicated route: the species has no device model: h2o, co2 and co2cm590 have one]"},
    {"rigid bulk water, no device", "Native MBX", "MBXUseGPUPME=false MBXReuseStateEnergy=true",
     "MBXDevice Auto fell back to CPU Native MBX: MBXUseGPUPME requires RASPA built with "
     "-DBUILD_MBX_GPU_PME=ON",
     ""},
    {"rigid bulk water, MBXDevice CPU", "Native MBX", "MBXUseGPUPME=false MBXReuseStateEnergy=true", "", ""},
    {"rigid bulk water, MBXCache Off", "Water CUDA PME",
     "MBXUseGPUPME=true MBXReuseStateEnergy=false MBXLocalWaterClusters=false MBXLocalCO2Clusters=false "
     "MBXWaterTrimerCache=false MBXGPUInductionMolecularPCG=true MBXGPUInductionStreamOverlap=true "
     "MBXGPUInductionGraph=true MBXGPURigidWaterPressureVirial=true MBXGPUInductionConditionalGraph=true "
     "MBXGPUInductionDeviceConvergence=true MBXGPUInductionPollInterval=0 "
     "MBXGPUInductionBatchedChecks=false MBXGPUInductionGeometryGuess=true MBXGPUWaterDampingTable=true "
     "MBXGPUPrelayoutInfluence=true MBXGPUWaterPMEFirst=true MBXGPUWaterPolarizableSitesOnly=true "
     "MBXGPUWaterPCGFusion=true MBXGPUOptimizedPMEInterpolation=true",
     "",
     "[the caches are off (MBXCache Off): MBXGPUInductionWarmStart MBXGPUWaterPairTensorReuse "
     "MBXGPUWaterPermanentPairReuse MBXGPUWaterIncrementalField][local updates are off (MBXLocalUpdates, "
     "or MBXCache Off): MBXLocalMonomerEnergy MBXGPUAcceptedDimerCache MBXGPULocalRealSpaceDispersion "
     "MBXGPUDimerList MBXDimerLinearSearch MBXGPUFusedDimerRows MBXDimerModelCutoff MBXGPUWaterTrimers "
     "MBXWaterTrimerIncidentList MBXGPUWaterTrimerParallelPIP MBXGPUPackedTermResults "
     "MBXGPUWaterDimerWarps MBXGPUWaterConcurrentPIP]"},
};
}  // namespace

TEST(mbx_acceleration_plan, the_representative_systems_get_the_settings_they_got_before_the_registry)
{
  const std::vector<Case> cases = representativeSystems();
  ASSERT_EQ(cases.size(), std::size(expected));
  for (std::size_t i = 0; i < cases.size(); ++i)
  {
    const Case& c = cases[i];
    ASSERT_EQ(c.name, expected[i].name);
    const Planned p = plan(c.input, c.d, c.device, c.hostMD);
    EXPECT_EQ(p.plan.route, expected[i].route) << c.name;
    EXPECT_EQ(p.settings(), expected[i].settings) << c.name;
    EXPECT_EQ(p.notes(), expected[i].notes) << c.name;
    EXPECT_EQ(p.reasons(), expected[i].reasons) << c.name;
  }
}

TEST(mbx_acceleration_plan, water_in_a_framework_is_told_which_bulk_switches_it_does_not_get)
{
  const Planned bulkWater = plan({{"MBXAcceleration", "Auto"}}, bulk("h2o"));
  const Planned hostWater = plan({{"MBXAcceleration", "Auto"}}, adsorbed("h2o"));
  EXPECT_TRUE(bulkWater.plan.leftOff.empty());
  ASSERT_EQ(hostWater.plan.leftOff.size(), 1u);
  const auto& [why, switches] = hostWater.plan.leftOff.front();
  EXPECT_EQ(why, "not selected automatically for water in a framework");
  // every switch listed is one that the plan decides for bulk water, and leaves alone for water in a framework
  for (const std::string& key : switches)
  {
    EXPECT_FALSE(hostWater.input.contains(key)) << key;
    if (key == "MBXGPUInductionGraphReuse") continue;  // for a framework: carbon dioxide has it, water has no graph
    ASSERT_TRUE(bulkWater.input.contains(key)) << key;
    // (batched checks are the schedule of the bulk routes without the convergence test on the device)
    EXPECT_EQ(bulkWater.input.at(key), key != "MBXGPUInductionBatchedChecks") << key;
  }
  EXPECT_EQ(switches.size(), 22u);
}

TEST(mbx_acceleration_plan, a_switch_of_the_input_is_kept_and_is_not_reported)
{
  nlohmann::json input = {
      {"MBXAcceleration", "Auto"}, {"MBXGPUInductionWarmStart", false}, {"MBXGPUWaterPairTensorReuse", false}};
  const Planned p = plan(input, bulk("h2o"));
  EXPECT_EQ(p.input.at("MBXGPUInductionWarmStart"), false);
  EXPECT_EQ(p.input.at("MBXGPUWaterPairTensorReuse"), false);
  for (const char* key : {"MBXGPUInductionWarmStart", "MBXGPUWaterPairTensorReuse"})
    EXPECT_EQ(std::ranges::count(p.plan.automatic, key), 0) << key;
  // what hangs on the switch that the input turned off is reported, with the switch it needs as the reason
  EXPECT_EQ(p.reasons(),
            "[needs MBXGPUWaterPairTensorReuse: MBXGPUWaterPermanentPairReuse]"
            "[needs MBXGPUWaterPermanentPairReuse: MBXGPUWaterIncrementalField]");
}

TEST(mbx_acceleration_plan, the_device_is_asked_only_what_the_route_needs)
{
  // On the CPU nothing is asked of the device, and nothing is reported.
  Device none;
  const Planned cpu = plan({{"MBXAcceleration", "Auto"}, {"MBXDevice", "CPU"}}, bulk("h2o"), none);
  EXPECT_TRUE(none.asked.empty());
  EXPECT_TRUE(cpu.plan.routeWhy.empty());
  EXPECT_TRUE(cpu.plan.leftOff.empty());

  // The dedicated electrostatics are asked for once; the dispersion base of the whole state only by rigid bulk
  // water with ESP, after everything else of that switch holds.
  Device pme, esp;
  plan({{"MBXAcceleration", "Auto"}}, bulk("h2o"), pme);
  plan({{"MBXAcceleration", "Auto"}, {"MBXElectrostatics", "ESP"}}, bulk("h2o"), esp);
  EXPECT_EQ(pme.asked, (std::vector<std::string>{"requireDevice", "dedicatedElectrostatics"}));
  EXPECT_EQ(esp.asked, (std::vector<std::string>{"requireDevice", "dedicatedElectrostatics", "waterDispersionBase"}));

  // A system without a dedicated model does not reach the question.
  Device mixture;
  Descriptor two = adsorbed("h2o");
  two.components = 2;
  two.model = {};
  plan({{"MBXAcceleration", "Auto"}}, two, mixture);
  EXPECT_EQ(mixture.asked, (std::vector<std::string>{"requireDevice"}));
}

TEST(mbx_acceleration_plan, a_device_that_is_asked_for_and_absent_is_an_error_and_auto_falls_back)
{
  Device absent;
  absent.present = false;
  EXPECT_THROW(plan({{"MBXAcceleration", "Auto"}, {"MBXDevice", "CUDA"}}, bulk("h2o"), absent), std::runtime_error);
  EXPECT_THROW(plan({{"MBXAcceleration", "Strict"}}, bulk("h2o"), absent), std::runtime_error);
  const Planned p = plan({{"MBXAcceleration", "Auto"}}, bulk("h2o"), absent);
  EXPECT_FALSE(p.plan.gpu);
  EXPECT_EQ(p.plan.route, "Native MBX");
  ASSERT_EQ(p.plan.notes.size(), 1u);
  EXPECT_TRUE(p.plan.notes.front().starts_with("MBXDevice Auto fell back to CPU Native MBX: "));

  // Strict refuses a system that has the device and no dedicated route; Auto runs it and says why.
  Descriptor variable = bulk("h2o");
  variable.guestSwappable = true;
  EXPECT_THROW(plan({{"MBXAcceleration", "Strict"}}, variable), std::invalid_argument);
  const Planned generic = plan({{"MBXAcceleration", "Auto"}}, variable);
  EXPECT_EQ(generic.plan.route, "Native MBX + eligible reciprocal PME");
  EXPECT_EQ(generic.plan.routeWhy,
            "bulk water with a variable number of molecules (swap moves or a transition matrix)");
}

TEST(mbx_acceleration_plan, flexible_water_without_a_dedicated_route_runs_on_the_cpu_and_says_why)
{
  const nlohmann::json flexible{{"MBXAcceleration", "Auto"}, {"MBXFlexibleWater", true}};
  Descriptor water = bulk("h2o");
  water.guestRigid = false;

  // The device library declines the settings: Auto gives the device up, and the reason is kept.
  Device declines;
  declines.dedicated = false;
  const Planned p = plan(flexible, water, declines);
  EXPECT_FALSE(p.plan.gpu);
  EXPECT_TRUE(p.plan.flexibleWaterOnCPU);
  EXPECT_EQ(p.plan.route, "Native MBX");
  EXPECT_EQ(p.input.at("MBXUseGPUPME"), false);
  EXPECT_EQ(p.input.at("MBXGPUFlexibleWaterElectrostatics"), false);
  EXPECT_EQ(p.plan.routeWhy,
            "the device library declines these MBX settings or this cell (flexible water then runs on the CPU)");
  EXPECT_TRUE(p.plan.leftOff.empty());

  // A device that the input asks for is not given up without saying so.
  nlohmann::json required = flexible;
  required["MBXDevice"] = "CUDA";
  EXPECT_THROW(plan(required, water, declines), std::invalid_argument);

  // With the route, flexible water stays on the device and no reason is written.
  const Planned onDevice = plan(flexible, water);
  EXPECT_TRUE(onDevice.plan.gpu);
  EXPECT_FALSE(onDevice.plan.flexibleWaterOnCPU);
  EXPECT_TRUE(onDevice.plan.routeWhy.empty());

  // Flexible water in a framework that RASPA moves: no dedicated route, so the CPU.
  Descriptor inFlexibleHost = adsorbed("h2o");
  inFlexibleHost.guestRigid = false;
  inFlexibleHost.frameworkRigid = false;
  const Planned host = plan(flexible, inFlexibleHost);
  EXPECT_FALSE(host.plan.gpu);
  EXPECT_EQ(host.plan.routeWhy, "the framework is flexible (flexible water then runs on the CPU)");

  // The device is given up earlier when its electrostatics are not switched on in the environment, or when the
  // input turns the device electrostatics of flexible water off. The reason says which.
  Device noElectrostatics;
  noElectrostatics.environmentOn.erase("MBX_GPU_ELECTROSTATICS");
  const Planned early = plan(flexible, water, noElectrostatics);
  EXPECT_FALSE(early.plan.gpu);
  EXPECT_EQ(early.input.at("MBXUseGPUPME"), false);
  EXPECT_EQ(early.plan.routeWhy, "MBX_GPU_ELECTROSTATICS is not 1 (flexible water then runs on the CPU)");
  EXPECT_TRUE(early.plan.leftOff.empty());
  EXPECT_THROW(plan(required, water, noElectrostatics), std::invalid_argument);

  nlohmann::json offInTheInput = flexible;
  offInTheInput["MBXGPUFlexibleWaterElectrostatics"] = false;
  const Planned byInput = plan(offInTheInput, water);
  EXPECT_FALSE(byInput.plan.gpu);
  EXPECT_EQ(byInput.plan.routeWhy,
            "the device electrostatics of flexible water are off "
            "(MBXGPUFlexibleWaterElectrostatics) (flexible water then runs on the CPU)");

  Descriptor inHost = adsorbed("h2o");
  inHost.guestRigid = false;
  Device noHostField;
  noHostField.environmentOn.erase("MBX_GPU_FRAMEWORK_FIELD");
  const Planned noField = plan(flexible, inHost, noHostField);
  EXPECT_FALSE(noField.plan.gpu);
  EXPECT_EQ(noField.plan.routeWhy, "MBX_GPU_FRAMEWORK_FIELD is not 1 (flexible water then runs on the CPU)");

  // Without a device there is nothing to give up, and no reason.
  Device absent;
  absent.present = false;
  EXPECT_TRUE(plan(flexible, water, absent).plan.routeWhy.empty());
}

TEST(mbx_acceleration_plan, the_shared_statements_about_the_species_and_the_host)
{
  const Descriptor water = bulk("h2o");
  EXPECT_TRUE(water.pureWater() && water.rigidWater() && water.fieldFreeBulk());
  EXPECT_FALSE(water.pureCarbonDioxide() || water.rigidCarbonDioxide() || water.rigidFramework());

  Descriptor flexible = water;
  flexible.guestRigid = false;
  EXPECT_TRUE(flexible.pureWater());
  EXPECT_FALSE(flexible.rigidWater());

  Descriptor inField = water;
  inField.externalField = true;
  EXPECT_FALSE(inField.fieldFreeBulk());

  for (const char* species : {"co2", "co2cm590"})
  {
    const Descriptor guest = adsorbed(species);
    EXPECT_TRUE(guest.pureCarbonDioxide() && guest.rigidCarbonDioxide() && guest.rigidFramework()) << species;
    EXPECT_FALSE(guest.pureWater() || guest.rigidWater() || guest.fieldFreeBulk()) << species;
  }

  // A framework that RASPA moves is a framework, and not a rigid one.
  Descriptor moving = adsorbed("h2o");
  moving.frameworkRigid = false;
  EXPECT_TRUE(moving.framework);
  EXPECT_FALSE(moving.rigidFramework());
  // A rigid flag without a framework says nothing.
  Descriptor noHost = water;
  noHost.frameworkRigid = true;
  EXPECT_FALSE(noHost.rigidFramework());

  // A mixture is no pure species, whatever its first component is; neither is a species without a model.
  Descriptor mixture = water;
  mixture.components = 2;
  EXPECT_FALSE(mixture.pureWater() || mixture.rigidWater() || mixture.pureCarbonDioxide());
  const Descriptor methane = bulk("ch4");
  EXPECT_FALSE(methane.pureWater() || methane.pureCarbonDioxide() || methane.rigidCarbonDioxide());
  const Descriptor empty;
  EXPECT_FALSE(empty.pureWater() || empty.pureCarbonDioxide() || empty.rigidFramework());
  EXPECT_TRUE(empty.fieldFreeBulk());
}

TEST(mbx_acceleration_plan, the_registry_is_well_formed)
{
  const auto& gates = MBXPlan::gates();
  ASSERT_EQ(gates.size(), static_cast<std::size_t>(MBXPlan::G::Count));
  for (std::size_t i = 0; i < gates.size(); ++i)
  {
    EXPECT_EQ(static_cast<std::size_t>(gates[i].gate), i);
    // a gate stands under an earlier one, so that the walk to the top ends
    EXPECT_LE(static_cast<std::size_t>(gates[i].above), i);
    EXPECT_EQ(gates[i].above == gates[i].gate, i == 0);
  }
  const auto check = [](const MBXPlan::Need& need, std::string_view where)
  {
    EXPECT_NE(need.why, nullptr) << where;
    EXPECT_NE(need.holds, nullptr) << where;
    // a scope is asked out of turn: it reports nothing and stands for no other switch
    if (need.scope) EXPECT_TRUE(!need.note && !need.rival) << where << ": " << need.why;
  };
  for (const auto& gate : gates)
    for (const auto& need : gate.needs) check(need, "gate");
  std::set<std::string_view> keys;
  for (const auto& row : MBXPlan::rows())
  {
    EXPECT_TRUE(std::string_view(row.key).starts_with("MBX")) << row.key;
    EXPECT_LT(static_cast<std::size_t>(row.gate), gates.size()) << row.key;
    // the value is on, off, or an interval of MBXGPUInductionPollInterval
    EXPECT_TRUE(row.value == MBXPlan::On || row.value == MBXPlan::Off ||
                (row.value >= 0 && std::string_view(row.key) == "MBXGPUInductionPollInterval"))
        << row.key;
    for (const auto& need : row.needs) check(need, row.key);
    keys.insert(row.key);
  }
  EXPECT_EQ(MBXPlan::rows().size(), 50u);
  EXPECT_EQ(keys.size(), 43u);
}
