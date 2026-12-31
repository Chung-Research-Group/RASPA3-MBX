#pragma once

#include <cstddef>
#include <vector>

#if __has_include("raspa_model_traits.hpp")  // prepared MBX
#include "raspa_model_traits.hpp"
#else
#include "model_traits.hpp"
#endif

// What the MBX acceleration plan reads. The plan takes the input of a system, this description of the system and
// the answers of a probe, and nothing else: no System, no engine, no environment. With a probe that gives its own
// answers, every branch of the plan runs on a machine without a device.
// 'describeMBXSystem' (module mbx_system_description) makes the description of a System. AutoTune, the input
// reader and the checks of a continuation read the same description for their own cases.
namespace raspa_mbx
{
// One declared component, as a trial of the rigid-molecule scoring backend sees it.
struct TrialDescriptor
{
  bool deviceCompatible{};  // CBMC::rigidTrialGPUCompatible for the force field, the component and the box
  bool gridded{};           // one of its sites reads an interpolation grid
  bool usesCBMC{};          // it has a move that scores trial positions
  bool rigidCO2{};          // CBMC::rigidCO2Composition
};

// The description is made from the declared species and from the options of the run, never from the population
// of the moment: an adsorption box that starts empty has the description of the species it will hold.
struct SystemDescriptor
{
  // The species.
  std::size_t components{};  // declared components
  ModelTraits model{};       // the built-in model of a single component, empty for a mixture and for another name
  bool guestRigid{};         // the first component is rigid
  bool guestSwappable{};     // the first component has a move that changes its number
  std::size_t molecules{};   // whole molecules at the start

  // The host.
  bool framework{};
  bool frameworkRigid{};
  bool externalField{};

  // The run.
  bool transitionMatrix{};
  bool binaryRestart{};
  bool anisotropicVolumeMoves{};
  std::size_t blockLength{};  // MBXCBMCBlockLength, 0 without a block

  // The convergence of the dipoles: the tolerance of the MBX settings is known and at most 1e-22.
  bool tightDipoleTolerance{};

  // An explicit PrintHostGuestTerms with angular host-guest rows: the pair sums stay on the CPU.
  bool hostGuestLog{};

  std::vector<TrialDescriptor> trials{};

  constexpr bool single() const noexcept { return components == 1; }

  // Statements about the declared species and the host that the acceleration plan, AutoTune, the input reader
  // and the checks of a continuation share. What a run adds to them (the kind of simulation, the device, an
  // option) is said where it is read.
  constexpr bool pureWater() const noexcept { return single() && model.water; }
  // co2 or co2cm590
  constexpr bool pureCarbonDioxide() const noexcept { return single() && model.carbonDioxide(); }
  constexpr bool rigidWater() const noexcept { return pureWater() && guestRigid; }
  constexpr bool rigidCarbonDioxide() const noexcept { return pureCarbonDioxide() && guestRigid; }
  constexpr bool rigidFramework() const noexcept { return framework && frameworkRigid; }
  // A box without a framework and without an external field.
  constexpr bool fieldFreeBulk() const noexcept { return !framework && !externalField; }
};

// The questions of the plan about the build, the device and the environment. System-dependent answers (the MBX
// settings and the host of the system) are bound when the probe is made.
struct AccelerationProbe
{
  virtual ~AccelerationProbe() = default;

  // An explicit MBXDevice CUDA, for a build that picks among several device backends.
  virtual void requestCUDA() const {}
  // Throws std::exception with the reason when the build or the machine has no device.
  virtual void requireDevice() const = 0;
  // Whether the environment variable is set to 1.
  virtual bool environment(const char* name) const = 0;
  // The device kernels of the flexible host.
  virtual bool hostIntegrator() const = 0;
  // The dedicated electrostatics of the device for this system and these MBX settings.
  virtual bool dedicatedElectrostatics(bool framework, bool nativeCG, bool frameworkWater, bool bulkCO2) const = 0;
  virtual bool reciprocalDispersion() const = 0;
  virtual bool conditionalWaterGraph() const = 0;
  virtual bool dispersionBase() const = 0;
  // The dispersion base of the whole state, for this system and these MBX settings.
  virtual bool waterDispersionBase() const = 0;
};
}  // namespace raspa_mbx
