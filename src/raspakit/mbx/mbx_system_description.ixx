module;

#include "mbx/system_descriptor.hpp"

export module mbx_system_description;

import system;

/// The description of a system that the MBX code above the engine reads: the declared species, the host and
/// the settings of the run that its cases are told apart by ('mbx/system_descriptor.hpp'). The acceleration
/// plan, AutoTune, the input reader and the checks of a continuation ask here, so that "bulk water" or "a rigid
/// framework" is one statement about the system and not four.
///
/// The description is of the system as it is now: the reader still changes the options of a system that it
/// builds, so a description is made where it is read and not kept. The kind of run ('transitionMatrix',
/// 'binaryRestart') and the trials of the scoring backend ('trials') are not known to a System: the caller that
/// knows them fills them in.
export raspa_mbx::SystemDescriptor describeMBXSystem(const System& system);
