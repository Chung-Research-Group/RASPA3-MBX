#pragma once

// The optional companion exports these counters and switches on Linux SG builds.
#if defined(__ELF__) && !defined(RASPA_MBX_DEVICE_ELECTROSTATICS)
#include "molecular_pcg.h"
#include "induction_stream_overlap.h"
static constexpr auto setOverlap = &mbx_gpu_pme_set_induction_stream_overlap;
static constexpr auto setGuess = &mbx_gpu_pme_set_induction_geometry_guess;
static constexpr auto overlapCalls = &mbx_gpu_pme_induction_stream_overlap_calls;
static constexpr auto guessCalls = &mbx_gpu_pme_induction_geometry_guess_calls;
#else
static constexpr auto setOverlap = static_cast<int (*)(int) noexcept>(nullptr);
static constexpr auto setGuess = static_cast<int (*)(int) noexcept>(nullptr);
static constexpr auto overlapCalls = static_cast<unsigned long long (*)() noexcept>(nullptr);
static constexpr auto guessCalls = static_cast<unsigned long long (*)() noexcept>(nullptr);
#endif
