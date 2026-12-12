#pragma once
#include <cstddef>
// Borrowed for the synchronous scalar call. Coordinates are in RASPA atom order.
struct WaterSolveRequest {
    bool warm, deviceChecks, cacheBlocks, neighbors, fastInterpolation;
    const double* next;
    const double* accepted;
    std::size_t count;
    const void* owner;
};
#if defined(__ELF__) && !defined(MBX_GPU_PME_COMPANION) && !defined(RASPA_MBX_DEVICE_ELECTROSTATICS)
extern "C" __attribute__((weak)) const WaterSolveRequest* mbx_exchange_water_request(const WaterSolveRequest*) noexcept;
static constexpr auto exchangeWaterRequest = &mbx_exchange_water_request;
#elif !defined(MBX_GPU_PME_COMPANION)
static constexpr auto exchangeWaterRequest =
    static_cast<const WaterSolveRequest* (*)(const WaterSolveRequest*) noexcept>(nullptr);
#endif
