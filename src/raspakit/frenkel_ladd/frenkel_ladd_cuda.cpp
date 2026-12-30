module;

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

extern "C" const char* raspa_get_frenkel_ladd_cuda_ptx() noexcept;

module frenkel_ladd_cuda;

import std;

import double3;
import double3x3;
import finite_value;
import frenkel_ladd_analysis;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import int3;
import json;
import randomnumbers;

namespace FrenkelLadd
{
namespace
{
using CUresult = int;
using CUdevice = int;
struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;
struct CUgraph_st;
struct CUgraphExec_st;
struct CUgraphNode_st;
using CUcontext = CUctx_st*;
using CUmodule = CUmod_st*;
using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*;
using CUgraph = CUgraph_st*;
using CUgraphExec = CUgraphExec_st*;
using CUgraphNode = CUgraphNode_st*;
using CUdeviceptr = unsigned long long;
using CUdevice_attribute = int;
using CUjit_option = int;

constexpr CUresult kCudaSuccess = 0;
constexpr CUdevice_attribute kAttrMultiprocessorCount = 16;
constexpr CUdevice_attribute kAttrComputeCapabilityMajor = 75;
constexpr CUdevice_attribute kAttrComputeCapabilityMinor = 76;
constexpr CUjit_option kJitErrorLogBuffer = 5;
constexpr CUjit_option kJitErrorLogBufferSizeBytes = 6;
constexpr unsigned int kStreamNonBlocking = 0x1u;
constexpr int kStreamCaptureModeThreadLocal = 1;

using FnCuInit = CUresult (*)(unsigned int);
using FnCuGetErrorName = CUresult (*)(CUresult, const char**);
using FnCuGetErrorString = CUresult (*)(CUresult, const char**);
using FnCuDeviceGetCount = CUresult (*)(int*);
using FnCuDeviceGet = CUresult (*)(CUdevice*, int);
using FnCuDeviceGetName = CUresult (*)(char*, int, CUdevice);
using FnCuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);
using FnCuDevicePrimaryCtxRetain = CUresult (*)(CUcontext*, CUdevice);
using FnCuDevicePrimaryCtxRelease = CUresult (*)(CUdevice);
using FnCuCtxSetCurrent = CUresult (*)(CUcontext);
using FnCuStreamCreate = CUresult (*)(CUstream*, unsigned int);
using FnCuStreamDestroy = CUresult (*)(CUstream);
using FnCuStreamSynchronize = CUresult (*)(CUstream);
using FnCuMemAlloc = CUresult (*)(CUdeviceptr*, size_t);
using FnCuMemFree = CUresult (*)(CUdeviceptr);
using FnCuMemcpyHtoD = CUresult (*)(CUdeviceptr, const void*, size_t);
using FnCuMemcpyDtoH = CUresult (*)(void*, CUdeviceptr, size_t);
using FnCuMemcpyHtoDAsync = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
using FnCuMemcpyDtoHAsync = CUresult (*)(void*, CUdeviceptr, size_t, CUstream);
using FnCuMemcpyDtoDAsync = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
using FnCuModuleLoadDataEx = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
using FnCuModuleUnload = CUresult (*)(CUmodule);
using FnCuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using FnCuLaunchKernel = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, CUstream, void**, void**);
using FnCuStreamBeginCapture = CUresult (*)(CUstream, int);
using FnCuStreamEndCapture = CUresult (*)(CUstream, CUgraph*);
using FnCuGraphInstantiateWithFlags = CUresult (*)(CUgraphExec*, CUgraph, unsigned long long);
using FnCuGraphInstantiateV2 = CUresult (*)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
using FnCuGraphLaunch = CUresult (*)(CUgraphExec, CUstream);
using FnCuGraphExecDestroy = CUresult (*)(CUgraphExec);
using FnCuGraphDestroy = CUresult (*)(CUgraph);

#if defined(_WIN32)
using LibHandle = HMODULE;
LibHandle openDynamicLib(const char* name) noexcept { return LoadLibraryA(name); }
void* lookupSymbol(LibHandle h, const char* name) noexcept { return reinterpret_cast<void*>(GetProcAddress(h, name)); }
constexpr const char* kDriverCandidates[] = {"nvcuda.dll"};
#else
using LibHandle = void*;
LibHandle openDynamicLib(const char* name) noexcept { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
void* lookupSymbol(LibHandle h, const char* name) noexcept { return dlsym(h, name); }
#if defined(__APPLE__)
constexpr const char* kDriverCandidates[] = {"libcuda.dylib"};
#else
constexpr const char* kDriverCandidates[] = {"libcuda.so.1", "libcuda.so"};
#endif
#endif

struct alignas(16) GPUAtomCoordTypeHost
{
  double x{};
  double y{};
  double z{};
  int type{};
  int pad{};
};

struct GPUBondTermHost
{
  int coeffType{};
  int s0{};
  int s1{};
  int shift1From0{};
};

struct GPUBondCoeffHost
{
  int style{};
  int pad{};
  double k{};
  double r0{};
  double p3{};
  double p4{};
};

struct GPUAngleTermHost
{
  int coeffType{};
  int s0{};
  int s1{};
  int s2{};
  int shift0From1{};
  int shift2From1{};
};

struct GPUAngleCoeffHost
{
  int style{};
  int periodicityN{};
  double kOrC{};
  double c0OrB{};
  double c1{};
  double c2{};
};

struct GPUDihedralTermHost
{
  int coeffType{};
  int s0{};
  int s1{};
  int s2{};
  int s3{};
  int shift1From0{};
  int shift2From1{};
  int shift3From2{};
};

struct GPUDihedralCoeffHost
{
  int style{};
  int signD{};
  int periodicityN{};
  int pad{};
  double p0{};
  double p1{};
  double p2{};
  double p3{};
  double p4{};
};

struct GPUImproperGroupHost
{
  int sCenter{};
  int sNb[3]{};
  int shiftNb[3]{};
  int coeffType[3]{};
  unsigned int permPacked{};
  int pad{};
};

struct GPUFallbackImproperHost
{
  int coeffType{};
  int s0{};
  int s1{};
  int s2{};
  int s3{};
  int shift1From0{};
  int shift2From0{};
  int shift3From0{};
};

struct GPUImproperCoeffHost
{
  int style{};
  int pad{};
  double k{};
  double c0{};
  double c1{};
  double c2{};
};

struct GPULJPairPrecompHost
{
  double lj1{};
  double lj2{};
  double lj3{};
  double lj4{};
  double offset{};
};

struct GPUSpecialPairTermHost
{
  int s0{};
  int s1{};
  int shift1From0{};
  int pad{};
  double scaleLJ{};
  double scaleCoul{};
};

struct GPUExcludedTargetHost
{
  unsigned int slotB{};
  int ox{};
  int oy{};
  int oz{};
  auto operator<=>(const GPUExcludedTargetHost&) const = default;
};

struct GPUStepInputHost
{
  double lambdaVal{};
  double csvrZ{};
  double csvrY{};
  unsigned long long stepIndex{};
  int recordIdx{};
  int monitorRecordIdx{-1};
};

struct GPUStepRecordHost
{
  double uReal{};
  double uEC{};
  double dEnergy{};
  double lambda{};
  double comX{};
  double comY{};
  double comZ{};
  double resFx{};
  double resFy{};
  double resFz{};
  double forceResidualNorm{};
};

struct GPUFireControlHost
{
  double dt{};
  double alpha{};
  double prevPE{};
  double lastPower{};
  double initialPE{};
  double finalPE{};
  double maxForceNorm{};
  int positiveSteps{};
  int iterations{};
  int evaluations{};
  int pendingCheck{};
  int converged{};
};

struct GPUNphStepInputHost
{
  double csvrZ{};
  double csvrY{};
  int sampleRecordIdx{-1};
  int pad{};
};

int encodeBondedRelativeShift(const int3& s)
{
  if (s.x >= -1 && s.x <= 1 && s.y >= -1 && s.y <= 1 && s.z >= -1 && s.z <= 1)
  {
    return (s.x + 1) * 9 + (s.y + 1) * 3 + (s.z + 1);
  }
  if (s.x < -512 || s.x > 511 || s.y < -512 || s.y > 511 || s.z < -512 || s.z > 511)
  {
    throw std::runtime_error("[FrenkelLadd][CUDA]: bonded periodic offset exceeded 10-bit packing bound");
  }
  const int packed10 = ((s.x + 512) & 1023) | (((s.y + 512) & 1023) << 10) | (((s.z + 512) & 1023) << 20);
  return 27 + packed10;
}

struct CudaDriverRuntime
{
  FnCuInit cuInit{nullptr};
  FnCuGetErrorName cuGetErrorName{nullptr};
  FnCuGetErrorString cuGetErrorString{nullptr};
  FnCuDeviceGetCount cuDeviceGetCount{nullptr};
  FnCuDeviceGet cuDeviceGet{nullptr};
  FnCuDeviceGetName cuDeviceGetName{nullptr};
  FnCuDeviceGetAttribute cuDeviceGetAttribute{nullptr};
  FnCuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain{nullptr};
  FnCuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease{nullptr};
  FnCuCtxSetCurrent cuCtxSetCurrent{nullptr};
  FnCuStreamCreate cuStreamCreate{nullptr};
  FnCuStreamDestroy cuStreamDestroy{nullptr};
  FnCuStreamSynchronize cuStreamSynchronize{nullptr};
  FnCuMemAlloc cuMemAlloc{nullptr};
  FnCuMemFree cuMemFree{nullptr};
  FnCuMemcpyHtoD cuMemcpyHtoD{nullptr};
  FnCuMemcpyDtoH cuMemcpyDtoH{nullptr};
  FnCuMemcpyHtoDAsync cuMemcpyHtoDAsync{nullptr};
  FnCuMemcpyDtoHAsync cuMemcpyDtoHAsync{nullptr};
  FnCuMemcpyDtoDAsync cuMemcpyDtoDAsync{nullptr};
  FnCuModuleLoadDataEx cuModuleLoadDataEx{nullptr};
  FnCuModuleUnload cuModuleUnload{nullptr};
  FnCuModuleGetFunction cuModuleGetFunction{nullptr};
  FnCuLaunchKernel cuLaunchKernel{nullptr};

  FnCuStreamBeginCapture cuStreamBeginCapture{nullptr};
  FnCuStreamEndCapture cuStreamEndCapture{nullptr};
  FnCuGraphInstantiateWithFlags cuGraphInstantiateWithFlags{nullptr};
  FnCuGraphInstantiateV2 cuGraphInstantiateV2{nullptr};
  FnCuGraphLaunch cuGraphLaunch{nullptr};
  FnCuGraphExecDestroy cuGraphExecDestroy{nullptr};
  FnCuGraphDestroy cuGraphDestroy{nullptr};

  bool available{false};
  bool graphsSupported{false};
  std::string status{};
  CUdevice device{0};
  CUcontext context{nullptr};
  CUmodule ptxModule{nullptr};
  int ccMajor{0};
  int ccMinor{0};
  int smCount{0};

  CUfunction fnPackAtomsAndZeroScalars{nullptr};
  CUfunction fnCheckSkinDisplacement{nullptr};
  CUfunction fnClearBinsIfNeeded{nullptr};
  CUfunction fnBinAtomsIfNeeded{nullptr};
  CUfunction fnBuildFullNeighborsIfNeeded{nullptr};
  CUfunction fnPruneNeighborsIfNeeded{nullptr};
  CUfunction fnClearRebuildFlags{nullptr};
  CUfunction fnEvalNonbondedLJWarp4{nullptr};
  CUfunction fnEvalAllBonded{nullptr};
  CUfunction fnVerletHalfKickDriftWrapAndSkin{nullptr};
  CUfunction fnSwitchingPostStage1{nullptr};
  CUfunction fnSwitchingPostStage2{nullptr};
  CUfunction fnSwitchingCsvrStage2b{nullptr};
  CUfunction fnSwitchingCsvrStage3{nullptr};
  CUfunction fnVerletSecondHalfKick{nullptr};
  CUfunction fnLangevinBaoabHalf1AndO{nullptr};
  CUfunction fnLangevinBaoabProjectAndWrap{nullptr};
  CUfunction fnLangevinPostStage3{nullptr};
  CUfunction fnFireReduceStage1{nullptr};
  CUfunction fnFireInitControl{nullptr};
  CUfunction fnFireControlAndVelStage2{nullptr};
  CUfunction fnFireStepWrapAndSkinStage3{nullptr};
  CUfunction fnFireCommitControlAndClearFlags{nullptr};
  CUfunction fnNphStage1KineticReduce{nullptr};
  CUfunction fnNphStage1bPropagateAndWrap{nullptr};
  CUfunction fnNphCommitPropagatedCell{nullptr};
  CUfunction fnNphCommitBuildCellAndClearFlags{nullptr};
  CUfunction fnNphStage2HalfKickAndReduce{nullptr};
  CUfunction fnNphStage3Baro2AndRemoveVcm{nullptr};
  CUfunction fnNphStage4CsvrAndSample{nullptr};

  std::string formatError(CUresult res) const
  {
    const char* name = nullptr;
    const char* desc = nullptr;
    if (this->cuGetErrorName != nullptr) this->cuGetErrorName(res, &name);
    if (this->cuGetErrorString != nullptr) this->cuGetErrorString(res, &desc);
    return std::format("{} ({})", name != nullptr ? name : "CUDA_ERROR", desc != nullptr ? desc : "unknown");
  }

  void check(CUresult res, std::string_view op) const
  {
    if (res != kCudaSuccess)
    {
      throw std::runtime_error(std::format("[FrenkelLadd][CUDA]: {} failed: {}", op, this->formatError(res)));
    }
  }

  void ensureCurrentContext() const { this->check(this->cuCtxSetCurrent(this->context), "cuCtxSetCurrent"); }

  CUresult instantiateGraph(CUgraphExec* outExec, CUgraph graph) const noexcept
  {
    if (this->cuGraphInstantiateWithFlags != nullptr)
    {
      return this->cuGraphInstantiateWithFlags(outExec, graph, 0ull);
    }
    if (this->cuGraphInstantiateV2 != nullptr)
    {
      return this->cuGraphInstantiateV2(outExec, graph, nullptr, nullptr, 0uz);
    }
    return -1;
  }

  CudaDriverRuntime()
  {
    LibHandle lib = nullptr;
    for (const char* cand : kDriverCandidates)
    {
      lib = openDynamicLib(cand);
      if (lib != nullptr) break;
    }
    if (lib == nullptr)
    {
      this->status = "CUDA driver library (libcuda / nvcuda.dll) not found";
      return;
    }

    std::string missing;
    auto sym = [&](const char* name, auto& fnPtr)
    {
      fnPtr = reinterpret_cast<std::remove_reference_t<decltype(fnPtr)>>(lookupSymbol(lib, name));
      if (fnPtr == nullptr)
      {
        if (!missing.empty()) missing += ", ";
        missing += name;
      }
    };
    auto optSym = [&](const char* name, auto& fnPtr)
    { fnPtr = reinterpret_cast<std::remove_reference_t<decltype(fnPtr)>>(lookupSymbol(lib, name)); };

    sym("cuInit", this->cuInit);
    sym("cuGetErrorName", this->cuGetErrorName);
    sym("cuGetErrorString", this->cuGetErrorString);
    sym("cuDeviceGetCount", this->cuDeviceGetCount);
    sym("cuDeviceGet", this->cuDeviceGet);
    sym("cuDeviceGetName", this->cuDeviceGetName);
    sym("cuDeviceGetAttribute", this->cuDeviceGetAttribute);
    sym("cuDevicePrimaryCtxRetain", this->cuDevicePrimaryCtxRetain);
    sym("cuDevicePrimaryCtxRelease_v2", this->cuDevicePrimaryCtxRelease);
    sym("cuCtxSetCurrent", this->cuCtxSetCurrent);
    sym("cuStreamCreate", this->cuStreamCreate);
    sym("cuStreamDestroy_v2", this->cuStreamDestroy);
    sym("cuStreamSynchronize", this->cuStreamSynchronize);
    sym("cuMemAlloc_v2", this->cuMemAlloc);
    sym("cuMemFree_v2", this->cuMemFree);
    sym("cuMemcpyHtoD_v2", this->cuMemcpyHtoD);
    sym("cuMemcpyDtoH_v2", this->cuMemcpyDtoH);
    sym("cuMemcpyHtoDAsync_v2", this->cuMemcpyHtoDAsync);
    sym("cuMemcpyDtoHAsync_v2", this->cuMemcpyDtoHAsync);
    sym("cuMemcpyDtoDAsync_v2", this->cuMemcpyDtoDAsync);
    sym("cuModuleLoadDataEx", this->cuModuleLoadDataEx);
    sym("cuModuleUnload", this->cuModuleUnload);
    sym("cuModuleGetFunction", this->cuModuleGetFunction);
    sym("cuLaunchKernel", this->cuLaunchKernel);

    optSym("cuStreamBeginCapture_v2", this->cuStreamBeginCapture);
    if (this->cuStreamBeginCapture == nullptr) optSym("cuStreamBeginCapture", this->cuStreamBeginCapture);
    optSym("cuStreamEndCapture", this->cuStreamEndCapture);
    optSym("cuGraphInstantiateWithFlags", this->cuGraphInstantiateWithFlags);
    optSym("cuGraphInstantiate_v2", this->cuGraphInstantiateV2);
    if (this->cuGraphInstantiateV2 == nullptr) optSym("cuGraphInstantiate", this->cuGraphInstantiateV2);
    optSym("cuGraphLaunch", this->cuGraphLaunch);
    optSym("cuGraphExecDestroy", this->cuGraphExecDestroy);
    optSym("cuGraphDestroy", this->cuGraphDestroy);

    this->graphsSupported =
        (this->cuStreamBeginCapture != nullptr && this->cuStreamEndCapture != nullptr &&
         (this->cuGraphInstantiateWithFlags != nullptr || this->cuGraphInstantiateV2 != nullptr) &&
         this->cuGraphLaunch != nullptr && this->cuGraphExecDestroy != nullptr && this->cuGraphDestroy != nullptr);

    if (!missing.empty())
    {
      this->status = std::format("CUDA driver missing symbols: {}", missing);
      return;
    }

    const CUresult initRes = this->cuInit(0u);
    if (initRes != kCudaSuccess)
    {
      this->status = std::format("cuInit failed: {}", this->formatError(initRes));
      return;
    }

    int count = 0;
    if (this->cuDeviceGetCount(&count) != kCudaSuccess || count < 1)
    {
      this->status = "No CUDA GPU devices detected";
      return;
    }

    if (this->cuDeviceGet(&this->device, 0) != kCudaSuccess)
    {
      this->status = "cuDeviceGet(0) failed";
      return;
    }

    char devName[256] = {};
    this->cuDeviceGetName(devName, 255, this->device);
    this->cuDeviceGetAttribute(&this->ccMajor, kAttrComputeCapabilityMajor, this->device);
    this->cuDeviceGetAttribute(&this->ccMinor, kAttrComputeCapabilityMinor, this->device);
    this->cuDeviceGetAttribute(&this->smCount, kAttrMultiprocessorCount, this->device);

    if (this->ccMajor < 7)
    {
      this->status = std::format("GPU '{}' has compute capability {}.{} (< 7.0 required for FP64 PTX)", devName,
                                 this->ccMajor, this->ccMinor);
      return;
    }

    const CUresult ctxRes = this->cuDevicePrimaryCtxRetain(&this->context, this->device);
    if (ctxRes != kCudaSuccess || this->cuCtxSetCurrent(this->context) != kCudaSuccess)
    {
      this->status = std::format("Failed to retain CUDA primary context on '{}'", devName);
      return;
    }

    std::array<char, 8192> jitErrLog{};
    CUjit_option opts[2] = {kJitErrorLogBuffer, kJitErrorLogBufferSizeBytes};
    void* optVals[2] = {jitErrLog.data(), reinterpret_cast<void*>(static_cast<std::uintptr_t>(jitErrLog.size() - 1))};
    const CUresult modRes =
        this->cuModuleLoadDataEx(&this->ptxModule, raspa_get_frenkel_ladd_cuda_ptx(), 2u, opts, optVals);
    if (modRes != kCudaSuccess)
    {
      this->status =
          std::format("cuModuleLoadDataEx failed: {} | log: {}", this->formatError(modRes), jitErrLog.data());
      return;
    }

    auto loadKernel = [&](const char* kName, CUfunction& fnOut) -> bool
    { return this->cuModuleGetFunction(&fnOut, this->ptxModule, kName) == kCudaSuccess && fnOut != nullptr; };

    if (!loadKernel("kPackAtomsAndZeroScalars", this->fnPackAtomsAndZeroScalars) ||
        !loadKernel("kCheckSkinDisplacement", this->fnCheckSkinDisplacement) ||
        !loadKernel("kClearBinsIfNeeded", this->fnClearBinsIfNeeded) ||
        !loadKernel("kBinAtomsIfNeeded", this->fnBinAtomsIfNeeded) ||
        !loadKernel("kBuildFullNeighborsIfNeeded", this->fnBuildFullNeighborsIfNeeded) ||
        !loadKernel("kPruneNeighborsIfNeeded", this->fnPruneNeighborsIfNeeded) ||
        !loadKernel("kClearRebuildFlags", this->fnClearRebuildFlags) ||
        !loadKernel("kEvalNonbondedLJWarp4", this->fnEvalNonbondedLJWarp4) ||
        !loadKernel("kEvalAllBonded", this->fnEvalAllBonded) ||
        !loadKernel("kVerletHalfKickDriftWrapAndSkin", this->fnVerletHalfKickDriftWrapAndSkin) ||
        !loadKernel("kSwitchingPostStage1", this->fnSwitchingPostStage1) ||
        !loadKernel("kSwitchingPostStage2", this->fnSwitchingPostStage2) ||
        !loadKernel("kSwitchingCsvrStage2b", this->fnSwitchingCsvrStage2b) ||
        !loadKernel("kSwitchingCsvrStage3", this->fnSwitchingCsvrStage3) ||
        !loadKernel("kVerletSecondHalfKick", this->fnVerletSecondHalfKick) ||
        !loadKernel("kLangevinBaoabHalf1AndO", this->fnLangevinBaoabHalf1AndO) ||
        !loadKernel("kLangevinBaoabProjectAndWrap", this->fnLangevinBaoabProjectAndWrap) ||
        !loadKernel("kLangevinPostStage3", this->fnLangevinPostStage3) ||
        !loadKernel("kFireReduceStage1", this->fnFireReduceStage1) ||
        !loadKernel("kFireInitControl", this->fnFireInitControl) ||
        !loadKernel("kFireControlAndVelStage2", this->fnFireControlAndVelStage2) ||
        !loadKernel("kFireStepWrapAndSkinStage3", this->fnFireStepWrapAndSkinStage3) ||
        !loadKernel("kFireCommitControlAndClearFlags", this->fnFireCommitControlAndClearFlags) ||
        !loadKernel("kNphStage1KineticReduce", this->fnNphStage1KineticReduce) ||
        !loadKernel("kNphStage1bPropagateAndWrap", this->fnNphStage1bPropagateAndWrap) ||
        !loadKernel("kNphCommitPropagatedCell", this->fnNphCommitPropagatedCell) ||
        !loadKernel("kNphCommitBuildCellAndClearFlags", this->fnNphCommitBuildCellAndClearFlags) ||
        !loadKernel("kNphStage2HalfKickAndReduce", this->fnNphStage2HalfKickAndReduce) ||
        !loadKernel("kNphStage3Baro2AndRemoveVcm", this->fnNphStage3Baro2AndRemoveVcm) ||
        !loadKernel("kNphStage4CsvrAndSample", this->fnNphStage4CsvrAndSample))
    {
      this->status = "Failed to resolve one or more PTX kernel functions";
      return;
    }

    this->available = true;
    this->status = std::format("{} (CC {}.{}, {} SMs)", devName, this->ccMajor, this->ccMinor, this->smCount);
  }
};

const CudaDriverRuntime& cudaRuntime()
{
  static const CudaDriverRuntime instance{};
  return instance;
}

struct ScopedDeviceBuffer
{
  const CudaDriverRuntime* rt{nullptr};
  CUdeviceptr ptr{0};
  std::size_t bytes{0};

  ScopedDeviceBuffer() = default;
  ScopedDeviceBuffer(const CudaDriverRuntime& runtime, std::size_t numBytes) : rt(&runtime)
  {
    this->allocate(runtime, numBytes);
  }
  ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
  ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
  ScopedDeviceBuffer(ScopedDeviceBuffer&& other) noexcept : rt(other.rt), ptr(other.ptr), bytes(other.bytes)
  {
    other.ptr = 0;
    other.bytes = 0;
  }
  ScopedDeviceBuffer& operator=(ScopedDeviceBuffer&& other) noexcept
  {
    if (this != &other)
    {
      this->reset();
      this->rt = other.rt;
      this->ptr = other.ptr;
      this->bytes = other.bytes;
      other.ptr = 0;
      other.bytes = 0;
    }
    return *this;
  }
  ~ScopedDeviceBuffer() { this->reset(); }

  void reset() noexcept
  {
    if (this->ptr != 0 && this->rt != nullptr)
    {
      this->rt->cuCtxSetCurrent(this->rt->context);
      this->rt->cuMemFree(this->ptr);
    }
    this->ptr = 0;
    this->bytes = 0;
  }

  void allocate(const CudaDriverRuntime& runtime, std::size_t numBytes)
  {
    this->reset();
    this->rt = &runtime;
    const std::size_t allocBytes = std::max<std::size_t>(numBytes, 16uz);
    runtime.ensureCurrentContext();
    runtime.check(runtime.cuMemAlloc(&this->ptr, allocBytes), "cuMemAlloc");
    this->bytes = allocBytes;
  }

  void ensureSize(const CudaDriverRuntime& runtime, std::size_t minBytes)
  {
    if (this->ptr == 0 || this->bytes < minBytes)
    {
      this->allocate(runtime, minBytes);
    }
  }
};

struct ScopedCudaGraphExec
{
  const CudaDriverRuntime* rt{nullptr};
  CUgraphExec exec{nullptr};

  ScopedCudaGraphExec() = default;
  ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
  ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
  ~ScopedCudaGraphExec() { this->reset(); }

  void reset() noexcept
  {
    if (this->exec != nullptr && this->rt != nullptr && this->rt->cuGraphExecDestroy != nullptr)
    {
      this->rt->cuCtxSetCurrent(this->rt->context);
      this->rt->cuGraphExecDestroy(this->exec);
    }
    this->exec = nullptr;
  }

  template <typename CaptureBody>
  bool capture(const CudaDriverRuntime& runtime, CUstream stream, CaptureBody&& body)
  {
    this->reset();
    if (!runtime.graphsSupported) return false;
    this->rt = &runtime;
    if (runtime.cuStreamBeginCapture(stream, kStreamCaptureModeThreadLocal) != kCudaSuccess)
    {
      return false;
    }
    CUgraph graph = nullptr;
    try
    {
      body();
    }
    catch (...)
    {
      runtime.cuStreamEndCapture(stream, &graph);
      if (graph != nullptr) runtime.cuGraphDestroy(graph);
      return false;
    }
    if (runtime.cuStreamEndCapture(stream, &graph) != kCudaSuccess || graph == nullptr)
    {
      if (graph != nullptr) runtime.cuGraphDestroy(graph);
      return false;
    }
    const CUresult instRes = runtime.instantiateGraph(&this->exec, graph);
    runtime.cuGraphDestroy(graph);
    if (instRes != kCudaSuccess || this->exec == nullptr)
    {
      this->exec = nullptr;
      return false;
    }
    return true;
  }
};

std::array<double, 9> packCellHost(const FLCell& c) noexcept
{
  return {c.origin.x, c.origin.y, c.origin.z, c.lx, c.ly, c.lz, c.xy, c.xz, c.yz};
}

bool cellsMatchExact(const FLCell& a, const FLCell& b) noexcept
{
  return a.origin == b.origin && a.lx == b.lx && a.ly == b.ly && a.lz == b.lz && a.xy == b.xy && a.xz == b.xz &&
         a.yz == b.yz;
}

struct GridBinConfig
{
  int nxBins{0};
  int nyBins{0};
  int nzBins{0};
  int kStencil{0};
  int sxMax{1};
  int syMax{1};
  int szMax{1};
  int totalBins{1};
  double buildRadiusSq{0.0};
};

GridBinConfig computeGridBinConfig(const FLCell& cell, double cutoffA, double skinA) noexcept
{
  GridBinConfig cfg{};
  const double buildRadius = cutoffA + skinA;
  cfg.buildRadiusSq = buildRadius * buildRadius;
  const double3 widths = cell.perpendicularHeights();

  cfg.sxMax = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.x)));
  cfg.syMax = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.y)));
  cfg.szMax = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.z)));

  const int nx2 = static_cast<int>(std::floor((2.0 * widths.x) / buildRadius));
  const int ny2 = static_cast<int>(std::floor((2.0 * widths.y) / buildRadius));
  const int nz2 = static_cast<int>(std::floor((2.0 * widths.z) / buildRadius));
  if (nx2 >= 5 && ny2 >= 5 && nz2 >= 5)
  {
    cfg.kStencil = 2;
    cfg.nxBins = nx2;
    cfg.nyBins = ny2;
    cfg.nzBins = nz2;
    cfg.totalBins = nx2 * ny2 * nz2;
  }
  else
  {
    const int nx1 = static_cast<int>(std::floor(widths.x / buildRadius));
    const int ny1 = static_cast<int>(std::floor(widths.y / buildRadius));
    const int nz1 = static_cast<int>(std::floor(widths.z / buildRadius));
    if (nx1 >= 3 && ny1 >= 3 && nz1 >= 3)
    {
      cfg.kStencil = 1;
      cfg.nxBins = nx1;
      cfg.nyBins = ny1;
      cfg.nzBins = nz1;
      cfg.totalBins = nx1 * ny1 * nz1;
    }
  }
  return cfg;
}

void throwFromGpuErrorCode(int err)
{
  if (err == 1) throw std::runtime_error("[FrenkelLadd][CUDA]: zero bond distance encountered");
  if (err == 2) throw std::runtime_error("[FrenkelLadd][CUDA]: degenerate vector norm in angle/dihedral/improper");
  if (err == 3) throw std::runtime_error("[FrenkelLadd][CUDA]: overlapping non-bonded atoms encountered");
  if (err == 4) throw std::runtime_error("[FrenkelLadd][CUDA]: zero or non-finite COM-relative kinetic energy in CSVR");
  if (err == 6) throw std::runtime_error("[FrenkelLadd][CUDA]: periodic image shift exceeded 10-bit packing bound");
  throw std::runtime_error(std::format("[FrenkelLadd][CUDA]: kernel reported error code {}", err));
}

struct FLCudaForceFieldBackend final : FLForceFieldEvaluator::FLDeviceBackend
{
  const CudaDriverRuntime& rt;
  CUstream stream{nullptr};

  int nAtoms{0};
  int ljStride{0};
  double ljCutoffA{12.5};
  double coulCutoffA{0.0};
  double cutoffA{12.5};
  double skinA{2.0};
  bool useDualList{false};
  double pruneSkinA{0.0};
  double innerCutoffSq{0.0};

  int coulStyle{0};
  double qqrd2eEff{332.06371};
  double coulAlpha{0.20};
  double twoAlphaInvSqrtPi{0.0};
  double coulShiftA{0.0};
  double coulShiftB{0.0};
  double selfCoulEnergy{0.0};

  int nBonds{0};
  int nAngles{0};
  int nDihedrals{0};
  int nImpGroups{0};
  int nFallbackImp{0};
  int nSpecialPairs{0};
  int bEndBonds{0};
  int bEndAngles{0};
  int bEndDiheds{0};
  int bEndImpGroups{0};
  int bEndFallbackImp{0};
  int bTotalBonded{0};

  int maxNeighbors{1024};

  bool neighborListValid{false};
  FLCell buildCell{};
  int3 buildMaxAbsShift{2, 2, 2};

  ScopedDeviceBuffer d_types{};
  ScopedDeviceBuffer d_charges{};
  ScopedDeviceBuffer d_ljTable{};
  ScopedDeviceBuffer d_bonds{};
  ScopedDeviceBuffer d_bondCoeffs{};
  ScopedDeviceBuffer d_angles{};
  ScopedDeviceBuffer d_angleCoeffs{};
  ScopedDeviceBuffer d_dihedrals{};
  ScopedDeviceBuffer d_dihedralCoeffs{};
  ScopedDeviceBuffer d_impGroups{};
  ScopedDeviceBuffer d_fallbackImpropers{};
  ScopedDeviceBuffer d_improperCoeffs{};
  ScopedDeviceBuffer d_specialPairs{};
  ScopedDeviceBuffer d_exclOffsets{};
  ScopedDeviceBuffer d_exclTargets{};

  ScopedDeviceBuffer d_cell{};
  ScopedDeviceBuffer d_rx{};
  ScopedDeviceBuffer d_ry{};
  ScopedDeviceBuffer d_rz{};
  ScopedDeviceBuffer d_atomsPacked{};
  ScopedDeviceBuffer d_buildRx{};
  ScopedDeviceBuffer d_buildRy{};
  ScopedDeviceBuffer d_buildRz{};
  ScopedDeviceBuffer d_pruneRx{};
  ScopedDeviceBuffer d_pruneRy{};
  ScopedDeviceBuffer d_pruneRz{};
  ScopedDeviceBuffer d_posWx{};
  ScopedDeviceBuffer d_posWy{};
  ScopedDeviceBuffer d_posWz{};
  ScopedDeviceBuffer d_sWx{};
  ScopedDeviceBuffer d_sWy{};
  ScopedDeviceBuffer d_sWz{};
  ScopedDeviceBuffer d_wrapIx{};
  ScopedDeviceBuffer d_wrapIy{};
  ScopedDeviceBuffer d_wrapIz{};
  ScopedDeviceBuffer d_binHead{};
  ScopedDeviceBuffer d_binNext{};
  ScopedDeviceBuffer d_outerCounts{};
  ScopedDeviceBuffer d_outerSlots{};
  ScopedDeviceBuffer d_outerShifts{};
  ScopedDeviceBuffer d_neighCounts{};
  ScopedDeviceBuffer d_neighSlots{};
  ScopedDeviceBuffer d_neighShifts{};
  ScopedDeviceBuffer d_fx{};
  ScopedDeviceBuffer d_fy{};
  ScopedDeviceBuffer d_fz{};
  ScopedDeviceBuffer d_energyTerms{};
  ScopedDeviceBuffer d_virial9{};
  ScopedDeviceBuffer d_needsRebuild{};
  ScopedDeviceBuffer d_needsPrune{};
  ScopedDeviceBuffer d_errorCode{};

  std::vector<double> h_rx{};
  std::vector<double> h_ry{};
  std::vector<double> h_rz{};
  std::vector<double> h_fx{};
  std::vector<double> h_fy{};
  std::vector<double> h_fz{};

  explicit FLCudaForceFieldBackend(const FLForceFieldEvaluator& cpu) : rt(cudaRuntime())
  {
    if (!this->rt.available)
    {
      throw std::runtime_error(std::format("[FrenkelLadd][CUDA]: CUDA GPU is unavailable ({})", this->rt.status));
    }
    this->rt.ensureCurrentContext();
    this->rt.check(this->rt.cuStreamCreate(&this->stream, kStreamNonBlocking), "cuStreamCreate");

    this->nAtoms = static_cast<int>(cpu.atomCount);
    this->ljStride = static_cast<int>(cpu.maxAtomType + 1);
    this->ljCutoffA = cpu.ljCutoffA;
    this->coulCutoffA = cpu.coulCutoffA;
    this->cutoffA = cpu.maxCutoffA;
    this->skinA = cpu.neighborSkinA;
    this->useDualList = (this->skinA >= 1.2);
    this->pruneSkinA = this->useDualList ? (0.30 * this->skinA) : 0.0;
    const double innerCut = this->cutoffA + this->pruneSkinA + 1.0e-4;
    this->innerCutoffSq = innerCut * innerCut;
    this->coulStyle = cpu.hasActiveCoulomb ? static_cast<int>(cpu.params.coulombStyle) : 0;
    this->qqrd2eEff = cpu.qqrd2eEff;
    this->coulAlpha = cpu.coulAlpha;
    this->twoAlphaInvSqrtPi = (2.0 * cpu.coulAlpha) / std::sqrt(std::numbers::pi);
    this->coulShiftA = cpu.coulShiftA;
    this->coulShiftB = cpu.coulShiftB;
    this->selfCoulEnergy = cpu.hasActiveCoulomb ? cpu.selfCoulombEnergyKcalMol : 0.0;

    const std::size_t n = cpu.atomCount;
    this->h_rx.resize(n);
    this->h_ry.resize(n);
    this->h_rz.resize(n);
    this->h_fx.resize(n);
    this->h_fy.resize(n);
    this->h_fz.resize(n);

    auto uploadVec = [&](ScopedDeviceBuffer& buf, const auto& vec)
    {
      using Elem = typename std::remove_cvref_t<decltype(vec)>::value_type;
      const std::size_t byteCount = vec.size() * sizeof(Elem);
      buf.allocate(this->rt, std::max<std::size_t>(byteCount, 16uz));
      if (byteCount > 0)
      {
        this->rt.check(this->rt.cuMemcpyHtoD(buf.ptr, vec.data(), byteCount), "cuMemcpyHtoD");
      }
    };

    uploadVec(this->d_types, cpu.typeBySlot);
    uploadVec(this->d_charges, cpu.chargeBySlot);

    std::vector<GPULJPairPrecompHost> ljHost(cpu.ljPrecompTable.size());
    for (std::size_t k = 0; k < cpu.ljPrecompTable.size(); ++k)
    {
      const FLLJPairPrecomp& s = cpu.ljPrecompTable[k];
      ljHost[k] = GPULJPairPrecompHost{s.lj1, s.lj2, s.lj3, s.lj4, s.offset};
    }
    uploadVec(this->d_ljTable, ljHost);

    // Bonds (16-byte compact relative shift representation)
    this->nBonds = static_cast<int>(cpu.bonds.size());
    std::vector<GPUBondTermHost> bondsHost(cpu.bonds.size());
    for (std::size_t k = 0; k < cpu.bonds.size(); ++k)
    {
      const FLResolvedBondTerm& t = cpu.bonds[k];
      bondsHost[k] = GPUBondTermHost{static_cast<int>(t.coeffType), static_cast<int>(t.slots[0]),
                                     static_cast<int>(t.slots[1]), encodeBondedRelativeShift(t.unwrappedOffsetJFromI)};
    }
    std::vector<GPUBondCoeffHost> bondCoeffsHost(cpu.bondCoeffsFlat.size());
    for (std::size_t k = 0; k < cpu.bondCoeffsFlat.size(); ++k)
    {
      const FLBondCoeff& bc = cpu.bondCoeffsFlat[k];
      bondCoeffsHost[k] = GPUBondCoeffHost{static_cast<int>(bc.style), 0, bc.kKcalMolA2, bc.r0A, bc.param3, bc.param4};
    }
    uploadVec(this->d_bonds, bondsHost);
    uploadVec(this->d_bondCoeffs, bondCoeffsHost);

    // Angles (24-byte compact relative shift representation)
    this->nAngles = static_cast<int>(cpu.angles.size());
    std::vector<GPUAngleTermHost> anglesHost(cpu.angles.size());
    for (std::size_t k = 0; k < cpu.angles.size(); ++k)
    {
      const FLResolvedAngleTerm& t = cpu.angles[k];
      anglesHost[k] = GPUAngleTermHost{static_cast<int>(t.coeffType),
                                       static_cast<int>(t.slots[0]),
                                       static_cast<int>(t.slots[1]),
                                       static_cast<int>(t.slots[2]),
                                       encodeBondedRelativeShift(t.unwrappedOffsets[0] - t.unwrappedOffsets[1]),
                                       encodeBondedRelativeShift(t.unwrappedOffsets[2] - t.unwrappedOffsets[1])};
    }
    std::vector<GPUAngleCoeffHost> angleCoeffsHost(cpu.angleCoeffsFlat.size());
    for (std::size_t k = 0; k < cpu.angleCoeffsFlat.size(); ++k)
    {
      const FLAngleCoeff& c = cpu.angleCoeffsFlat[k];
      angleCoeffsHost[k] = GPUAngleCoeffHost{static_cast<int>(c.style), c.periodicityN, c.kOrC, c.c0OrB, c.c1, c.c2};
    }
    uploadVec(this->d_angles, anglesHost);
    uploadVec(this->d_angleCoeffs, angleCoeffsHost);

    // Dihedrals (32-byte compact relative shift representation)
    this->nDihedrals = static_cast<int>(cpu.dihedrals.size());
    std::vector<GPUDihedralTermHost> dihedralsHost(cpu.dihedrals.size());
    for (std::size_t k = 0; k < cpu.dihedrals.size(); ++k)
    {
      const FLResolvedQuadTerm& t = cpu.dihedrals[k];
      dihedralsHost[k] = GPUDihedralTermHost{static_cast<int>(t.coeffType),
                                             static_cast<int>(t.slots[0]),
                                             static_cast<int>(t.slots[1]),
                                             static_cast<int>(t.slots[2]),
                                             static_cast<int>(t.slots[3]),
                                             encodeBondedRelativeShift(t.unwrappedOffsets[1] - t.unwrappedOffsets[0]),
                                             encodeBondedRelativeShift(t.unwrappedOffsets[2] - t.unwrappedOffsets[1]),
                                             encodeBondedRelativeShift(t.unwrappedOffsets[3] - t.unwrappedOffsets[2])};
    }
    std::vector<GPUDihedralCoeffHost> dihedralCoeffsHost(cpu.dihedralCoeffsFlat.size());
    for (std::size_t k = 0; k < cpu.dihedralCoeffsFlat.size(); ++k)
    {
      const FLDihedralCoeff& c = cpu.dihedralCoeffsFlat[k];
      if (c.style == FLDihedralStyle::Opls)
      {
        const double k1 = c.kKcalMol;
        const double k2 = c.k2KcalMol;
        const double k3 = c.k3KcalMol;
        const double k4 = c.k4KcalMol;
        dihedralCoeffsHost[k] = GPUDihedralCoeffHost{
            1, 1, 1, 0, 0.5 * k1 + k2 + 0.5 * k3, 0.5 * k1 - 1.5 * k3, -k2 + 4.0 * k4, 2.0 * k3, -4.0 * k4};
      }
      else
      {
        dihedralCoeffsHost[k] = GPUDihedralCoeffHost{
            0, c.signD, c.periodicityN, 0, c.kKcalMol, c.kKcalMol * static_cast<double>(c.signD), 0.0, 0.0, 0.0};
      }
    }
    uploadVec(this->d_dihedrals, dihedralsHost);
    uploadVec(this->d_dihedralCoeffs, dihedralCoeffsHost);

    // Impropers: group 3-axis centers into fused GPUImproperGroups (eliminating 3x vector/sqrt work and 78% of
    // central-atom atomicAdds), with fallbackImpropers for any non-groupable rows.
    std::map<std::size_t, std::vector<const FLResolvedQuadTerm*>> impByCenter;
    for (const FLResolvedQuadTerm& t : cpu.impropers)
    {
      impByCenter[t.slots[0]].push_back(&t);
    }
    std::vector<GPUImproperGroupHost> impGroupsHost;
    std::vector<GPUFallbackImproperHost> fallbackImpHost;
    for (const auto& [centerSlot, rows] : impByCenter)
    {
      bool grouped = false;
      if (rows.size() == 3)
      {
        const FLResolvedQuadTerm& r0 = *rows[0];
        const std::array<std::size_t, 3> nbSlots = {r0.slots[1], r0.slots[2], r0.slots[3]};
        const std::array<int3, 3> nbRelOffs = {r0.unwrappedOffsets[1] - r0.unwrappedOffsets[0],
                                               r0.unwrappedOffsets[2] - r0.unwrappedOffsets[0],
                                               r0.unwrappedOffsets[3] - r0.unwrappedOffsets[0]};
        GPUImproperGroupHost grp{};
        grp.sCenter = static_cast<int>(centerSlot);
        for (std::size_t m = 0; m < 3; ++m)
        {
          grp.sNb[m] = static_cast<int>(nbSlots[m]);
          grp.shiftNb[m] = encodeBondedRelativeShift(nbRelOffs[m]);
        }
        bool allMatched = true;
        unsigned int permPacked = 0u;
        for (std::size_t rIdx = 0; rIdx < 3; ++rIdx)
        {
          const FLResolvedQuadTerm& rm = *rows[rIdx];
          grp.coeffType[rIdx] = static_cast<int>(rm.coeffType);
          unsigned int pBits[3] = {255u, 255u, 255u};
          for (std::size_t pos = 0; pos < 3; ++pos)
          {
            const std::size_t candSlot = rm.slots[pos + 1];
            const int3 candOff = rm.unwrappedOffsets[pos + 1] - rm.unwrappedOffsets[0];
            for (unsigned int m = 0; m < 3u; ++m)
            {
              if (nbSlots[m] == candSlot && nbRelOffs[m] == candOff)
              {
                pBits[pos] = m;
                break;
              }
            }
            if (pBits[pos] == 255u) allMatched = false;
          }
          const unsigned int rowByte = (pBits[0] & 3u) | ((pBits[1] & 3u) << 2u) | ((pBits[2] & 3u) << 4u);
          permPacked |= (rowByte << (8u * static_cast<unsigned int>(rIdx)));
        }
        if (allMatched)
        {
          grp.permPacked = permPacked;
          impGroupsHost.push_back(grp);
          grouped = true;
        }
      }
      if (!grouped)
      {
        for (const FLResolvedQuadTerm* rmPtr : rows)
        {
          const FLResolvedQuadTerm& rm = *rmPtr;
          fallbackImpHost.push_back(GPUFallbackImproperHost{
              static_cast<int>(rm.coeffType), static_cast<int>(rm.slots[0]), static_cast<int>(rm.slots[1]),
              static_cast<int>(rm.slots[2]), static_cast<int>(rm.slots[3]),
              encodeBondedRelativeShift(rm.unwrappedOffsets[1] - rm.unwrappedOffsets[0]),
              encodeBondedRelativeShift(rm.unwrappedOffsets[2] - rm.unwrappedOffsets[0]),
              encodeBondedRelativeShift(rm.unwrappedOffsets[3] - rm.unwrappedOffsets[0])});
        }
      }
    }
    this->nImpGroups = static_cast<int>(impGroupsHost.size());
    this->nFallbackImp = static_cast<int>(fallbackImpHost.size());

    std::vector<GPUImproperCoeffHost> improperCoeffsHost(cpu.improperCoeffsFlat.size());
    for (std::size_t k = 0; k < cpu.improperCoeffsFlat.size(); ++k)
    {
      const FLImproperCoeff& c = cpu.improperCoeffsFlat[k];
      improperCoeffsHost[k] = GPUImproperCoeffHost{static_cast<int>(c.style), 0, c.kKcalMol, c.c0, c.c1, c.c2};
    }
    uploadVec(this->d_impGroups, impGroupsHost);
    uploadVec(this->d_fallbackImpropers, fallbackImpHost);
    uploadVec(this->d_improperCoeffs, improperCoeffsHost);

    this->nSpecialPairs = static_cast<int>(cpu.specialPairs.size());
    std::vector<GPUSpecialPairTermHost> specialPairsHost(cpu.specialPairs.size());
    for (std::size_t k = 0; k < cpu.specialPairs.size(); ++k)
    {
      const FLSpecialPairTerm& sp = cpu.specialPairs[k];
      specialPairsHost[k] = GPUSpecialPairTermHost{static_cast<int>(sp.slotA),
                                                   static_cast<int>(sp.slotB),
                                                   encodeBondedRelativeShift(sp.unwrappedOffsetBFromA),
                                                   0,
                                                   sp.scaleLJ,
                                                   sp.scaleCoul};
    }
    uploadVec(this->d_specialPairs, specialPairsHost);

    const int bBonds = (this->nBonds + 127) / 128;
    const int bAngles = (this->nAngles + 127) / 128;
    const int bDiheds = (this->nDihedrals + 127) / 128;
    const int bImpG = (this->nImpGroups + 127) / 128;
    const int bImpF = (this->nFallbackImp + 127) / 128;
    const int bSpec = (this->nSpecialPairs + 127) / 128;
    this->bEndBonds = bBonds;
    this->bEndAngles = this->bEndBonds + bAngles;
    this->bEndDiheds = this->bEndAngles + bDiheds;
    this->bEndImpGroups = this->bEndDiheds + bImpG;
    this->bEndFallbackImp = this->bEndImpGroups + bImpF;
    this->bTotalBonded = this->bEndFallbackImp + bSpec;

    // Bidirectional 1-2 & 1-3 exclusion CSR for full neighbor list
    std::vector<std::vector<GPUExcludedTargetHost>> adjExcl(n);
    for (const FLForceFieldEvaluator::ExcludedPairKey& key : cpu.excluded12And13)
    {
      adjExcl[key.slotA].push_back(GPUExcludedTargetHost{static_cast<unsigned int>(key.slotB), key.ox, key.oy, key.oz});
      if (!(key.slotA == key.slotB && key.ox == 0 && key.oy == 0 && key.oz == 0))
      {
        adjExcl[key.slotB].push_back(
            GPUExcludedTargetHost{static_cast<unsigned int>(key.slotA), -key.ox, -key.oy, -key.oz});
      }
    }
    std::vector<int> exclOffsetsHost(n + 1, 0);
    std::vector<GPUExcludedTargetHost> exclTargetsHost;
    for (std::size_t s = 0; s < n; ++s)
    {
      auto& row = adjExcl[s];
      std::ranges::sort(row);
      const auto uEnd = std::ranges::unique(row);
      row.erase(uEnd.begin(), uEnd.end());
      exclOffsetsHost[s] = static_cast<int>(exclTargetsHost.size());
      exclTargetsHost.insert(exclTargetsHost.end(), row.begin(), row.end());
    }
    exclOffsetsHost[n] = static_cast<int>(exclTargetsHost.size());
    uploadVec(this->d_exclOffsets, exclOffsetsHost);
    uploadVec(this->d_exclTargets, exclTargetsHost);

    // Dynamic per-atom & neighbor buffers
    this->d_cell.allocate(this->rt, 9 * sizeof(double));
    this->d_rx.allocate(this->rt, n * sizeof(double));
    this->d_ry.allocate(this->rt, n * sizeof(double));
    this->d_rz.allocate(this->rt, n * sizeof(double));
    this->d_atomsPacked.allocate(this->rt, n * sizeof(GPUAtomCoordTypeHost));
    this->d_buildRx.allocate(this->rt, n * sizeof(double));
    this->d_buildRy.allocate(this->rt, n * sizeof(double));
    this->d_buildRz.allocate(this->rt, n * sizeof(double));
    this->d_pruneRx.allocate(this->rt, n * sizeof(double));
    this->d_pruneRy.allocate(this->rt, n * sizeof(double));
    this->d_pruneRz.allocate(this->rt, n * sizeof(double));
    this->d_posWx.allocate(this->rt, n * sizeof(double));
    this->d_posWy.allocate(this->rt, n * sizeof(double));
    this->d_posWz.allocate(this->rt, n * sizeof(double));
    this->d_sWx.allocate(this->rt, n * sizeof(double));
    this->d_sWy.allocate(this->rt, n * sizeof(double));
    this->d_sWz.allocate(this->rt, n * sizeof(double));
    this->d_wrapIx.allocate(this->rt, n * sizeof(int));
    this->d_wrapIy.allocate(this->rt, n * sizeof(int));
    this->d_wrapIz.allocate(this->rt, n * sizeof(int));
    this->d_binHead.allocate(this->rt, 4096 * sizeof(int));
    this->d_binNext.allocate(this->rt, n * sizeof(int));
    std::vector<int> zeroNeighCounts(n, 0);
    uploadVec(this->d_outerCounts, zeroNeighCounts);
    uploadVec(this->d_neighCounts, zeroNeighCounts);
    this->allocateNeighborTables(this->maxNeighbors);
    this->d_fx.allocate(this->rt, n * sizeof(double));
    this->d_fy.allocate(this->rt, n * sizeof(double));
    this->d_fz.allocate(this->rt, n * sizeof(double));
    this->d_energyTerms.allocate(this->rt, 6 * sizeof(double));
    this->d_virial9.allocate(this->rt, 9 * sizeof(double));
    this->d_needsRebuild.allocate(this->rt, sizeof(int));
    this->d_needsPrune.allocate(this->rt, sizeof(int));
    this->d_errorCode.allocate(this->rt, sizeof(int));
  }

  ~FLCudaForceFieldBackend() override
  {
    if (this->stream != nullptr)
    {
      this->rt.cuCtxSetCurrent(this->rt.context);
      this->rt.cuStreamSynchronize(this->stream);
      this->rt.cuStreamDestroy(this->stream);
      this->stream = nullptr;
    }
  }

  void allocateNeighborTables(int newMaxNeighbors)
  {
    this->maxNeighbors = newMaxNeighbors;
    const std::size_t nAtomsPad8 = static_cast<std::size_t>((this->nAtoms + 7) & ~7);
    const std::size_t maxNeighPad4 = static_cast<std::size_t>((this->maxNeighbors + 3) & ~3);
    const std::size_t totalEntries = nAtomsPad8 * maxNeighPad4;
    this->d_neighSlots.allocate(this->rt, totalEntries * sizeof(unsigned int));
    this->d_neighShifts.allocate(this->rt, totalEntries * sizeof(int));
    if (this->useDualList)
    {
      this->d_outerSlots.allocate(this->rt, totalEntries * sizeof(unsigned int));
      this->d_outerShifts.allocate(this->rt, totalEntries * sizeof(int));
    }
    this->neighborListValid = false;
  }

  void invalidateNeighborList() override { this->neighborListValid = false; }

  void launch1D(CUfunction fn, int count, int blockSize, void** params) const
  {
    if (count <= 0) return;
    const unsigned int gridX = static_cast<unsigned int>((count + blockSize - 1) / blockSize);
    this->rt.check(this->rt.cuLaunchKernel(fn, gridX, 1u, 1u, static_cast<unsigned int>(blockSize), 1u, 1u, 0u,
                                           this->stream, params, nullptr),
                   "cuLaunchKernel");
  }

  void enqueuePackAtomsAndZeroScalars() const
  {
    const int packCount = std::max(this->nAtoms, 16);
    void* pPack[] = {const_cast<int*>(&this->nAtoms),
                     const_cast<CUdeviceptr*>(&this->d_rx.ptr),
                     const_cast<CUdeviceptr*>(&this->d_ry.ptr),
                     const_cast<CUdeviceptr*>(&this->d_rz.ptr),
                     const_cast<CUdeviceptr*>(&this->d_types.ptr),
                     const_cast<CUdeviceptr*>(&this->d_atomsPacked.ptr),
                     const_cast<CUdeviceptr*>(&this->d_energyTerms.ptr),
                     const_cast<CUdeviceptr*>(&this->d_virial9.ptr)};
    this->launch1D(this->rt.fnPackAtomsAndZeroScalars, packCount, 128, pPack);
  }

  void prepareBinBuffer(const GridBinConfig& binCfg)
  {
    this->d_binHead.ensureSize(this->rt, static_cast<std::size_t>(binCfg.totalBins) * sizeof(int));
  }

  void enqueueNeighborRebuildIfFlagged(const GridBinConfig& binCfg, bool clearFlags = true)
  {
    if (binCfg.kStencil >= 1)
    {
      int totalBinsArg = binCfg.totalBins;
      void* pClear[] = {&totalBinsArg, &this->d_binHead.ptr, &this->d_needsRebuild.ptr};
      this->launch1D(this->rt.fnClearBinsIfNeeded, binCfg.totalBins, 256, pClear);
    }

    int nxArg = binCfg.nxBins;
    int nyArg = binCfg.nyBins;
    int nzArg = binCfg.nzBins;
    int kArg = binCfg.kStencil;
    void* pBin[] = {&this->nAtoms,
                    &this->d_cell.ptr,
                    &this->d_rx.ptr,
                    &this->d_ry.ptr,
                    &this->d_rz.ptr,
                    &this->d_buildRx.ptr,
                    &this->d_buildRy.ptr,
                    &this->d_buildRz.ptr,
                    &this->d_posWx.ptr,
                    &this->d_posWy.ptr,
                    &this->d_posWz.ptr,
                    &this->d_sWx.ptr,
                    &this->d_sWy.ptr,
                    &this->d_sWz.ptr,
                    &this->d_wrapIx.ptr,
                    &this->d_wrapIy.ptr,
                    &this->d_wrapIz.ptr,
                    &nxArg,
                    &nyArg,
                    &nzArg,
                    &kArg,
                    &this->d_binHead.ptr,
                    &this->d_binNext.ptr,
                    &this->d_needsRebuild.ptr};
    this->launch1D(this->rt.fnBinAtomsIfNeeded, this->nAtoms, 128, pBin);

    int sxMaxArg = binCfg.sxMax;
    int syMaxArg = binCfg.syMax;
    int szMaxArg = binCfg.szMax;
    double radSqArg = binCfg.buildRadiusSq;
    CUdeviceptr* buildCountsPtr = this->useDualList ? &this->d_outerCounts.ptr : &this->d_neighCounts.ptr;
    CUdeviceptr* buildSlotsPtr = this->useDualList ? &this->d_outerSlots.ptr : &this->d_neighSlots.ptr;
    CUdeviceptr* buildShiftsPtr = this->useDualList ? &this->d_outerShifts.ptr : &this->d_neighShifts.ptr;
    void* pBuild[] = {&this->nAtoms,
                      &this->d_cell.ptr,
                      &this->d_posWx.ptr,
                      &this->d_posWy.ptr,
                      &this->d_posWz.ptr,
                      &this->d_sWx.ptr,
                      &this->d_sWy.ptr,
                      &this->d_sWz.ptr,
                      &this->d_wrapIx.ptr,
                      &this->d_wrapIy.ptr,
                      &this->d_wrapIz.ptr,
                      &nxArg,
                      &nyArg,
                      &nzArg,
                      &kArg,
                      &sxMaxArg,
                      &syMaxArg,
                      &szMaxArg,
                      &radSqArg,
                      &this->d_binHead.ptr,
                      &this->d_binNext.ptr,
                      &this->d_exclOffsets.ptr,
                      &this->d_exclTargets.ptr,
                      &this->maxNeighbors,
                      buildCountsPtr,
                      buildSlotsPtr,
                      buildShiftsPtr,
                      &this->d_needsRebuild.ptr,
                      &this->d_errorCode.ptr};
    this->launch1D(this->rt.fnBuildFullNeighborsIfNeeded, this->nAtoms, 128, pBuild);

    if (this->useDualList)
    {
      double innerRadSqArg = this->innerCutoffSq;
      void* pPrune[] = {&this->nAtoms,           &this->maxNeighbors,      &innerRadSqArg,
                        &this->d_cell.ptr,       &this->d_atomsPacked.ptr, &this->d_outerCounts.ptr,
                        &this->d_outerSlots.ptr, &this->d_outerShifts.ptr, &this->d_neighCounts.ptr,
                        &this->d_neighSlots.ptr, &this->d_neighShifts.ptr, &this->d_pruneRx.ptr,
                        &this->d_pruneRy.ptr,    &this->d_pruneRz.ptr,     &this->d_needsRebuild.ptr,
                        &this->d_needsPrune.ptr, &this->d_errorCode.ptr};
      this->launch1D(this->rt.fnPruneNeighborsIfNeeded, 4 * this->nAtoms, 128, pPrune);
    }

    if (clearFlags)
    {
      void* pClrFlags[] = {&this->d_needsRebuild.ptr, &this->d_needsPrune.ptr};
      this->launch1D(this->rt.fnClearRebuildFlags, 1, 1, pClrFlags);
    }
  }

  void enqueueForceEvaluation(int virialFlag, int energyFlag = 1) const
  {
    double ljRcSq = this->ljCutoffA * this->ljCutoffA;
    double coulRcSq = this->coulCutoffA * this->coulCutoffA;
    void* pLJ[] = {const_cast<int*>(&this->nAtoms),
                   const_cast<int*>(&this->ljStride),
                   const_cast<int*>(&this->maxNeighbors),
                   &ljRcSq,
                   const_cast<CUdeviceptr*>(&this->d_cell.ptr),
                   const_cast<CUdeviceptr*>(&this->d_atomsPacked.ptr),
                   const_cast<CUdeviceptr*>(&this->d_ljTable.ptr),
                   const_cast<CUdeviceptr*>(&this->d_neighCounts.ptr),
                   const_cast<CUdeviceptr*>(&this->d_neighSlots.ptr),
                   const_cast<CUdeviceptr*>(&this->d_neighShifts.ptr),
                   const_cast<int*>(&this->coulStyle),
                   &coulRcSq,
                   const_cast<double*>(&this->qqrd2eEff),
                   const_cast<double*>(&this->coulAlpha),
                   const_cast<double*>(&this->twoAlphaInvSqrtPi),
                   const_cast<double*>(&this->coulShiftA),
                   const_cast<double*>(&this->coulShiftB),
                   const_cast<double*>(&this->selfCoulEnergy),
                   const_cast<CUdeviceptr*>(&this->d_charges.ptr),
                   &energyFlag,
                   &virialFlag,
                   const_cast<CUdeviceptr*>(&this->d_fx.ptr),
                   const_cast<CUdeviceptr*>(&this->d_fy.ptr),
                   const_cast<CUdeviceptr*>(&this->d_fz.ptr),
                   const_cast<CUdeviceptr*>(&this->d_energyTerms.ptr),
                   const_cast<CUdeviceptr*>(&this->d_virial9.ptr),
                   const_cast<CUdeviceptr*>(&this->d_errorCode.ptr)};
    this->launch1D(this->rt.fnEvalNonbondedLJWarp4, 4 * this->nAtoms, 128, pLJ);

    if (this->bTotalBonded > 0)
    {
      void* pBonded[] = {const_cast<int*>(&this->nBonds),
                         const_cast<int*>(&this->bEndBonds),
                         const_cast<CUdeviceptr*>(&this->d_bonds.ptr),
                         const_cast<CUdeviceptr*>(&this->d_bondCoeffs.ptr),
                         const_cast<int*>(&this->nAngles),
                         const_cast<int*>(&this->bEndAngles),
                         const_cast<CUdeviceptr*>(&this->d_angles.ptr),
                         const_cast<CUdeviceptr*>(&this->d_angleCoeffs.ptr),
                         const_cast<int*>(&this->nDihedrals),
                         const_cast<int*>(&this->bEndDiheds),
                         const_cast<CUdeviceptr*>(&this->d_dihedrals.ptr),
                         const_cast<CUdeviceptr*>(&this->d_dihedralCoeffs.ptr),
                         const_cast<int*>(&this->nImpGroups),
                         const_cast<int*>(&this->bEndImpGroups),
                         const_cast<CUdeviceptr*>(&this->d_impGroups.ptr),
                         const_cast<int*>(&this->nFallbackImp),
                         const_cast<int*>(&this->bEndFallbackImp),
                         const_cast<CUdeviceptr*>(&this->d_fallbackImpropers.ptr),
                         const_cast<CUdeviceptr*>(&this->d_improperCoeffs.ptr),
                         const_cast<int*>(&this->nSpecialPairs),
                         const_cast<CUdeviceptr*>(&this->d_specialPairs.ptr),
                         const_cast<int*>(&this->ljStride),
                         &ljRcSq,
                         const_cast<CUdeviceptr*>(&this->d_types.ptr),
                         const_cast<CUdeviceptr*>(&this->d_ljTable.ptr),
                         const_cast<int*>(&this->coulStyle),
                         &coulRcSq,
                         const_cast<double*>(&this->qqrd2eEff),
                         const_cast<double*>(&this->coulAlpha),
                         const_cast<double*>(&this->twoAlphaInvSqrtPi),
                         const_cast<double*>(&this->coulShiftA),
                         const_cast<double*>(&this->coulShiftB),
                         const_cast<CUdeviceptr*>(&this->d_charges.ptr),
                         const_cast<CUdeviceptr*>(&this->d_cell.ptr),
                         const_cast<CUdeviceptr*>(&this->d_rx.ptr),
                         const_cast<CUdeviceptr*>(&this->d_ry.ptr),
                         const_cast<CUdeviceptr*>(&this->d_rz.ptr),
                         &energyFlag,
                         &virialFlag,
                         const_cast<CUdeviceptr*>(&this->d_fx.ptr),
                         const_cast<CUdeviceptr*>(&this->d_fy.ptr),
                         const_cast<CUdeviceptr*>(&this->d_fz.ptr),
                         const_cast<CUdeviceptr*>(&this->d_energyTerms.ptr),
                         const_cast<CUdeviceptr*>(&this->d_virial9.ptr),
                         const_cast<CUdeviceptr*>(&this->d_errorCode.ptr)};
      this->launch1D(this->rt.fnEvalAllBonded, this->bTotalBonded * 128, 128, pBonded);
    }
  }

  void evaluateInto(const FLState& state, FLEvaluationResult& out, bool computeVirial) override
  {
    const std::size_t n = static_cast<std::size_t>(this->nAtoms);
    if (state.atoms.size() != n)
    {
      throw std::invalid_argument("[FrenkelLadd][CUDA]: state atom count mismatch");
    }
    this->rt.ensureCurrentContext();

    int maxAbsImage = 0;
    for (std::size_t s = 0; s < n; ++s)
    {
      const double3 ru = state.unwrappedPositionBySlot(s);
      this->h_rx[s] = ru.x;
      this->h_ry[s] = ru.y;
      this->h_rz[s] = ru.z;
      maxAbsImage = std::max({maxAbsImage, std::abs(state.atoms[s].image.x), std::abs(state.atoms[s].image.y),
                              std::abs(state.atoms[s].image.z)});
    }

    const std::array<double, 9> cell9 = packCellHost(state.cell);
    const GridBinConfig binCfg = computeGridBinConfig(state.cell, this->cutoffA, this->skinA);
    this->prepareBinBuffer(binCfg);

    for (;;)
    {
      bool hostForceRebuild = !this->neighborListValid;
      bool hostForcePrune = hostForceRebuild;
      double maxOuterDispSq = 0.0;
      double maxPruneDispSq = 0.0;
      if (!hostForceRebuild)
      {
        if (this->skinA <= 0.0)
        {
          hostForceRebuild = !cellsMatchExact(state.cell, this->buildCell);
          hostForcePrune = hostForceRebuild;
        }
        else
        {
          const double da = std::abs(state.cell.lx - this->buildCell.lx);
          const double db =
              double3(state.cell.xy - this->buildCell.xy, state.cell.ly - this->buildCell.ly, 0.0).length();
          const double dc = double3(state.cell.xz - this->buildCell.xz, state.cell.yz - this->buildCell.yz,
                                    state.cell.lz - this->buildCell.lz)
                                .length();
          const double minBuildHeight = this->buildCell.minimumPerpendicularHeight();
          const double cellShiftBound = static_cast<double>(this->buildMaxAbsShift.x) * da +
                                        static_cast<double>(this->buildMaxAbsShift.y) * db +
                                        static_cast<double>(this->buildMaxAbsShift.z) * dc;
          const double skinBudget = 0.95 * this->skinA;
          if ((da + db + dc) > 0.05 * minBuildHeight || cellShiftBound >= skinBudget)
          {
            hostForceRebuild = true;
            hostForcePrune = true;
          }
          else
          {
            const double maxDisp = 0.5 * (skinBudget - cellShiftBound);
            maxOuterDispSq = maxDisp * maxDisp;
            if (this->useDualList)
            {
              const double pruneBudget = 0.95 * this->pruneSkinA;
              if (cellShiftBound >= pruneBudget)
              {
                hostForcePrune = true;
              }
              else
              {
                const double maxPDisp = 0.5 * (pruneBudget - cellShiftBound);
                maxPruneDispSq = maxPDisp * maxPDisp;
              }
            }
          }
        }
      }

      const int zeroErr = 0;
      const int initRebuild = hostForceRebuild ? 1 : 0;
      const int initPrune = (this->useDualList && hostForcePrune) ? 1 : 0;
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_cell.ptr, cell9.data(), sizeof(cell9), this->stream),
                     "cuMemcpyHtoDAsync(cell)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_rx.ptr, this->h_rx.data(), n * sizeof(double), this->stream),
                     "cuMemcpyHtoDAsync(rx)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_ry.ptr, this->h_ry.data(), n * sizeof(double), this->stream),
                     "cuMemcpyHtoDAsync(ry)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_rz.ptr, this->h_rz.data(), n * sizeof(double), this->stream),
                     "cuMemcpyHtoDAsync(rz)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_needsRebuild.ptr, &initRebuild, sizeof(int), this->stream),
                     "cuMemcpyHtoDAsync(needsRebuild)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_needsPrune.ptr, &initPrune, sizeof(int), this->stream),
                     "cuMemcpyHtoDAsync(needsPrune)");
      this->rt.check(this->rt.cuMemcpyHtoDAsync(this->d_errorCode.ptr, &zeroErr, sizeof(int), this->stream),
                     "cuMemcpyHtoDAsync(errorCode)");

      if (!hostForceRebuild)
      {
        int dualArg = this->useDualList ? 1 : 0;
        void* pSkin[] = {&this->nAtoms,          &dualArg,
                         &this->d_rx.ptr,        &this->d_ry.ptr,
                         &this->d_rz.ptr,        &this->d_buildRx.ptr,
                         &this->d_buildRy.ptr,   &this->d_buildRz.ptr,
                         &this->d_pruneRx.ptr,   &this->d_pruneRy.ptr,
                         &this->d_pruneRz.ptr,   &maxOuterDispSq,
                         &maxPruneDispSq,        &this->d_needsRebuild.ptr,
                         &this->d_needsPrune.ptr};
        this->launch1D(this->rt.fnCheckSkinDisplacement, this->nAtoms, 128, pSkin);
      }

      this->enqueuePackAtomsAndZeroScalars();
      this->enqueueNeighborRebuildIfFlagged(binCfg);
      this->enqueueForceEvaluation(computeVirial ? 1 : 0, 1);

      std::array<double, 6> eTerms{};
      std::array<double, 9> vir9{};
      int errHost = 0;
      this->rt.check(this->rt.cuMemcpyDtoHAsync(this->h_fx.data(), this->d_fx.ptr, n * sizeof(double), this->stream),
                     "cuMemcpyDtoHAsync(fx)");
      this->rt.check(this->rt.cuMemcpyDtoHAsync(this->h_fy.data(), this->d_fy.ptr, n * sizeof(double), this->stream),
                     "cuMemcpyDtoHAsync(fy)");
      this->rt.check(this->rt.cuMemcpyDtoHAsync(this->h_fz.data(), this->d_fz.ptr, n * sizeof(double), this->stream),
                     "cuMemcpyDtoHAsync(fz)");
      this->rt.check(this->rt.cuMemcpyDtoHAsync(eTerms.data(), this->d_energyTerms.ptr, sizeof(eTerms), this->stream),
                     "cuMemcpyDtoHAsync(energyTerms)");
      if (computeVirial)
      {
        this->rt.check(this->rt.cuMemcpyDtoHAsync(vir9.data(), this->d_virial9.ptr, sizeof(vir9), this->stream),
                       "cuMemcpyDtoHAsync(virial9)");
      }
      this->rt.check(this->rt.cuMemcpyDtoHAsync(&errHost, this->d_errorCode.ptr, sizeof(int), this->stream),
                     "cuMemcpyDtoHAsync(errorCode)");
      this->rt.check(this->rt.cuStreamSynchronize(this->stream), "cuStreamSynchronize");

      if (errHost == 5)
      {
        this->allocateNeighborTables(this->maxNeighbors * 2);
        continue;
      }
      if (errHost != 0)
      {
        throwFromGpuErrorCode(errHost);
      }

      if (hostForceRebuild)
      {
        this->buildCell = state.cell;
        this->buildMaxAbsShift = int3(binCfg.sxMax + 2 * maxAbsImage + 2, binCfg.syMax + 2 * maxAbsImage + 2,
                                      binCfg.szMax + 2 * maxAbsImage + 2);
        this->neighborListValid = true;
      }

      out.energy.ebond = eTerms[0];
      out.energy.eangle = eTerms[1];
      out.energy.edihed = eTerms[2];
      out.energy.eimp = eTerms[3];
      out.energy.evdwl = eTerms[4];
      out.energy.ecoul = eTerms[5];
      out.energy.etail = 0.0;
      out.energy.pe = eTerms[0] + eTerms[1] + eTerms[2] + eTerms[3] + eTerms[4] + eTerms[5];

      out.forcesBySlot.resize(n);
      for (std::size_t s = 0; s < n; ++s)
      {
        out.forcesBySlot[s] = double3(this->h_fx[s], this->h_fy[s], this->h_fz[s]);
      }

      out.virialKcalMol = double3x3{};
      out.pressureAtm.fill(0.0);
      out.scalarPressureAtm = 0.0;
      if (computeVirial)
      {
        out.virialKcalMol.m11 = vir9[0];
        out.virialKcalMol.m12 = vir9[1];
        out.virialKcalMol.m13 = vir9[2];
        out.virialKcalMol.m21 = vir9[3];
        out.virialKcalMol.m22 = vir9[4];
        out.virialKcalMol.m23 = vir9[5];
        out.virialKcalMol.m31 = vir9[6];
        out.virialKcalMol.m32 = vir9[7];
        out.virialKcalMol.m33 = vir9[8];
        const double factor = Constants::MD::nktv2p / state.cell.volume();
        out.pressureAtm[0] = out.virialKcalMol.m11 * factor;
        out.pressureAtm[1] = out.virialKcalMol.m22 * factor;
        out.pressureAtm[2] = out.virialKcalMol.m33 * factor;
        out.pressureAtm[3] = 0.5 * (out.virialKcalMol.m12 + out.virialKcalMol.m21) * factor;
        out.pressureAtm[4] = 0.5 * (out.virialKcalMol.m13 + out.virialKcalMol.m31) * factor;
        out.pressureAtm[5] = 0.5 * (out.virialKcalMol.m23 + out.virialKcalMol.m32) * factor;
        out.scalarPressureAtm = (out.pressureAtm[0] + out.pressureAtm[1] + out.pressureAtm[2]) / 3.0;
      }
      return;
    }
  }
};
}  // namespace

bool isCudaGpuAvailable() { return cudaRuntime().available; }

std::string cudaGpuStatusString() { return cudaRuntime().status; }

void attachCudaForceFieldBackend(FLForceFieldEvaluator& evaluator)
{
  evaluator.deviceBackend = std::make_unique<FLCudaForceFieldBackend>(evaluator);
}

void setCudaMaxNeighborsCapacity(FLForceFieldEvaluator& evaluator, int maxNeighborsCapacity)
{
  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: no CUDA backend attached to evaluator");
  }
  backend->rt.ensureCurrentContext();
  backend->rt.check(backend->rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize");
  backend->allocateNeighborTables(std::max(1, maxNeighborsCapacity));
}

std::pair<int, int> getCudaNeighborTableStats(const FLForceFieldEvaluator& evaluator)
{
  const auto* backend = dynamic_cast<const FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: no CUDA backend attached to evaluator");
  }
  backend->rt.ensureCurrentContext();
  backend->rt.check(backend->rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize");
  std::vector<int> counts(static_cast<std::size_t>(backend->nAtoms), 0);
  if (backend->nAtoms > 0)
  {
    const CUdeviceptr srcPtr = backend->useDualList ? backend->d_outerCounts.ptr : backend->d_neighCounts.ptr;
    backend->rt.check(backend->rt.cuMemcpyDtoH(counts.data(), srcPtr, counts.size() * sizeof(int)),
                      "cuMemcpyDtoH(neighCounts)");
  }
  int maxObs = 0;
  for (int c : counts) maxObs = std::max(maxObs, c);
  return {backend->maxNeighbors, maxObs};
}

FLSwitchingRunOutput runFixedCellSwitchingGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                      const FLEinsteinAnchor& anchor,
                                                      const FLSwitchingSettings& settings,
                                                      const std::optional<std::filesystem::path>& outputDir)
{
  if (state.atoms.size() != evaluator.atomCount || state.atoms.size() + 1 != anchor.x0UnwrappedById.size())
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: state/evaluator/anchor atom count mismatch");
  }

  FLSwitchingSession session(anchor, settings, state.atoms.empty() ? double3{} : state.computeUnwrappedCOM(),
                             outputDir);

  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    attachCudaForceFieldBackend(evaluator);
    backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  }

  try
  {
    const CudaDriverRuntime& rt = backend->rt;
    rt.ensureCurrentContext();

    // Exact same separate RNG streams & canonical velocity initialization as CPU switching (Sec. 8.1).
    RandomNumber velocityRng(static_cast<std::size_t>(settings.seed));
    RandomNumber csvrRng(static_cast<std::size_t>(settings.seed));
    initializeGaussianVelocities(state, settings.temperatureK, velocityRng);

    const std::size_t n = state.atoms.size();
    const std::size_t nTypes = anchor.typeTable.size();
    const std::size_t eq = settings.endpointEquilibrationSteps;
    const std::size_t sw = settings.switchStepsEach;
    const std::size_t totalSteps = 2 * (eq + sw);

    std::vector<int> typeToTableIndex(anchor.springByType.size(), -1);
    for (std::size_t idx = 0; idx < nTypes; ++idx)
    {
      typeToTableIndex[anchor.typeTable[idx].typeId] = static_cast<int>(idx);
    }

    const bool useProjectedLangevin = (settings.thermostat == FLThermostatKind::ProjectedLangevin);
    const double langC1 = std::exp(-settings.dtFs / settings.tauThermostatFs);
    const double langC2 = std::sqrt(std::max(0.0, 1.0 - langC1 * langC1) *
                                    (Constants::MD::boltz * settings.temperatureK) / Constants::MD::mvv2e);

    std::vector<double> h_posX(n), h_posY(n), h_posZ(n);
    std::vector<int> h_imgX(n), h_imgY(n), h_imgZ(n);
    std::vector<double> h_velX(n), h_velY(n), h_velZ(n);
    std::vector<double> h_x0X(n), h_x0Y(n), h_x0Z(n);
    std::vector<double> h_springBySlot(n);
    std::vector<double> h_langNoiseScale(n);
    std::vector<unsigned int> h_atomIds(n);
    std::vector<int> h_typeTableIdxBySlot(n);

    for (std::size_t s = 0; s < n; ++s)
    {
      const FLAtomRecord& atom = state.atoms[s];
      h_posX[s] = atom.position.x;
      h_posY[s] = atom.position.y;
      h_posZ[s] = atom.position.z;
      h_imgX[s] = atom.image.x;
      h_imgY[s] = atom.image.y;
      h_imgZ[s] = atom.image.z;
      h_velX[s] = atom.velocity.x;
      h_velY[s] = atom.velocity.y;
      h_velZ[s] = atom.velocity.z;
      const double3 ru = state.unwrappedPositionBySlot(s);
      backend->h_rx[s] = ru.x;
      backend->h_ry[s] = ru.y;
      backend->h_rz[s] = ru.z;
      const double3 x0 = anchor.x0UnwrappedById[atom.id];
      h_x0X[s] = x0.x;
      h_x0Y[s] = x0.y;
      h_x0Z[s] = x0.z;
      h_springBySlot[s] = anchor.springByType[atom.type];
      h_langNoiseScale[s] = langC2 / std::sqrt(state.massesBySlot[s]);
      h_atomIds[s] = static_cast<unsigned int>(atom.id);
      h_typeTableIdxBySlot[s] = typeToTableIndex[atom.type];
    }

    constexpr std::size_t kChunkSteps = 4096;
    constexpr std::size_t kGraphBatchSteps = 64;
    const int numPostBlocks = std::max(1, (backend->nAtoms + 127) / 128);
    const int verletBlockSize = (backend->nAtoms >= 2048) ? 64 : 128;

    ScopedDeviceBuffer d_posX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_posY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_posZ(rt, n * sizeof(double));
    ScopedDeviceBuffer d_imgX(rt, n * sizeof(int));
    ScopedDeviceBuffer d_imgY(rt, n * sizeof(int));
    ScopedDeviceBuffer d_imgZ(rt, n * sizeof(int));
    ScopedDeviceBuffer d_velX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_velY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_velZ(rt, n * sizeof(double));
    ScopedDeviceBuffer d_x0X(rt, n * sizeof(double));
    ScopedDeviceBuffer d_x0Y(rt, n * sizeof(double));
    ScopedDeviceBuffer d_x0Z(rt, n * sizeof(double));
    ScopedDeviceBuffer d_mass(rt, n * sizeof(double));
    ScopedDeviceBuffer d_springBySlot(rt, n * sizeof(double));
    ScopedDeviceBuffer d_langNoiseScale(rt, n * sizeof(double));
    ScopedDeviceBuffer d_atomIds(rt, n * sizeof(unsigned int));
    ScopedDeviceBuffer d_langBlockMom(rt, static_cast<std::size_t>(numPostBlocks) * 3uz * sizeof(double));
    ScopedDeviceBuffer d_typeIdxBySlot(rt, n * sizeof(int));
    ScopedDeviceBuffer d_fUsedX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_fUsedY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_fUsedZ(rt, n * sizeof(double));

    ScopedDeviceBuffer d_postPartials1(rt, static_cast<std::size_t>(numPostBlocks) * 7uz * sizeof(double));
    ScopedDeviceBuffer d_postPartials2(rt, static_cast<std::size_t>(numPostBlocks) * 7uz * sizeof(double));
    ScopedDeviceBuffer d_postMv2After(rt, static_cast<std::size_t>(numPostBlocks) * sizeof(double));
    ScopedDeviceBuffer d_postTypePartials(
        rt, static_cast<std::size_t>(numPostBlocks) * std::max<std::size_t>(1, nTypes) * sizeof(double));
    ScopedDeviceBuffer d_stepInputs(rt, (kChunkSteps + 1) * sizeof(GPUStepInputHost));
    ScopedDeviceBuffer d_latchedStep(rt, sizeof(GPUStepInputHost));
    ScopedDeviceBuffer d_stepCursor(rt, sizeof(int));
    ScopedDeviceBuffer d_stepRecords(rt, (kChunkSteps + 1) * sizeof(GPUStepRecordHost));
    ScopedDeviceBuffer d_monitorTypeEnergies(rt, (kChunkSteps + 1) * std::max<std::size_t>(1, nTypes) * sizeof(double));

    // Device checkpoint buffers for mid-chunk neighbor-overflow replay (errCode == 5) and exact-step error attribution
    ScopedDeviceBuffer d_chkPosX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkPosY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkPosZ(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkImgX(rt, n * sizeof(int));
    ScopedDeviceBuffer d_chkImgY(rt, n * sizeof(int));
    ScopedDeviceBuffer d_chkImgZ(rt, n * sizeof(int));
    ScopedDeviceBuffer d_chkVelX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkVelY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkVelZ(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkRx(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkRy(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkRz(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkFUsedX(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkFUsedY(rt, n * sizeof(double));
    ScopedDeviceBuffer d_chkFUsedZ(rt, n * sizeof(double));

    auto uploadAsync = [&](CUdeviceptr dst, const void* src, std::size_t bytes)
    { rt.check(rt.cuMemcpyHtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyHtoDAsync"); };

    auto copyDtoDAsync = [&](CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
    { rt.check(rt.cuMemcpyDtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyDtoDAsync"); };

    auto saveDeviceCheckpoint = [&]()
    {
      copyDtoDAsync(d_chkPosX.ptr, d_posX.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkPosY.ptr, d_posY.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkPosZ.ptr, d_posZ.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkImgX.ptr, d_imgX.ptr, n * sizeof(int));
      copyDtoDAsync(d_chkImgY.ptr, d_imgY.ptr, n * sizeof(int));
      copyDtoDAsync(d_chkImgZ.ptr, d_imgZ.ptr, n * sizeof(int));
      copyDtoDAsync(d_chkVelX.ptr, d_velX.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkVelY.ptr, d_velY.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkVelZ.ptr, d_velZ.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkRx.ptr, backend->d_rx.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkRy.ptr, backend->d_ry.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkRz.ptr, backend->d_rz.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkFUsedX.ptr, d_fUsedX.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkFUsedY.ptr, d_fUsedY.ptr, n * sizeof(double));
      copyDtoDAsync(d_chkFUsedZ.ptr, d_fUsedZ.ptr, n * sizeof(double));
    };

    auto restoreDeviceCheckpoint = [&]()
    {
      copyDtoDAsync(d_posX.ptr, d_chkPosX.ptr, n * sizeof(double));
      copyDtoDAsync(d_posY.ptr, d_chkPosY.ptr, n * sizeof(double));
      copyDtoDAsync(d_posZ.ptr, d_chkPosZ.ptr, n * sizeof(double));
      copyDtoDAsync(d_imgX.ptr, d_chkImgX.ptr, n * sizeof(int));
      copyDtoDAsync(d_imgY.ptr, d_chkImgY.ptr, n * sizeof(int));
      copyDtoDAsync(d_imgZ.ptr, d_chkImgZ.ptr, n * sizeof(int));
      copyDtoDAsync(d_velX.ptr, d_chkVelX.ptr, n * sizeof(double));
      copyDtoDAsync(d_velY.ptr, d_chkVelY.ptr, n * sizeof(double));
      copyDtoDAsync(d_velZ.ptr, d_chkVelZ.ptr, n * sizeof(double));
      copyDtoDAsync(backend->d_rx.ptr, d_chkRx.ptr, n * sizeof(double));
      copyDtoDAsync(backend->d_ry.ptr, d_chkRy.ptr, n * sizeof(double));
      copyDtoDAsync(backend->d_rz.ptr, d_chkRz.ptr, n * sizeof(double));
      copyDtoDAsync(d_fUsedX.ptr, d_chkFUsedX.ptr, n * sizeof(double));
      copyDtoDAsync(d_fUsedY.ptr, d_chkFUsedY.ptr, n * sizeof(double));
      copyDtoDAsync(d_fUsedZ.ptr, d_chkFUsedZ.ptr, n * sizeof(double));
      const int oneFlag = 1;
      const int zeroErr = 0;
      uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
      uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
      uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
    };

    const std::array<double, 9> cell9 = packCellHost(state.cell);
    uploadAsync(backend->d_cell.ptr, cell9.data(), sizeof(cell9));
    uploadAsync(backend->d_rx.ptr, backend->h_rx.data(), n * sizeof(double));
    uploadAsync(backend->d_ry.ptr, backend->h_ry.data(), n * sizeof(double));
    uploadAsync(backend->d_rz.ptr, backend->h_rz.data(), n * sizeof(double));
    uploadAsync(d_posX.ptr, h_posX.data(), n * sizeof(double));
    uploadAsync(d_posY.ptr, h_posY.data(), n * sizeof(double));
    uploadAsync(d_posZ.ptr, h_posZ.data(), n * sizeof(double));
    uploadAsync(d_imgX.ptr, h_imgX.data(), n * sizeof(int));
    uploadAsync(d_imgY.ptr, h_imgY.data(), n * sizeof(int));
    uploadAsync(d_imgZ.ptr, h_imgZ.data(), n * sizeof(int));
    uploadAsync(d_velX.ptr, h_velX.data(), n * sizeof(double));
    uploadAsync(d_velY.ptr, h_velY.data(), n * sizeof(double));
    uploadAsync(d_velZ.ptr, h_velZ.data(), n * sizeof(double));
    uploadAsync(d_x0X.ptr, h_x0X.data(), n * sizeof(double));
    uploadAsync(d_x0Y.ptr, h_x0Y.data(), n * sizeof(double));
    uploadAsync(d_x0Z.ptr, h_x0Z.data(), n * sizeof(double));
    uploadAsync(d_mass.ptr, state.massesBySlot.data(), n * sizeof(double));
    uploadAsync(d_springBySlot.ptr, h_springBySlot.data(), n * sizeof(double));
    uploadAsync(d_langNoiseScale.ptr, h_langNoiseScale.data(), n * sizeof(double));
    uploadAsync(d_atomIds.ptr, h_atomIds.data(), n * sizeof(unsigned int));
    uploadAsync(d_typeIdxBySlot.ptr, h_typeTableIdxBySlot.data(), n * sizeof(int));

    const GridBinConfig binCfg = computeGridBinConfig(state.cell, backend->cutoffA, backend->skinA);
    backend->prepareBinBuffer(binCfg);
    const double halfOuterSkin = 0.5 * (0.95 * backend->skinA);
    const double halfPruneSkin = 0.5 * (0.95 * backend->pruneSkinA);
    double maxOuterDispSq = halfOuterSkin * halfOuterSkin;
    double maxPruneDispSq = halfPruneSkin * halfPruneSkin;
    double dtFs = settings.dtFs;
    double halfDtFs = 0.5 * settings.dtFs;
    double langC1Arg = langC1;
    unsigned long long seedArg = static_cast<unsigned long long>(settings.seed);
    double halfDtAccel = 0.5 * settings.dtFs * Constants::MD::ftm2v;
    double totalMassU = state.totalMassU;
    double mvv2e = Constants::MD::mvv2e;
    const std::size_t nu = 3 * n - 3;
    double csvrA = std::exp(-settings.dtFs / settings.tauThermostatFs);
    double csvrTargetK = 0.5 * static_cast<double>(nu) * Constants::MD::boltz * settings.temperatureK;
    int nTypesInt = static_cast<int>(nTypes);
    int numBlocksArg = numPostBlocks;
    int useDualArg = backend->useDualList ? 1 : 0;

    auto recordHostStep = [&](std::size_t step, const GPUStepRecordHost& rec, std::span<const double> typeEnergies)
    {
      if (!isFiniteValue(rec.forceResidualNorm))
      {
        throw std::runtime_error("[FrenkelLadd][CUDA]: non-finite residual force encountered during GPU switching");
      }
      session.recordStep(step, rec.lambda, rec.dEnergy, double3(rec.comX, rec.comY, rec.comZ),
                         double3(rec.resFx, rec.resFy, rec.resFz), typeEnergies);
    };

    auto enqueuePostForceStages = [&](int doVel)
    {
      void* pS1[] = {&backend->nAtoms,     &nTypesInt,           &d_stepInputs.ptr,
                     &d_stepCursor.ptr,    &backend->d_rx.ptr,   &backend->d_ry.ptr,
                     &backend->d_rz.ptr,   &d_x0X.ptr,           &d_x0Y.ptr,
                     &d_x0Z.ptr,           &d_mass.ptr,          &d_springBySlot.ptr,
                     &d_typeIdxBySlot.ptr, &backend->d_fx.ptr,   &backend->d_fy.ptr,
                     &backend->d_fz.ptr,   &d_fUsedX.ptr,        &d_fUsedY.ptr,
                     &d_fUsedZ.ptr,        &d_postPartials1.ptr, &d_postTypePartials.ptr};
      backend->launch1D(rt.fnSwitchingPostStage1, numPostBlocks * 128, 128, pS1);

      void* pS2[] = {&backend->nAtoms,
                     &numBlocksArg,
                     &nTypesInt,
                     &doVel,
                     &totalMassU,
                     &halfDtAccel,
                     &d_stepInputs.ptr,
                     &d_stepCursor.ptr,
                     &d_latchedStep.ptr,
                     &d_postPartials1.ptr,
                     &d_postTypePartials.ptr,
                     &d_mass.ptr,
                     &d_fUsedX.ptr,
                     &d_fUsedY.ptr,
                     &d_fUsedZ.ptr,
                     &d_velX.ptr,
                     &d_velY.ptr,
                     &d_velZ.ptr,
                     &d_postPartials2.ptr,
                     &d_monitorTypeEnergies.ptr};
      backend->launch1D(rt.fnSwitchingPostStage2, numPostBlocks * 128, 128, pS2);

      if (useProjectedLangevin)
      {
        void* pLS3[] = {&backend->nAtoms,     &numBlocksArg,        &doVel,
                        &totalMassU,          &d_latchedStep.ptr,   &d_stepCursor.ptr,
                        &d_postPartials1.ptr, &d_postPartials2.ptr, &backend->d_energyTerms.ptr,
                        &d_velX.ptr,          &d_velY.ptr,          &d_velZ.ptr,
                        &d_stepRecords.ptr};
        backend->launch1D(rt.fnLangevinPostStage3, doVel != 0 ? numPostBlocks * 128 : 128, 128, pLS3);
      }
      else
      {
        if (doVel != 0)
        {
          void* pS2b[] = {&backend->nAtoms, &numBlocksArg, &totalMassU, &d_postPartials2.ptr, &d_mass.ptr,
                          &d_velX.ptr,      &d_velY.ptr,   &d_velZ.ptr, &d_postMv2After.ptr};
          backend->launch1D(rt.fnSwitchingCsvrStage2b, numPostBlocks * 128, 128, pS2b);
        }
        void* pS3[] = {&backend->nAtoms,
                       &numBlocksArg,
                       &doVel,
                       &totalMassU,
                       &mvv2e,
                       &csvrA,
                       &csvrTargetK,
                       &d_latchedStep.ptr,
                       &d_stepCursor.ptr,
                       &d_postPartials1.ptr,
                       &d_postPartials2.ptr,
                       &d_postMv2After.ptr,
                       &backend->d_energyTerms.ptr,
                       &d_velX.ptr,
                       &d_velY.ptr,
                       &d_velZ.ptr,
                       &d_stepRecords.ptr,
                       &backend->d_errorCode.ptr};
        backend->launch1D(rt.fnSwitchingCsvrStage3, doVel != 0 ? numPostBlocks * 128 : 128, 128, pS3);
      }
    };

    // Initial evaluation at j = 0 (lambda = 0) with neighbor-capacity retry safety.
    session.setActiveStep(0uz);
    for (;;)
    {
      const int oneFlag = 1;
      const int zeroVal = 0;
      const bool needTypes0 = session.needsTypeEnergies(0uz);
      const GPUStepInputHost in0{0.0, 0.0, 0.0, 0ull, 0, needTypes0 ? 0 : -1};
      uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
      uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
      uploadAsync(backend->d_errorCode.ptr, &zeroVal, sizeof(int));
      uploadAsync(d_stepInputs.ptr, &in0, sizeof(GPUStepInputHost));
      uploadAsync(d_stepCursor.ptr, &zeroVal, sizeof(int));

      backend->enqueuePackAtomsAndZeroScalars();
      backend->enqueueNeighborRebuildIfFlagged(binCfg);
      backend->enqueueForceEvaluation(0, 1);
      enqueuePostForceStages(0);

      GPUStepRecordHost rec0{};
      std::vector<double> mon0(std::max<std::size_t>(1, nTypes), 0.0);
      int err0 = 0;
      rt.check(rt.cuMemcpyDtoHAsync(&rec0, d_stepRecords.ptr, sizeof(GPUStepRecordHost), backend->stream),
               "cuMemcpyDtoHAsync(rec0)");
      if (needTypes0 && nTypes > 0)
      {
        rt.check(rt.cuMemcpyDtoHAsync(mon0.data(), d_monitorTypeEnergies.ptr, nTypes * sizeof(double), backend->stream),
                 "cuMemcpyDtoHAsync(mon0)");
      }
      rt.check(rt.cuMemcpyDtoHAsync(&err0, backend->d_errorCode.ptr, sizeof(int), backend->stream),
               "cuMemcpyDtoHAsync(err0)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(step0)");

      if (err0 == 5)
      {
        backend->allocateNeighborTables(backend->maxNeighbors * 2);
        continue;
      }
      if (err0 != 0)
      {
        throwFromGpuErrorCode(err0);
      }
      recordHostStep(
          0uz, rec0,
          (needTypes0 && nTypes > 0) ? std::span<const double>(mon0.data(), nTypes) : std::span<const double>{});
      break;
    }

    // Enqueues one uniform-signature switching MD step whose per-step parameters are fetched from
    // d_stepInputs[*d_stepCursor] on device, enabling multi-step CUDA Graph capture with zero host launch overhead.
    auto enqueueOneDeviceCursorStep = [&]()
    {
      if (useProjectedLangevin)
      {
        void* pHalf1[] = {
            &backend->nAtoms, &seedArg,      &d_stepInputs.ptr, &d_stepCursor.ptr,     &halfDtFs,
            &halfDtAccel,     &langC1Arg,    &d_mass.ptr,       &d_langNoiseScale.ptr, &d_atomIds.ptr,
            &d_fUsedX.ptr,    &d_fUsedY.ptr, &d_fUsedZ.ptr,     &d_posX.ptr,           &d_posY.ptr,
            &d_posZ.ptr,      &d_velX.ptr,   &d_velY.ptr,       &d_velZ.ptr,           &d_langBlockMom.ptr};
        backend->launch1D(rt.fnLangevinBaoabHalf1AndO, numPostBlocks * 128, 128, pHalf1);

        void* pWrap[] = {&backend->nAtoms,
                         &numBlocksArg,
                         &useDualArg,
                         &halfDtFs,
                         &totalMassU,
                         &maxOuterDispSq,
                         &maxPruneDispSq,
                         &backend->d_cell.ptr,
                         &backend->d_types.ptr,
                         &d_langBlockMom.ptr,
                         &d_posX.ptr,
                         &d_posY.ptr,
                         &d_posZ.ptr,
                         &d_imgX.ptr,
                         &d_imgY.ptr,
                         &d_imgZ.ptr,
                         &d_velX.ptr,
                         &d_velY.ptr,
                         &d_velZ.ptr,
                         &backend->d_rx.ptr,
                         &backend->d_ry.ptr,
                         &backend->d_rz.ptr,
                         &backend->d_atomsPacked.ptr,
                         &backend->d_energyTerms.ptr,
                         &backend->d_buildRx.ptr,
                         &backend->d_buildRy.ptr,
                         &backend->d_buildRz.ptr,
                         &backend->d_pruneRx.ptr,
                         &backend->d_pruneRy.ptr,
                         &backend->d_pruneRz.ptr,
                         &backend->d_needsRebuild.ptr,
                         &backend->d_needsPrune.ptr};
        backend->launch1D(rt.fnLangevinBaoabProjectAndWrap, numPostBlocks * 128, 128, pWrap);
      }
      else
      {
        int singleKickArg = 0;
        const int verletThreads = std::max(backend->nAtoms, 16);
        void* pVerlet[] = {&backend->nAtoms,
                           &singleKickArg,
                           &useDualArg,
                           &dtFs,
                           &halfDtAccel,
                           &maxOuterDispSq,
                           &maxPruneDispSq,
                           &backend->d_cell.ptr,
                           &d_mass.ptr,
                           &backend->d_types.ptr,
                           &d_fUsedX.ptr,
                           &d_fUsedY.ptr,
                           &d_fUsedZ.ptr,
                           &d_posX.ptr,
                           &d_posY.ptr,
                           &d_posZ.ptr,
                           &d_imgX.ptr,
                           &d_imgY.ptr,
                           &d_imgZ.ptr,
                           &d_velX.ptr,
                           &d_velY.ptr,
                           &d_velZ.ptr,
                           &backend->d_rx.ptr,
                           &backend->d_ry.ptr,
                           &backend->d_rz.ptr,
                           &backend->d_atomsPacked.ptr,
                           &backend->d_energyTerms.ptr,
                           &backend->d_buildRx.ptr,
                           &backend->d_buildRy.ptr,
                           &backend->d_buildRz.ptr,
                           &backend->d_pruneRx.ptr,
                           &backend->d_pruneRy.ptr,
                           &backend->d_pruneRz.ptr,
                           &backend->d_needsRebuild.ptr,
                           &backend->d_needsPrune.ptr};
        backend->launch1D(rt.fnVerletHalfKickDriftWrapAndSkin, verletThreads, verletBlockSize, pVerlet);
      }

      backend->enqueueNeighborRebuildIfFlagged(binCfg);
      backend->enqueueForceEvaluation(0, 1);
      enqueuePostForceStages(1);
    };

    ScopedCudaGraphExec batchGraph{};
    bool graphCaptureAttempted = false;
    auto ensureBatchGraph = [&]()
    {
      if (!graphCaptureAttempted && totalSteps >= kGraphBatchSteps)
      {
        graphCaptureAttempted = true;
        (void)batchGraph.capture(rt, backend->stream,
                                 [&]()
                                 {
                                   for (std::size_t s = 0; s < kGraphBatchSteps; ++s)
                                   {
                                     enqueueOneDeviceCursorStep();
                                   }
                                 });
      }
    };

    std::vector<GPUStepInputHost> h_stepInputs(kChunkSteps);
    std::vector<GPUStepRecordHost> h_chunkRecords(kChunkSteps);
    std::vector<double> h_chunkMonitorTypes(kChunkSteps * std::max<std::size_t>(1, nTypes), 0.0);
    std::vector<int> h_chunkMonitorOffset(kChunkSteps, -1);
    const auto gpuLoopStart = std::chrono::steady_clock::now();

    for (std::size_t chunkStart = 1; chunkStart <= totalSteps; chunkStart += kChunkSteps)
    {
      const std::size_t chunkEnd = std::min(totalSteps, chunkStart + kChunkSteps - 1);
      const std::size_t chunkCount = chunkEnd - chunkStart + 1;
      const RandomNumber savedCsvrRng = csvrRng;
      saveDeviceCheckpoint();

      for (;;)
      {
        int monitorCount = 0;
        for (std::size_t offset = 0; offset < chunkCount; ++offset)
        {
          const std::size_t j = chunkStart + offset;
          const int monIdx = session.needsTypeEnergies(j) ? monitorCount++ : -1;
          h_chunkMonitorOffset[offset] = monIdx;
          GPUStepInputHost in{};
          in.lambdaVal = lambdaAtStep(j, eq, sw);
          if (!useProjectedLangevin)
          {
            in.csvrZ = csvrRng.Gaussian();
            in.csvrY = sampleChiSquared(csvrRng, nu - 1);
          }
          in.stepIndex = static_cast<unsigned long long>(j);
          in.recordIdx = static_cast<int>(offset);
          in.monitorRecordIdx = monIdx;
          h_stepInputs[offset] = in;
        }

        const int zeroCursor = 0;
        uploadAsync(d_stepInputs.ptr, h_stepInputs.data(), chunkCount * sizeof(GPUStepInputHost));
        uploadAsync(d_stepCursor.ptr, &zeroCursor, sizeof(int));

        ensureBatchGraph();
        std::size_t dispatched = 0;
        if (batchGraph.exec != nullptr)
        {
          while (dispatched + kGraphBatchSteps <= chunkCount)
          {
            rt.check(rt.cuGraphLaunch(batchGraph.exec, backend->stream), "cuGraphLaunch(switching64)");
            dispatched += kGraphBatchSteps;
          }
        }
        while (dispatched < chunkCount)
        {
          enqueueOneDeviceCursorStep();
          ++dispatched;
        }

        int errChunk = 0;
        rt.check(rt.cuMemcpyDtoHAsync(h_chunkRecords.data(), d_stepRecords.ptr, chunkCount * sizeof(GPUStepRecordHost),
                                      backend->stream),
                 "cuMemcpyDtoHAsync(chunkRecords)");
        if (monitorCount > 0 && nTypes > 0)
        {
          rt.check(
              rt.cuMemcpyDtoHAsync(h_chunkMonitorTypes.data(), d_monitorTypeEnergies.ptr,
                                   static_cast<std::size_t>(monitorCount) * nTypes * sizeof(double), backend->stream),
              "cuMemcpyDtoHAsync(chunkMonitorTypes)");
        }
        rt.check(rt.cuMemcpyDtoHAsync(&errChunk, backend->d_errorCode.ptr, sizeof(int), backend->stream),
                 "cuMemcpyDtoHAsync(errChunk)");
        rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(chunk)");

        if (errChunk == 5)
        {
          // Mid-chunk neighbor-table overflow: invalidate captured graph, double capacity, restore exact chunk start
          // state + RNG, and replay.
          batchGraph.reset();
          graphCaptureAttempted = false;
          backend->allocateNeighborTables(backend->maxNeighbors * 2);
          csvrRng = savedCsvrRng;
          restoreDeviceCheckpoint();
          continue;
        }

        if (errChunk != 0)
        {
          // Kernel error occurred inside the chunk: restore chunk checkpoint and replay 1 step per sync so all
          // valid steps prior to the failure are recorded and failure.json captures the exact failing step.
          csvrRng = savedCsvrRng;
          restoreDeviceCheckpoint();
          std::vector<double> monOne(std::max<std::size_t>(1, nTypes), 0.0);
          for (std::size_t offset = 0; offset < chunkCount; ++offset)
          {
            const std::size_t j = chunkStart + offset;
            session.setActiveStep(j);
            saveDeviceCheckpoint();
            const RandomNumber stepRngSnap = csvrRng;
            const bool needTypesOne = session.needsTypeEnergies(j);
            for (;;)
            {
              GPUStepInputHost inOne{};
              inOne.lambdaVal = lambdaAtStep(j, eq, sw);
              if (!useProjectedLangevin)
              {
                inOne.csvrZ = csvrRng.Gaussian();
                inOne.csvrY = sampleChiSquared(csvrRng, nu - 1);
              }
              inOne.stepIndex = static_cast<unsigned long long>(j);
              inOne.recordIdx = 0;
              inOne.monitorRecordIdx = needTypesOne ? 0 : -1;
              const int zeroCur = 0;
              uploadAsync(d_stepInputs.ptr, &inOne, sizeof(GPUStepInputHost));
              uploadAsync(d_stepCursor.ptr, &zeroCur, sizeof(int));

              enqueueOneDeviceCursorStep();

              GPUStepRecordHost recOne{};
              int errOne = 0;
              rt.check(rt.cuMemcpyDtoHAsync(&recOne, d_stepRecords.ptr, sizeof(GPUStepRecordHost), backend->stream),
                       "cuMemcpyDtoHAsync(recOne)");
              if (needTypesOne && nTypes > 0)
              {
                rt.check(rt.cuMemcpyDtoHAsync(monOne.data(), d_monitorTypeEnergies.ptr, nTypes * sizeof(double),
                                              backend->stream),
                         "cuMemcpyDtoHAsync(monOne)");
              }
              rt.check(rt.cuMemcpyDtoHAsync(&errOne, backend->d_errorCode.ptr, sizeof(int), backend->stream),
                       "cuMemcpyDtoHAsync(errOne)");
              rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(replayStep)");

              if (errOne == 5)
              {
                batchGraph.reset();
                graphCaptureAttempted = false;
                backend->allocateNeighborTables(backend->maxNeighbors * 2);
                csvrRng = stepRngSnap;
                restoreDeviceCheckpoint();
                continue;
              }
              if (errOne != 0)
              {
                throwFromGpuErrorCode(errOne);
              }
              recordHostStep(j, recOne,
                             (needTypesOne && nTypes > 0) ? std::span<const double>(monOne.data(), nTypes)
                                                          : std::span<const double>{});
              break;
            }
          }
          break;
        }

        for (std::size_t offset = 0; offset < chunkCount; ++offset)
        {
          const std::size_t j = chunkStart + offset;
          session.setActiveStep(j);
          const int monIdx = h_chunkMonitorOffset[offset];
          const std::span<const double> monSpan =
              (monIdx >= 0 && nTypes > 0)
                  ? std::span<const double>(&h_chunkMonitorTypes[static_cast<std::size_t>(monIdx) * nTypes], nTypes)
                  : std::span<const double>{};
          recordHostStep(j, h_chunkRecords[offset], monSpan);
        }
        break;
      }
    }

    const double gpuLoopSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - gpuLoopStart).count();

    // Download final positions, periodic image flags, and velocities back to host FLState.
    rt.check(rt.cuMemcpyDtoHAsync(h_posX.data(), d_posX.ptr, n * sizeof(double), backend->stream), "DtoH(posX)");
    rt.check(rt.cuMemcpyDtoHAsync(h_posY.data(), d_posY.ptr, n * sizeof(double), backend->stream), "DtoH(posY)");
    rt.check(rt.cuMemcpyDtoHAsync(h_posZ.data(), d_posZ.ptr, n * sizeof(double), backend->stream), "DtoH(posZ)");
    rt.check(rt.cuMemcpyDtoHAsync(h_imgX.data(), d_imgX.ptr, n * sizeof(int), backend->stream), "DtoH(imgX)");
    rt.check(rt.cuMemcpyDtoHAsync(h_imgY.data(), d_imgY.ptr, n * sizeof(int), backend->stream), "DtoH(imgY)");
    rt.check(rt.cuMemcpyDtoHAsync(h_imgZ.data(), d_imgZ.ptr, n * sizeof(int), backend->stream), "DtoH(imgZ)");
    rt.check(rt.cuMemcpyDtoHAsync(h_velX.data(), d_velX.ptr, n * sizeof(double), backend->stream), "DtoH(velX)");
    rt.check(rt.cuMemcpyDtoHAsync(h_velY.data(), d_velY.ptr, n * sizeof(double), backend->stream), "DtoH(velY)");
    rt.check(rt.cuMemcpyDtoHAsync(h_velZ.data(), d_velZ.ptr, n * sizeof(double), backend->stream), "DtoH(velZ)");
    rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(downloadState)");

    for (std::size_t s = 0; s < n; ++s)
    {
      state.atoms[s].position = double3(h_posX[s], h_posY[s], h_posZ[s]);
      state.atoms[s].image = int3(h_imgX[s], h_imgY[s], h_imgZ[s]);
      state.atoms[s].velocity = double3(h_velX[s], h_velY[s], h_velZ[s]);
    }
    backend->neighborListValid = false;

    FLSwitchingRunOutput out = session.finalize();
    out.mdLoopWallSeconds = gpuLoopSec;
    return out;
  }
  catch (const std::exception& ex)
  {
    session.writeFailureIfOutputDir(ex.what());
    throw;
  }
}

FLPureNVEBenchmarkResult runPureNVEFixedCellGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                        std::size_t steps, double temperatureK, double dtFs,
                                                        std::uint64_t seed)
{
  if (steps == 0 || !(dtFs > 0.0) || !(temperatureK > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: invalid pure NVE benchmark settings");
  }
  if (state.atoms.size() != evaluator.atomCount)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: state/evaluator atom count mismatch in pure NVE");
  }

  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    attachCudaForceFieldBackend(evaluator);
    backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  }

  const CudaDriverRuntime& rt = backend->rt;
  rt.ensureCurrentContext();

  RandomNumber velocityRng(static_cast<std::size_t>(seed));
  initializeGaussianVelocities(state, temperatureK, velocityRng);

  const std::size_t n = state.atoms.size();
  auto computeKE = [&]() -> double
  {
    ExactAccumulator sumMv2{};
    for (std::size_t s = 0; s < n; ++s)
    {
      sumMv2.add(state.massesBySlot[s] * state.atoms[s].velocity.length_squared());
    }
    return 0.5 * Constants::MD::mvv2e * sumMv2.total();
  };

  FLPureNVEBenchmarkResult res{};
  res.steps = steps;
  res.initialKEKcalMol = computeKE();

  std::vector<double> h_posX(n), h_posY(n), h_posZ(n);
  std::vector<int> h_imgX(n), h_imgY(n), h_imgZ(n);
  std::vector<double> h_velX(n), h_velY(n), h_velZ(n);
  for (std::size_t s = 0; s < n; ++s)
  {
    const FLAtomRecord& atom = state.atoms[s];
    h_posX[s] = atom.position.x;
    h_posY[s] = atom.position.y;
    h_posZ[s] = atom.position.z;
    h_imgX[s] = atom.image.x;
    h_imgY[s] = atom.image.y;
    h_imgZ[s] = atom.image.z;
    h_velX[s] = atom.velocity.x;
    h_velY[s] = atom.velocity.y;
    h_velZ[s] = atom.velocity.z;
    const double3 ru = state.unwrappedPositionBySlot(s);
    backend->h_rx[s] = ru.x;
    backend->h_ry[s] = ru.y;
    backend->h_rz[s] = ru.z;
  }

  ScopedDeviceBuffer d_posX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_imgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_velX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_mass(rt, n * sizeof(double));

  ScopedDeviceBuffer d_chkPosX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkImgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkVelX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFz(rt, n * sizeof(double));

  auto uploadAsync = [&](CUdeviceptr dst, const void* src, std::size_t bytes)
  { rt.check(rt.cuMemcpyHtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyHtoDAsync"); };
  auto copyDtoDAsync = [&](CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
  { rt.check(rt.cuMemcpyDtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyDtoDAsync"); };

  const std::array<double, 9> cell9 = packCellHost(state.cell);
  uploadAsync(backend->d_cell.ptr, cell9.data(), sizeof(cell9));
  uploadAsync(backend->d_rx.ptr, backend->h_rx.data(), n * sizeof(double));
  uploadAsync(backend->d_ry.ptr, backend->h_ry.data(), n * sizeof(double));
  uploadAsync(backend->d_rz.ptr, backend->h_rz.data(), n * sizeof(double));
  uploadAsync(d_posX.ptr, h_posX.data(), n * sizeof(double));
  uploadAsync(d_posY.ptr, h_posY.data(), n * sizeof(double));
  uploadAsync(d_posZ.ptr, h_posZ.data(), n * sizeof(double));
  uploadAsync(d_imgX.ptr, h_imgX.data(), n * sizeof(int));
  uploadAsync(d_imgY.ptr, h_imgY.data(), n * sizeof(int));
  uploadAsync(d_imgZ.ptr, h_imgZ.data(), n * sizeof(int));
  uploadAsync(d_velX.ptr, h_velX.data(), n * sizeof(double));
  uploadAsync(d_velY.ptr, h_velY.data(), n * sizeof(double));
  uploadAsync(d_velZ.ptr, h_velZ.data(), n * sizeof(double));
  uploadAsync(d_mass.ptr, state.massesBySlot.data(), n * sizeof(double));

  const GridBinConfig binCfg = computeGridBinConfig(state.cell, backend->cutoffA, backend->skinA);
  backend->prepareBinBuffer(binCfg);

  // Step 0 force evaluation
  for (;;)
  {
    const int oneFlag = 1;
    const int zeroErr = 0;
    uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
    backend->enqueuePackAtomsAndZeroScalars();
    backend->enqueueNeighborRebuildIfFlagged(binCfg);
    backend->enqueueForceEvaluation(0, 1);

    std::array<double, 6> eTerms0{};
    int err0 = 0;
    rt.check(rt.cuMemcpyDtoHAsync(eTerms0.data(), backend->d_energyTerms.ptr, sizeof(eTerms0), backend->stream),
             "DtoH(eTerms0)");
    rt.check(rt.cuMemcpyDtoHAsync(&err0, backend->d_errorCode.ptr, sizeof(int), backend->stream), "DtoH(err0)");
    rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nveStep0)");
    if (err0 == 5)
    {
      backend->allocateNeighborTables(backend->maxNeighbors * 2);
      continue;
    }
    if (err0 != 0) throwFromGpuErrorCode(err0);
    res.initialPEKcalMol = eTerms0[0] + eTerms0[1] + eTerms0[2] + eTerms0[3] + eTerms0[4] + eTerms0[5];
    break;
  }

  const double halfOuterSkin = 0.5 * (0.95 * backend->skinA);
  const double halfPruneSkin = 0.5 * (0.95 * backend->pruneSkinA);
  double maxOuterDispSq = halfOuterSkin * halfOuterSkin;
  double maxPruneDispSq = halfPruneSkin * halfPruneSkin;
  double dtArg = dtFs;
  double halfDtAccel = 0.5 * dtFs * Constants::MD::ftm2v;
  int useDualArg = backend->useDualList ? 1 : 0;
  const int verletBlockSize = (backend->nAtoms >= 2048) ? 64 : 128;
  const int verletThreads = std::max(backend->nAtoms, 16);

  auto enqueueNveSubStep = [&](int doubleHalfKickFlag, int computeEnergyFlag)
  {
    void* pVerlet[] = {&backend->nAtoms,
                       &doubleHalfKickFlag,
                       &useDualArg,
                       &dtArg,
                       &halfDtAccel,
                       &maxOuterDispSq,
                       &maxPruneDispSq,
                       &backend->d_cell.ptr,
                       &d_mass.ptr,
                       &backend->d_types.ptr,
                       &backend->d_fx.ptr,
                       &backend->d_fy.ptr,
                       &backend->d_fz.ptr,
                       &d_posX.ptr,
                       &d_posY.ptr,
                       &d_posZ.ptr,
                       &d_imgX.ptr,
                       &d_imgY.ptr,
                       &d_imgZ.ptr,
                       &d_velX.ptr,
                       &d_velY.ptr,
                       &d_velZ.ptr,
                       &backend->d_rx.ptr,
                       &backend->d_ry.ptr,
                       &backend->d_rz.ptr,
                       &backend->d_atomsPacked.ptr,
                       &backend->d_energyTerms.ptr,
                       &backend->d_buildRx.ptr,
                       &backend->d_buildRy.ptr,
                       &backend->d_buildRz.ptr,
                       &backend->d_pruneRx.ptr,
                       &backend->d_pruneRy.ptr,
                       &backend->d_pruneRz.ptr,
                       &backend->d_needsRebuild.ptr,
                       &backend->d_needsPrune.ptr};
    backend->launch1D(rt.fnVerletHalfKickDriftWrapAndSkin, verletThreads, verletBlockSize, pVerlet);
    backend->enqueueNeighborRebuildIfFlagged(binCfg);
    backend->enqueueForceEvaluation(0, computeEnergyFlag);
  };

  auto enqueueFinalSecondHalfKick = [&]()
  {
    void* pKick2[] = {&backend->nAtoms,   &halfDtAccel, &d_mass.ptr, &backend->d_fx.ptr, &backend->d_fy.ptr,
                      &backend->d_fz.ptr, &d_velX.ptr,  &d_velY.ptr, &d_velZ.ptr};
    backend->launch1D(rt.fnVerletSecondHalfKick, backend->nAtoms, verletBlockSize, pKick2);
  };

  constexpr std::size_t kChunkSteps = 4096;
  constexpr std::size_t kGraphBatchSteps = 64;
  ScopedCudaGraphExec midStepGraph{};
  bool graphCaptureAttempted = false;
  auto ensureMidGraph = [&]()
  {
    if (!graphCaptureAttempted && steps >= kGraphBatchSteps + 2uz)
    {
      graphCaptureAttempted = true;
      (void)midStepGraph.capture(rt, backend->stream,
                                 [&]()
                                 {
                                   for (std::size_t s = 0; s < kGraphBatchSteps; ++s)
                                   {
                                     enqueueNveSubStep(1, 0);
                                   }
                                 });
    }
  };

  const auto loopStart = std::chrono::steady_clock::now();

  for (std::size_t chunkStart = 1; chunkStart <= steps; chunkStart += kChunkSteps)
  {
    const std::size_t chunkCount = std::min(steps, chunkStart + kChunkSteps - 1) - chunkStart + 1;
    const bool isFinalChunk = (chunkStart + chunkCount - 1 == steps);
    copyDtoDAsync(d_chkPosX.ptr, d_posX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosY.ptr, d_posY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosZ.ptr, d_posZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkImgX.ptr, d_imgX.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgY.ptr, d_imgY.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgZ.ptr, d_imgZ.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkVelX.ptr, d_velX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelY.ptr, d_velY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelZ.ptr, d_velZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRx.ptr, backend->d_rx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRy.ptr, backend->d_ry.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRz.ptr, backend->d_rz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFx.ptr, backend->d_fx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFy.ptr, backend->d_fy.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFz.ptr, backend->d_fz.ptr, n * sizeof(double));

    for (;;)
    {
      if (chunkCount == 1)
      {
        enqueueNveSubStep(0, isFinalChunk ? 1 : 0);
        enqueueFinalSecondHalfKick();
      }
      else
      {
        // First step of chunk: single first half-kick (vel holds completed velocity from step 0 or prior chunk)
        enqueueNveSubStep(0, 0);

        // Middle (chunkCount - 2) steps: fused double half-kick (v + dv) + dv, force-only (computeEnergy = 0)
        const std::size_t midCount = chunkCount - 2;
        ensureMidGraph();
        std::size_t dispatched = 0;
        if (midStepGraph.exec != nullptr)
        {
          while (dispatched + kGraphBatchSteps <= midCount)
          {
            rt.check(rt.cuGraphLaunch(midStepGraph.exec, backend->stream), "cuGraphLaunch(nve64)");
            dispatched += kGraphBatchSteps;
          }
        }
        while (dispatched < midCount)
        {
          enqueueNveSubStep(1, 0);
          ++dispatched;
        }

        // Last step of chunk: fused double half-kick + closing second half-kick (computeEnergy only on final step)
        enqueueNveSubStep(1, isFinalChunk ? 1 : 0);
        enqueueFinalSecondHalfKick();
      }

      int errChunk = 0;
      rt.check(rt.cuMemcpyDtoHAsync(&errChunk, backend->d_errorCode.ptr, sizeof(int), backend->stream),
               "DtoH(nveErrChunk)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nveChunk)");

      if (errChunk == 5)
      {
        midStepGraph.reset();
        graphCaptureAttempted = false;
        backend->allocateNeighborTables(backend->maxNeighbors * 2);
        copyDtoDAsync(d_posX.ptr, d_chkPosX.ptr, n * sizeof(double));
        copyDtoDAsync(d_posY.ptr, d_chkPosY.ptr, n * sizeof(double));
        copyDtoDAsync(d_posZ.ptr, d_chkPosZ.ptr, n * sizeof(double));
        copyDtoDAsync(d_imgX.ptr, d_chkImgX.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgY.ptr, d_chkImgY.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgZ.ptr, d_chkImgZ.ptr, n * sizeof(int));
        copyDtoDAsync(d_velX.ptr, d_chkVelX.ptr, n * sizeof(double));
        copyDtoDAsync(d_velY.ptr, d_chkVelY.ptr, n * sizeof(double));
        copyDtoDAsync(d_velZ.ptr, d_chkVelZ.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rx.ptr, d_chkRx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_ry.ptr, d_chkRy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rz.ptr, d_chkRz.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fx.ptr, d_chkFx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fy.ptr, d_chkFy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fz.ptr, d_chkFz.ptr, n * sizeof(double));
        const int oneFlag = 1;
        const int zeroErr = 0;
        uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
        continue;
      }
      if (errChunk != 0) throwFromGpuErrorCode(errChunk);
      break;
    }
  }

  res.loopWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - loopStart).count();

  std::array<double, 6> eTermsEnd{};
  rt.check(rt.cuMemcpyDtoHAsync(eTermsEnd.data(), backend->d_energyTerms.ptr, sizeof(eTermsEnd), backend->stream),
           "DtoH(eTermsEnd)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posX.data(), d_posX.ptr, n * sizeof(double), backend->stream), "DtoH(posX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posY.data(), d_posY.ptr, n * sizeof(double), backend->stream), "DtoH(posY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posZ.data(), d_posZ.ptr, n * sizeof(double), backend->stream), "DtoH(posZ)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgX.data(), d_imgX.ptr, n * sizeof(int), backend->stream), "DtoH(imgX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgY.data(), d_imgY.ptr, n * sizeof(int), backend->stream), "DtoH(imgY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgZ.data(), d_imgZ.ptr, n * sizeof(int), backend->stream), "DtoH(imgZ)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velX.data(), d_velX.ptr, n * sizeof(double), backend->stream), "DtoH(velX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velY.data(), d_velY.ptr, n * sizeof(double), backend->stream), "DtoH(velY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velZ.data(), d_velZ.ptr, n * sizeof(double), backend->stream), "DtoH(velZ)");
  rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nveDownload)");

  for (std::size_t s = 0; s < n; ++s)
  {
    state.atoms[s].position = double3(h_posX[s], h_posY[s], h_posZ[s]);
    state.atoms[s].image = int3(h_imgX[s], h_imgY[s], h_imgZ[s]);
    state.atoms[s].velocity = double3(h_velX[s], h_velY[s], h_velZ[s]);
  }
  backend->neighborListValid = false;

  res.finalPEKcalMol = eTermsEnd[0] + eTermsEnd[1] + eTermsEnd[2] + eTermsEnd[3] + eTermsEnd[4] + eTermsEnd[5];
  res.finalKEKcalMol = computeKE();
  return res;
}

FLMinimizationSummary runFixedCellFIREGpuResident(FLState& state, FLForceFieldEvaluator& evaluator, double etolRel,
                                                  double ftolKcalMolA, double dmaxA, std::size_t maxIterations,
                                                  std::size_t maxEvaluations)
{
  if (!(dmaxA > 0.0) || etolRel < 0.0 || ftolKcalMolA < 0.0)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: invalid FIRE minimization tolerances");
  }
  if (state.atoms.size() != evaluator.atomCount)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: state/evaluator atom count mismatch in GPU FIRE");
  }

  const auto fireStart = std::chrono::steady_clock::now();
  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    attachCudaForceFieldBackend(evaluator);
    backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  }

  const CudaDriverRuntime& rt = backend->rt;
  rt.ensureCurrentContext();

  const std::size_t n = state.atoms.size();
  const int numPostBlocks = std::max(1, (backend->nAtoms + 127) / 128);
  std::vector<double> h_posX(n), h_posY(n), h_posZ(n);
  std::vector<int> h_imgX(n), h_imgY(n), h_imgZ(n);
  std::vector<double> h_zeroVel(n, 0.0);

  for (std::size_t s = 0; s < n; ++s)
  {
    const FLAtomRecord& atom = state.atoms[s];
    h_posX[s] = atom.position.x;
    h_posY[s] = atom.position.y;
    h_posZ[s] = atom.position.z;
    h_imgX[s] = atom.image.x;
    h_imgY[s] = atom.image.y;
    h_imgZ[s] = atom.image.z;
    const double3 ru = state.unwrappedPositionBySlot(s);
    backend->h_rx[s] = ru.x;
    backend->h_ry[s] = ru.y;
    backend->h_rz[s] = ru.z;
  }

  ScopedDeviceBuffer d_posX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_imgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_velX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_mass(rt, n * sizeof(double));
  ScopedDeviceBuffer d_firePartials1(rt, static_cast<std::size_t>(numPostBlocks) * 4uz * sizeof(double));
  ScopedDeviceBuffer d_fireMaxStep(rt, static_cast<std::size_t>(numPostBlocks) * sizeof(double));
  ScopedDeviceBuffer d_ctrl(rt, sizeof(GPUFireControlHost));
  ScopedDeviceBuffer d_nextCtrl(rt, sizeof(GPUFireControlHost));

  ScopedDeviceBuffer d_chkPosX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkImgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkVelX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkEnergyTerms(rt, 6 * sizeof(double));
  ScopedDeviceBuffer d_chkCtrl(rt, sizeof(GPUFireControlHost));

  auto uploadAsync = [&](CUdeviceptr dst, const void* src, std::size_t bytes)
  { rt.check(rt.cuMemcpyHtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyHtoDAsync"); };
  auto copyDtoDAsync = [&](CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
  { rt.check(rt.cuMemcpyDtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyDtoDAsync"); };

  const std::array<double, 9> cell9 = packCellHost(state.cell);
  uploadAsync(backend->d_cell.ptr, cell9.data(), sizeof(cell9));
  uploadAsync(backend->d_rx.ptr, backend->h_rx.data(), n * sizeof(double));
  uploadAsync(backend->d_ry.ptr, backend->h_ry.data(), n * sizeof(double));
  uploadAsync(backend->d_rz.ptr, backend->h_rz.data(), n * sizeof(double));
  uploadAsync(d_posX.ptr, h_posX.data(), n * sizeof(double));
  uploadAsync(d_posY.ptr, h_posY.data(), n * sizeof(double));
  uploadAsync(d_posZ.ptr, h_posZ.data(), n * sizeof(double));
  uploadAsync(d_imgX.ptr, h_imgX.data(), n * sizeof(int));
  uploadAsync(d_imgY.ptr, h_imgY.data(), n * sizeof(int));
  uploadAsync(d_imgZ.ptr, h_imgZ.data(), n * sizeof(int));
  uploadAsync(d_velX.ptr, h_zeroVel.data(), n * sizeof(double));
  uploadAsync(d_velY.ptr, h_zeroVel.data(), n * sizeof(double));
  uploadAsync(d_velZ.ptr, h_zeroVel.data(), n * sizeof(double));
  uploadAsync(d_mass.ptr, state.massesBySlot.data(), n * sizeof(double));

  const GridBinConfig binCfg = computeGridBinConfig(state.cell, backend->cutoffA, backend->skinA);
  backend->prepareBinBuffer(binCfg);

  int numBlocksArg = numPostBlocks;
  double ftolArg = ftolKcalMolA;
  GPUFireControlHost ctrlHost{};

  // Initial evaluation at iteration 0
  for (;;)
  {
    const int oneFlag = 1;
    const int zeroVal = 0;
    GPUFireControlHost zeroCtrl{};
    uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_errorCode.ptr, &zeroVal, sizeof(int));
    uploadAsync(d_ctrl.ptr, &zeroCtrl, sizeof(zeroCtrl));

    backend->enqueuePackAtomsAndZeroScalars();
    backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
    backend->enqueueForceEvaluation(0, 1);

    void* pRed0[] = {&backend->nAtoms,   &d_ctrl.ptr,         &backend->d_errorCode.ptr, &d_velX.ptr,
                     &d_velY.ptr,        &d_velZ.ptr,         &backend->d_fx.ptr,        &backend->d_fy.ptr,
                     &backend->d_fz.ptr, &d_firePartials1.ptr};
    backend->launch1D(rt.fnFireReduceStage1, numPostBlocks * 128, 128, pRed0);

    void* pInit[] = {&numBlocksArg,        &ftolArg,    &backend->d_energyTerms.ptr,
                     &d_firePartials1.ptr, &d_ctrl.ptr, &d_nextCtrl.ptr};
    backend->launch1D(rt.fnFireInitControl, 1, 1, pInit);

    int err0 = 0;
    rt.check(rt.cuMemcpyDtoHAsync(&ctrlHost, d_ctrl.ptr, sizeof(ctrlHost), backend->stream), "DtoH(fireCtrl0)");
    rt.check(rt.cuMemcpyDtoHAsync(&err0, backend->d_errorCode.ptr, sizeof(int), backend->stream), "DtoH(fireErr0)");
    rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(fire0)");
    if (err0 == 5)
    {
      backend->allocateNeighborTables(backend->maxNeighbors * 2);
      continue;
    }
    if (err0 != 0) throwFromGpuErrorCode(err0);
    break;
  }

  int maxIterArg = static_cast<int>(std::min<std::size_t>(maxIterations, 2000000000uz));
  int maxEvalArg = static_cast<int>(std::min<std::size_t>(maxEvaluations, 2000000000uz));
  double etolArg = etolRel;
  double dmaxArg = dmaxA;
  double ftm2vArg = Constants::MD::ftm2v;
  int useDualArg = backend->useDualList ? 1 : 0;
  const double halfOuterSkin = 0.5 * (0.95 * backend->skinA);
  const double halfPruneSkin = 0.5 * (0.95 * backend->pruneSkinA);
  double maxOuterDispSq = halfOuterSkin * halfOuterSkin;
  double maxPruneDispSq = halfPruneSkin * halfPruneSkin;

  auto enqueueOneFireIteration = [&]()
  {
    void* pS1[] = {&backend->nAtoms,   &d_ctrl.ptr,         &backend->d_errorCode.ptr, &d_velX.ptr,
                   &d_velY.ptr,        &d_velZ.ptr,         &backend->d_fx.ptr,        &backend->d_fy.ptr,
                   &backend->d_fz.ptr, &d_firePartials1.ptr};
    backend->launch1D(rt.fnFireReduceStage1, numPostBlocks * 128, 128, pS1);

    void* pS2[] = {&backend->nAtoms,
                   &numBlocksArg,
                   &maxIterArg,
                   &maxEvalArg,
                   &etolArg,
                   &ftolArg,
                   &ftm2vArg,
                   &d_ctrl.ptr,
                   &d_nextCtrl.ptr,
                   &backend->d_errorCode.ptr,
                   &backend->d_energyTerms.ptr,
                   &d_firePartials1.ptr,
                   &d_mass.ptr,
                   &backend->d_fx.ptr,
                   &backend->d_fy.ptr,
                   &backend->d_fz.ptr,
                   &d_velX.ptr,
                   &d_velY.ptr,
                   &d_velZ.ptr,
                   &d_fireMaxStep.ptr};
    backend->launch1D(rt.fnFireControlAndVelStage2, numPostBlocks * 128, 128, pS2);

    void* pS3[] = {&backend->nAtoms,
                   &numBlocksArg,
                   &useDualArg,
                   &dmaxArg,
                   &maxOuterDispSq,
                   &maxPruneDispSq,
                   &d_nextCtrl.ptr,
                   &backend->d_errorCode.ptr,
                   &d_fireMaxStep.ptr,
                   &backend->d_cell.ptr,
                   &backend->d_types.ptr,
                   &d_velX.ptr,
                   &d_velY.ptr,
                   &d_velZ.ptr,
                   &d_posX.ptr,
                   &d_posY.ptr,
                   &d_posZ.ptr,
                   &d_imgX.ptr,
                   &d_imgY.ptr,
                   &d_imgZ.ptr,
                   &backend->d_rx.ptr,
                   &backend->d_ry.ptr,
                   &backend->d_rz.ptr,
                   &backend->d_atomsPacked.ptr,
                   &backend->d_energyTerms.ptr,
                   &backend->d_buildRx.ptr,
                   &backend->d_buildRy.ptr,
                   &backend->d_buildRz.ptr,
                   &backend->d_pruneRx.ptr,
                   &backend->d_pruneRy.ptr,
                   &backend->d_pruneRz.ptr,
                   &backend->d_needsRebuild.ptr,
                   &backend->d_needsPrune.ptr};
    backend->launch1D(rt.fnFireStepWrapAndSkinStage3, numPostBlocks * 128, 128, pS3);

    backend->enqueueNeighborRebuildIfFlagged(binCfg, false);
    void* pCommit[] = {&d_ctrl.ptr, &d_nextCtrl.ptr, &backend->d_needsRebuild.ptr, &backend->d_needsPrune.ptr};
    backend->launch1D(rt.fnFireCommitControlAndClearFlags, 1, 1, pCommit);
    backend->enqueueForceEvaluation(0, 1);
  };

  constexpr std::size_t kFireBatch = 16;
  ScopedCudaGraphExec fireGraph{};
  bool graphAttempted = false;

  while (ctrlHost.converged == 0 && maxIterations > 0 && maxEvaluations > 1)
  {
    copyDtoDAsync(d_chkPosX.ptr, d_posX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosY.ptr, d_posY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosZ.ptr, d_posZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkImgX.ptr, d_imgX.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgY.ptr, d_imgY.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgZ.ptr, d_imgZ.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkVelX.ptr, d_velX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelY.ptr, d_velY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelZ.ptr, d_velZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRx.ptr, backend->d_rx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRy.ptr, backend->d_ry.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRz.ptr, backend->d_rz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFx.ptr, backend->d_fx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFy.ptr, backend->d_fy.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFz.ptr, backend->d_fz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkEnergyTerms.ptr, backend->d_energyTerms.ptr, 6 * sizeof(double));
    copyDtoDAsync(d_chkCtrl.ptr, d_ctrl.ptr, sizeof(GPUFireControlHost));

    for (;;)
    {
      if (!graphAttempted && maxIterations >= kFireBatch)
      {
        graphAttempted = true;
        (void)fireGraph.capture(rt, backend->stream,
                                [&]()
                                {
                                  for (std::size_t s = 0; s < kFireBatch; ++s)
                                  {
                                    enqueueOneFireIteration();
                                  }
                                });
      }

      if (fireGraph.exec != nullptr)
      {
        rt.check(rt.cuGraphLaunch(fireGraph.exec, backend->stream), "cuGraphLaunch(fire16)");
      }
      else
      {
        for (std::size_t s = 0; s < kFireBatch; ++s)
        {
          enqueueOneFireIteration();
        }
      }

      int errBatch = 0;
      rt.check(rt.cuMemcpyDtoHAsync(&ctrlHost, d_ctrl.ptr, sizeof(ctrlHost), backend->stream), "DtoH(fireCtrl)");
      rt.check(rt.cuMemcpyDtoHAsync(&errBatch, backend->d_errorCode.ptr, sizeof(int), backend->stream),
               "DtoH(fireErr)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(fireBatch)");

      if (errBatch == 5)
      {
        fireGraph.reset();
        graphAttempted = false;
        backend->allocateNeighborTables(backend->maxNeighbors * 2);
        copyDtoDAsync(d_posX.ptr, d_chkPosX.ptr, n * sizeof(double));
        copyDtoDAsync(d_posY.ptr, d_chkPosY.ptr, n * sizeof(double));
        copyDtoDAsync(d_posZ.ptr, d_chkPosZ.ptr, n * sizeof(double));
        copyDtoDAsync(d_imgX.ptr, d_chkImgX.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgY.ptr, d_chkImgY.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgZ.ptr, d_chkImgZ.ptr, n * sizeof(int));
        copyDtoDAsync(d_velX.ptr, d_chkVelX.ptr, n * sizeof(double));
        copyDtoDAsync(d_velY.ptr, d_chkVelY.ptr, n * sizeof(double));
        copyDtoDAsync(d_velZ.ptr, d_chkVelZ.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rx.ptr, d_chkRx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_ry.ptr, d_chkRy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rz.ptr, d_chkRz.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fx.ptr, d_chkFx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fy.ptr, d_chkFy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fz.ptr, d_chkFz.ptr, n * sizeof(double));
        copyDtoDAsync(d_ctrl.ptr, d_chkCtrl.ptr, sizeof(GPUFireControlHost));
        const int oneFlag = 1;
        const int zeroErr = 0;
        uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
        backend->enqueuePackAtomsAndZeroScalars();
        backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
        copyDtoDAsync(backend->d_energyTerms.ptr, d_chkEnergyTerms.ptr, 6 * sizeof(double));
        continue;
      }
      if (errBatch != 0) throwFromGpuErrorCode(errBatch);
      break;
    }

    // Perform final check if pendingCheck is still set right at maxIterations/maxEvaluations boundary
    if (ctrlHost.converged == 0 && ctrlHost.pendingCheck != 0 &&
        (ctrlHost.iterations >= maxIterArg || ctrlHost.evaluations >= maxEvalArg))
    {
      enqueueOneFireIteration();
      rt.check(rt.cuMemcpyDtoHAsync(&ctrlHost, d_ctrl.ptr, sizeof(ctrlHost), backend->stream), "DtoH(fireCtrlFinal)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(fireFinalCheck)");
      break;
    }
  }

  rt.check(rt.cuMemcpyDtoHAsync(h_posX.data(), d_posX.ptr, n * sizeof(double), backend->stream), "DtoH(firePosX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posY.data(), d_posY.ptr, n * sizeof(double), backend->stream), "DtoH(firePosY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posZ.data(), d_posZ.ptr, n * sizeof(double), backend->stream), "DtoH(firePosZ)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgX.data(), d_imgX.ptr, n * sizeof(int), backend->stream), "DtoH(fireImgX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgY.data(), d_imgY.ptr, n * sizeof(int), backend->stream), "DtoH(fireImgY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgZ.data(), d_imgZ.ptr, n * sizeof(int), backend->stream), "DtoH(fireImgZ)");
  rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(fireDownload)");

  for (std::size_t s = 0; s < n; ++s)
  {
    state.atoms[s].position = double3(h_posX[s], h_posY[s], h_posZ[s]);
    state.atoms[s].image = int3(h_imgX[s], h_imgY[s], h_imgZ[s]);
  }
  backend->neighborListValid = false;

  // Final single-point evaluation with virial=true to populate exact final stress tensor
  FLEvaluationResult finalEval{};
  backend->evaluateInto(state, finalEval, true);

  double maxAtomForce = 0.0;
  for (const double3& f : finalEval.forcesBySlot) maxAtomForce = std::max(maxAtomForce, f.length());
  double maxAbsPress = 0.0;
  for (double p : finalEval.pressureAtm) maxAbsPress = std::max(maxAbsPress, std::abs(p));

  FLMinimizationSummary summary{};
  summary.iterations = static_cast<std::size_t>(ctrlHost.iterations);
  summary.evaluations = static_cast<std::size_t>(ctrlHost.evaluations);
  summary.initialPEKcalMol = ctrlHost.initialPE;
  summary.finalPEKcalMol = finalEval.energy.pe;
  summary.maxAtomForceNormKcalMolA = maxAtomForce;
  summary.maxAbsPressureAtm = maxAbsPress;
  summary.converged = (ctrlHost.converged == 1);
  summary.optimizer = "fire_cuda_gpu";
  summary.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fireStart).count();
  return summary;
}

std::vector<double> runFixedCellMSDGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                               std::span<const double3> anchorUnwrappedBySlot,
                                               std::span<const std::size_t> sortedTypeIds,
                                               std::size_t equilibrationSteps, std::size_t averagingSteps,
                                               std::size_t sampleIntervalSteps, double temperatureK,
                                               double tauThermostatFs, double dtFs, std::uint64_t seed,
                                               FLThermostatKind thermostat)
{
  const std::size_t n = state.atoms.size();
  const std::size_t nTypes = sortedTypeIds.size();
  if (n != evaluator.atomCount || anchorUnwrappedBySlot.size() != n || sampleIntervalSteps == 0 || averagingSteps == 0)
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: invalid arguments in runFixedCellMSDGpuResident");
  }

  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    attachCudaForceFieldBackend(evaluator);
    backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  }
  const CudaDriverRuntime& rt = backend->rt;
  rt.ensureCurrentContext();

  const bool useProjectedLangevin = (thermostat == FLThermostatKind::ProjectedLangevin);
  const double langC1 = std::exp(-dtFs / tauThermostatFs);
  const double langC2 =
      std::sqrt(std::max(0.0, 1.0 - langC1 * langC1) * (Constants::MD::boltz * temperatureK) / Constants::MD::mvv2e);

  RandomNumber msdVelRng(static_cast<std::size_t>(seed));
  RandomNumber msdCsvrRng(static_cast<std::size_t>(seed));
  initializeGaussianVelocities(state, temperatureK, msdVelRng);

  std::map<std::size_t, int> typeToIdx;
  std::vector<std::size_t> countsByType(nTypes, 0uz);
  for (std::size_t t = 0; t < nTypes; ++t) typeToIdx[sortedTypeIds[t]] = static_cast<int>(t);

  std::vector<double> h_posX(n), h_posY(n), h_posZ(n);
  std::vector<int> h_imgX(n), h_imgY(n), h_imgZ(n);
  std::vector<double> h_velX(n), h_velY(n), h_velZ(n);
  std::vector<double> h_x0X(n), h_x0Y(n), h_x0Z(n);
  std::vector<double> h_twoSpring(n, 2.0);  // 0.5 * 2.0 * |r^u - r0^u|^2 == |r^u - r0^u|^2 with lambda == 0.0
  std::vector<double> h_langNoiseScale(n);
  std::vector<unsigned int> h_atomIds(n);
  std::vector<int> h_typeIdx(n, 0);

  for (std::size_t s = 0; s < n; ++s)
  {
    const FLAtomRecord& atom = state.atoms[s];
    h_posX[s] = atom.position.x;
    h_posY[s] = atom.position.y;
    h_posZ[s] = atom.position.z;
    h_imgX[s] = atom.image.x;
    h_imgY[s] = atom.image.y;
    h_imgZ[s] = atom.image.z;
    h_velX[s] = atom.velocity.x;
    h_velY[s] = atom.velocity.y;
    h_velZ[s] = atom.velocity.z;
    const double3 ru = state.unwrappedPositionBySlot(s);
    backend->h_rx[s] = ru.x;
    backend->h_ry[s] = ru.y;
    backend->h_rz[s] = ru.z;
    h_x0X[s] = anchorUnwrappedBySlot[s].x;
    h_x0Y[s] = anchorUnwrappedBySlot[s].y;
    h_x0Z[s] = anchorUnwrappedBySlot[s].z;
    h_langNoiseScale[s] = langC2 / std::sqrt(state.massesBySlot[s]);
    h_atomIds[s] = static_cast<unsigned int>(atom.id);
    const int ti = typeToIdx.at(atom.type);
    h_typeIdx[s] = ti;
    countsByType[static_cast<std::size_t>(ti)] += 1uz;
  }

  constexpr std::size_t kChunkSteps = 4096;
  constexpr std::size_t kGraphBatchSteps = 64;
  const int numPostBlocks = std::max(1, (backend->nAtoms + 127) / 128);
  const int verletBlockSize = (backend->nAtoms >= 2048) ? 64 : 128;

  ScopedDeviceBuffer d_posX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_imgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_velX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_x0X(rt, n * sizeof(double));
  ScopedDeviceBuffer d_x0Y(rt, n * sizeof(double));
  ScopedDeviceBuffer d_x0Z(rt, n * sizeof(double));
  ScopedDeviceBuffer d_mass(rt, n * sizeof(double));
  ScopedDeviceBuffer d_springBySlot(rt, n * sizeof(double));
  ScopedDeviceBuffer d_langNoiseScale(rt, n * sizeof(double));
  ScopedDeviceBuffer d_atomIds(rt, n * sizeof(unsigned int));
  ScopedDeviceBuffer d_langBlockMom(rt, static_cast<std::size_t>(numPostBlocks) * 3uz * sizeof(double));
  ScopedDeviceBuffer d_typeIdxBySlot(rt, n * sizeof(int));
  ScopedDeviceBuffer d_fUsedX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_fUsedY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_fUsedZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_postPartials1(rt, static_cast<std::size_t>(numPostBlocks) * 7uz * sizeof(double));
  ScopedDeviceBuffer d_postPartials2(rt, static_cast<std::size_t>(numPostBlocks) * 7uz * sizeof(double));
  ScopedDeviceBuffer d_postMv2After(rt, static_cast<std::size_t>(numPostBlocks) * sizeof(double));
  ScopedDeviceBuffer d_postTypePartials(
      rt, static_cast<std::size_t>(numPostBlocks) * std::max<std::size_t>(1, nTypes) * sizeof(double));
  ScopedDeviceBuffer d_stepInputs(rt, (kChunkSteps + 1) * sizeof(GPUStepInputHost));
  ScopedDeviceBuffer d_latchedStep(rt, sizeof(GPUStepInputHost));
  ScopedDeviceBuffer d_stepCursor(rt, sizeof(int));
  ScopedDeviceBuffer d_stepRecords(rt, (kChunkSteps + 1) * sizeof(GPUStepRecordHost));
  ScopedDeviceBuffer d_monitorTypeEnergies(rt, (kChunkSteps + 1) * std::max<std::size_t>(1, nTypes) * sizeof(double));

  ScopedDeviceBuffer d_chkPosX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkImgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkVelX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFUsedX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFUsedY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFUsedZ(rt, n * sizeof(double));

  auto uploadAsync = [&](CUdeviceptr dst, const void* src, std::size_t bytes)
  { rt.check(rt.cuMemcpyHtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyHtoDAsync"); };
  auto copyDtoDAsync = [&](CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
  { rt.check(rt.cuMemcpyDtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyDtoDAsync"); };

  const std::array<double, 9> cell9 = packCellHost(state.cell);
  uploadAsync(backend->d_cell.ptr, cell9.data(), sizeof(cell9));
  uploadAsync(backend->d_rx.ptr, backend->h_rx.data(), n * sizeof(double));
  uploadAsync(backend->d_ry.ptr, backend->h_ry.data(), n * sizeof(double));
  uploadAsync(backend->d_rz.ptr, backend->h_rz.data(), n * sizeof(double));
  uploadAsync(d_posX.ptr, h_posX.data(), n * sizeof(double));
  uploadAsync(d_posY.ptr, h_posY.data(), n * sizeof(double));
  uploadAsync(d_posZ.ptr, h_posZ.data(), n * sizeof(double));
  uploadAsync(d_imgX.ptr, h_imgX.data(), n * sizeof(int));
  uploadAsync(d_imgY.ptr, h_imgY.data(), n * sizeof(int));
  uploadAsync(d_imgZ.ptr, h_imgZ.data(), n * sizeof(int));
  uploadAsync(d_velX.ptr, h_velX.data(), n * sizeof(double));
  uploadAsync(d_velY.ptr, h_velY.data(), n * sizeof(double));
  uploadAsync(d_velZ.ptr, h_velZ.data(), n * sizeof(double));
  uploadAsync(d_x0X.ptr, h_x0X.data(), n * sizeof(double));
  uploadAsync(d_x0Y.ptr, h_x0Y.data(), n * sizeof(double));
  uploadAsync(d_x0Z.ptr, h_x0Z.data(), n * sizeof(double));
  uploadAsync(d_mass.ptr, state.massesBySlot.data(), n * sizeof(double));
  uploadAsync(d_springBySlot.ptr, h_twoSpring.data(), n * sizeof(double));
  uploadAsync(d_langNoiseScale.ptr, h_langNoiseScale.data(), n * sizeof(double));
  uploadAsync(d_atomIds.ptr, h_atomIds.data(), n * sizeof(unsigned int));
  uploadAsync(d_typeIdxBySlot.ptr, h_typeIdx.data(), n * sizeof(int));

  const GridBinConfig binCfg = computeGridBinConfig(state.cell, backend->cutoffA, backend->skinA);
  backend->prepareBinBuffer(binCfg);
  const double halfOuterSkin = 0.5 * (0.95 * backend->skinA);
  const double halfPruneSkin = 0.5 * (0.95 * backend->pruneSkinA);
  double maxOuterDispSq = halfOuterSkin * halfOuterSkin;
  double maxPruneDispSq = halfPruneSkin * halfPruneSkin;
  double dtArg = dtFs;
  double halfDtFs = 0.5 * dtFs;
  double halfDtAccel = 0.5 * dtFs * Constants::MD::ftm2v;
  double langC1Arg = langC1;
  unsigned long long seedArg = static_cast<unsigned long long>(seed);
  double totalMassU = state.totalMassU;
  double mvv2e = Constants::MD::mvv2e;
  const std::size_t nu = 3 * n - 3;
  double csvrA = std::exp(-dtFs / tauThermostatFs);
  double csvrTargetK = 0.5 * static_cast<double>(nu) * Constants::MD::boltz * temperatureK;
  int nTypesInt = static_cast<int>(nTypes);
  int numBlocksArg = numPostBlocks;
  int useDualArg = backend->useDualList ? 1 : 0;

  auto enqueuePostStages = [&](int doVel)
  {
    void* pS1[] = {&backend->nAtoms,     &nTypesInt,           &d_stepInputs.ptr,
                   &d_stepCursor.ptr,    &backend->d_rx.ptr,   &backend->d_ry.ptr,
                   &backend->d_rz.ptr,   &d_x0X.ptr,           &d_x0Y.ptr,
                   &d_x0Z.ptr,           &d_mass.ptr,          &d_springBySlot.ptr,
                   &d_typeIdxBySlot.ptr, &backend->d_fx.ptr,   &backend->d_fy.ptr,
                   &backend->d_fz.ptr,   &d_fUsedX.ptr,        &d_fUsedY.ptr,
                   &d_fUsedZ.ptr,        &d_postPartials1.ptr, &d_postTypePartials.ptr};
    backend->launch1D(rt.fnSwitchingPostStage1, numPostBlocks * 128, 128, pS1);

    void* pS2[] = {&backend->nAtoms,
                   &numBlocksArg,
                   &nTypesInt,
                   &doVel,
                   &totalMassU,
                   &halfDtAccel,
                   &d_stepInputs.ptr,
                   &d_stepCursor.ptr,
                   &d_latchedStep.ptr,
                   &d_postPartials1.ptr,
                   &d_postTypePartials.ptr,
                   &d_mass.ptr,
                   &d_fUsedX.ptr,
                   &d_fUsedY.ptr,
                   &d_fUsedZ.ptr,
                   &d_velX.ptr,
                   &d_velY.ptr,
                   &d_velZ.ptr,
                   &d_postPartials2.ptr,
                   &d_monitorTypeEnergies.ptr};
    backend->launch1D(rt.fnSwitchingPostStage2, numPostBlocks * 128, 128, pS2);

    if (useProjectedLangevin)
    {
      void* pLS3[] = {&backend->nAtoms,     &numBlocksArg,        &doVel,
                      &totalMassU,          &d_latchedStep.ptr,   &d_stepCursor.ptr,
                      &d_postPartials1.ptr, &d_postPartials2.ptr, &backend->d_energyTerms.ptr,
                      &d_velX.ptr,          &d_velY.ptr,          &d_velZ.ptr,
                      &d_stepRecords.ptr};
      backend->launch1D(rt.fnLangevinPostStage3, doVel != 0 ? numPostBlocks * 128 : 128, 128, pLS3);
    }
    else
    {
      if (doVel != 0)
      {
        void* pS2b[] = {&backend->nAtoms, &numBlocksArg, &totalMassU, &d_postPartials2.ptr, &d_mass.ptr,
                        &d_velX.ptr,      &d_velY.ptr,   &d_velZ.ptr, &d_postMv2After.ptr};
        backend->launch1D(rt.fnSwitchingCsvrStage2b, numPostBlocks * 128, 128, pS2b);
      }
      void* pS3[] = {&backend->nAtoms,
                     &numBlocksArg,
                     &doVel,
                     &totalMassU,
                     &mvv2e,
                     &csvrA,
                     &csvrTargetK,
                     &d_latchedStep.ptr,
                     &d_stepCursor.ptr,
                     &d_postPartials1.ptr,
                     &d_postPartials2.ptr,
                     &d_postMv2After.ptr,
                     &backend->d_energyTerms.ptr,
                     &d_velX.ptr,
                     &d_velY.ptr,
                     &d_velZ.ptr,
                     &d_stepRecords.ptr,
                     &backend->d_errorCode.ptr};
      backend->launch1D(rt.fnSwitchingCsvrStage3, doVel != 0 ? numPostBlocks * 128 : 128, 128, pS3);
    }
  };

  // Initial force evaluation at step 0
  for (;;)
  {
    const int oneFlag = 1;
    const int zeroVal = 0;
    const GPUStepInputHost in0{0.0, 0.0, 0.0, 0ull, 0, -1};
    uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_errorCode.ptr, &zeroVal, sizeof(int));
    uploadAsync(d_stepInputs.ptr, &in0, sizeof(in0));
    uploadAsync(d_stepCursor.ptr, &zeroVal, sizeof(int));
    backend->enqueuePackAtomsAndZeroScalars();
    backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
    backend->enqueueForceEvaluation(0, 0);
    enqueuePostStages(0);
    int err0 = 0;
    rt.check(rt.cuMemcpyDtoHAsync(&err0, backend->d_errorCode.ptr, sizeof(int), backend->stream), "DtoH(msdErr0)");
    rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(msd0)");
    if (err0 == 5)
    {
      backend->allocateNeighborTables(backend->maxNeighbors * 2);
      continue;
    }
    if (err0 != 0) throwFromGpuErrorCode(err0);
    break;
  }

  auto enqueueOneMsdStep = [&]()
  {
    if (useProjectedLangevin)
    {
      void* pHalf1[] = {&backend->nAtoms, &seedArg,      &d_stepInputs.ptr, &d_stepCursor.ptr,     &halfDtFs,
                        &halfDtAccel,     &langC1Arg,    &d_mass.ptr,       &d_langNoiseScale.ptr, &d_atomIds.ptr,
                        &d_fUsedX.ptr,    &d_fUsedY.ptr, &d_fUsedZ.ptr,     &d_posX.ptr,           &d_posY.ptr,
                        &d_posZ.ptr,      &d_velX.ptr,   &d_velY.ptr,       &d_velZ.ptr,           &d_langBlockMom.ptr};
      backend->launch1D(rt.fnLangevinBaoabHalf1AndO, numPostBlocks * 128, 128, pHalf1);

      void* pWrap[] = {&backend->nAtoms,
                       &numBlocksArg,
                       &useDualArg,
                       &halfDtFs,
                       &totalMassU,
                       &maxOuterDispSq,
                       &maxPruneDispSq,
                       &backend->d_cell.ptr,
                       &backend->d_types.ptr,
                       &d_langBlockMom.ptr,
                       &d_posX.ptr,
                       &d_posY.ptr,
                       &d_posZ.ptr,
                       &d_imgX.ptr,
                       &d_imgY.ptr,
                       &d_imgZ.ptr,
                       &d_velX.ptr,
                       &d_velY.ptr,
                       &d_velZ.ptr,
                       &backend->d_rx.ptr,
                       &backend->d_ry.ptr,
                       &backend->d_rz.ptr,
                       &backend->d_atomsPacked.ptr,
                       &backend->d_energyTerms.ptr,
                       &backend->d_buildRx.ptr,
                       &backend->d_buildRy.ptr,
                       &backend->d_buildRz.ptr,
                       &backend->d_pruneRx.ptr,
                       &backend->d_pruneRy.ptr,
                       &backend->d_pruneRz.ptr,
                       &backend->d_needsRebuild.ptr,
                       &backend->d_needsPrune.ptr};
      backend->launch1D(rt.fnLangevinBaoabProjectAndWrap, numPostBlocks * 128, 128, pWrap);
    }
    else
    {
      int singleKickArg = 0;
      const int verletThreads = std::max(backend->nAtoms, 16);
      void* pVerlet[] = {&backend->nAtoms,
                         &singleKickArg,
                         &useDualArg,
                         &dtArg,
                         &halfDtAccel,
                         &maxOuterDispSq,
                         &maxPruneDispSq,
                         &backend->d_cell.ptr,
                         &d_mass.ptr,
                         &backend->d_types.ptr,
                         &d_fUsedX.ptr,
                         &d_fUsedY.ptr,
                         &d_fUsedZ.ptr,
                         &d_posX.ptr,
                         &d_posY.ptr,
                         &d_posZ.ptr,
                         &d_imgX.ptr,
                         &d_imgY.ptr,
                         &d_imgZ.ptr,
                         &d_velX.ptr,
                         &d_velY.ptr,
                         &d_velZ.ptr,
                         &backend->d_rx.ptr,
                         &backend->d_ry.ptr,
                         &backend->d_rz.ptr,
                         &backend->d_atomsPacked.ptr,
                         &backend->d_energyTerms.ptr,
                         &backend->d_buildRx.ptr,
                         &backend->d_buildRy.ptr,
                         &backend->d_buildRz.ptr,
                         &backend->d_pruneRx.ptr,
                         &backend->d_pruneRy.ptr,
                         &backend->d_pruneRz.ptr,
                         &backend->d_needsRebuild.ptr,
                         &backend->d_needsPrune.ptr};
      backend->launch1D(rt.fnVerletHalfKickDriftWrapAndSkin, verletThreads, verletBlockSize, pVerlet);
    }
    backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
    backend->enqueueForceEvaluation(0, 0);
    enqueuePostStages(1);
  };

  const std::size_t totalMsdSteps = equilibrationSteps + averagingSteps;
  ScopedCudaGraphExec msdGraph{};
  bool graphAttempted = false;
  std::vector<GPUStepInputHost> h_stepInputs(kChunkSteps);
  std::vector<double> h_chunkMonitorTypes(kChunkSteps * std::max<std::size_t>(1, nTypes), 0.0);
  std::vector<ExactAccumulator> msdSums(nTypes);
  std::size_t msdSampleCount = 0;

  for (std::size_t chunkStart = 1; chunkStart <= totalMsdSteps; chunkStart += kChunkSteps)
  {
    const std::size_t chunkCount = std::min(totalMsdSteps, chunkStart + kChunkSteps - 1) - chunkStart + 1;
    const RandomNumber savedRng = msdCsvrRng;
    copyDtoDAsync(d_chkPosX.ptr, d_posX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosY.ptr, d_posY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosZ.ptr, d_posZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkImgX.ptr, d_imgX.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgY.ptr, d_imgY.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgZ.ptr, d_imgZ.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkVelX.ptr, d_velX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelY.ptr, d_velY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelZ.ptr, d_velZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRx.ptr, backend->d_rx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRy.ptr, backend->d_ry.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRz.ptr, backend->d_rz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFUsedX.ptr, d_fUsedX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFUsedY.ptr, d_fUsedY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFUsedZ.ptr, d_fUsedZ.ptr, n * sizeof(double));

    for (;;)
    {
      int monitorCount = 0;
      for (std::size_t offset = 0; offset < chunkCount; ++offset)
      {
        const std::size_t step = chunkStart + offset;
        const bool sampleHere =
            (step > equilibrationSteps) && (((step - equilibrationSteps) % sampleIntervalSteps) == 0);
        GPUStepInputHost in{};
        in.lambdaVal = 0.0;
        if (!useProjectedLangevin)
        {
          in.csvrZ = msdCsvrRng.Gaussian();
          in.csvrY = sampleChiSquared(msdCsvrRng, nu - 1);
        }
        in.stepIndex = static_cast<unsigned long long>(step);
        in.recordIdx = static_cast<int>(offset);
        in.monitorRecordIdx = sampleHere ? monitorCount++ : -1;
        h_stepInputs[offset] = in;
      }

      const int zeroCur = 0;
      uploadAsync(d_stepInputs.ptr, h_stepInputs.data(), chunkCount * sizeof(GPUStepInputHost));
      uploadAsync(d_stepCursor.ptr, &zeroCur, sizeof(int));

      if (!graphAttempted && totalMsdSteps >= kGraphBatchSteps)
      {
        graphAttempted = true;
        (void)msdGraph.capture(rt, backend->stream,
                               [&]()
                               {
                                 for (std::size_t s = 0; s < kGraphBatchSteps; ++s) enqueueOneMsdStep();
                               });
      }

      std::size_t dispatched = 0;
      if (msdGraph.exec != nullptr)
      {
        while (dispatched + kGraphBatchSteps <= chunkCount)
        {
          rt.check(rt.cuGraphLaunch(msdGraph.exec, backend->stream), "cuGraphLaunch(msd64)");
          dispatched += kGraphBatchSteps;
        }
      }
      while (dispatched < chunkCount)
      {
        enqueueOneMsdStep();
        ++dispatched;
      }

      int errChunk = 0;
      if (monitorCount > 0 && nTypes > 0)
      {
        rt.check(
            rt.cuMemcpyDtoHAsync(h_chunkMonitorTypes.data(), d_monitorTypeEnergies.ptr,
                                 static_cast<std::size_t>(monitorCount) * nTypes * sizeof(double), backend->stream),
            "DtoH(msdTypes)");
      }
      rt.check(rt.cuMemcpyDtoHAsync(&errChunk, backend->d_errorCode.ptr, sizeof(int), backend->stream),
               "DtoH(msdErrChunk)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(msdChunk)");

      if (errChunk == 5)
      {
        msdGraph.reset();
        graphAttempted = false;
        backend->allocateNeighborTables(backend->maxNeighbors * 2);
        msdCsvrRng = savedRng;
        copyDtoDAsync(d_posX.ptr, d_chkPosX.ptr, n * sizeof(double));
        copyDtoDAsync(d_posY.ptr, d_chkPosY.ptr, n * sizeof(double));
        copyDtoDAsync(d_posZ.ptr, d_chkPosZ.ptr, n * sizeof(double));
        copyDtoDAsync(d_imgX.ptr, d_chkImgX.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgY.ptr, d_chkImgY.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgZ.ptr, d_chkImgZ.ptr, n * sizeof(int));
        copyDtoDAsync(d_velX.ptr, d_chkVelX.ptr, n * sizeof(double));
        copyDtoDAsync(d_velY.ptr, d_chkVelY.ptr, n * sizeof(double));
        copyDtoDAsync(d_velZ.ptr, d_chkVelZ.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rx.ptr, d_chkRx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_ry.ptr, d_chkRy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rz.ptr, d_chkRz.ptr, n * sizeof(double));
        copyDtoDAsync(d_fUsedX.ptr, d_chkFUsedX.ptr, n * sizeof(double));
        copyDtoDAsync(d_fUsedY.ptr, d_chkFUsedY.ptr, n * sizeof(double));
        copyDtoDAsync(d_fUsedZ.ptr, d_chkFUsedZ.ptr, n * sizeof(double));
        const int oneFlag = 1;
        const int zeroErr = 0;
        uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
        continue;
      }
      if (errChunk != 0) throwFromGpuErrorCode(errChunk);

      for (int m = 0; m < monitorCount; ++m)
      {
        for (std::size_t t = 0; t < nTypes; ++t)
        {
          const double sumDispSq = h_chunkMonitorTypes[static_cast<std::size_t>(m) * nTypes + t];
          msdSums[t].add(sumDispSq / static_cast<double>(countsByType[t]));
        }
        ++msdSampleCount;
      }
      break;
    }
  }

  backend->neighborListValid = false;
  std::vector<double> meanMsd(nTypes, 0.0);
  for (std::size_t t = 0; t < nTypes; ++t)
  {
    meanMsd[t] = msdSums[t].total() / static_cast<double>(msdSampleCount);
  }
  return meanMsd;
}

std::vector<FLGpuNphStepSample> runTriclinicNPHGpuResident(FLState& state, FLForceFieldEvaluator& evaluator,
                                                           std::size_t equilibrationSteps, std::size_t averagingSteps,
                                                           double temperatureK, double externalPressureAtm,
                                                           double tauThermostatFs, double tauBarostatFs, double dtFs,
                                                           std::uint64_t seed, FLBarostatMode barostatMode)
{
  const std::size_t n = state.atoms.size();
  if (n != evaluator.atomCount || averagingSteps == 0 || !(dtFs > 0.0) || !(temperatureK > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd][CUDA]: invalid arguments in runTriclinicNPHGpuResident");
  }

  auto* backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  if (backend == nullptr)
  {
    attachCudaForceFieldBackend(evaluator);
    backend = dynamic_cast<FLCudaForceFieldBackend*>(evaluator.deviceBackend.get());
  }
  const CudaDriverRuntime& rt = backend->rt;
  rt.ensureCurrentContext();

  RandomNumber nptVelRng(static_cast<std::size_t>(seed));
  RandomNumber nptCsvrRng(static_cast<std::size_t>(seed));
  initializeGaussianVelocities(state, temperatureK, nptVelRng);
  const double3 fixedPoint = state.computeUnwrappedCOM();

  std::vector<double> h_posX(n), h_posY(n), h_posZ(n);
  std::vector<int> h_imgX(n), h_imgY(n), h_imgZ(n);
  std::vector<double> h_velX(n), h_velY(n), h_velZ(n);
  int maxAbsImg = 0;
  for (std::size_t s = 0; s < n; ++s)
  {
    const FLAtomRecord& atom = state.atoms[s];
    h_posX[s] = atom.position.x;
    h_posY[s] = atom.position.y;
    h_posZ[s] = atom.position.z;
    h_imgX[s] = atom.image.x;
    h_imgY[s] = atom.image.y;
    h_imgZ[s] = atom.image.z;
    h_velX[s] = atom.velocity.x;
    h_velY[s] = atom.velocity.y;
    h_velZ[s] = atom.velocity.z;
    const double3 ru = state.unwrappedPositionBySlot(s);
    backend->h_rx[s] = ru.x;
    backend->h_ry[s] = ru.y;
    backend->h_rz[s] = ru.z;
    maxAbsImg = std::max({maxAbsImg, std::abs(atom.image.x), std::abs(atom.image.y), std::abs(atom.image.z)});
  }

  constexpr std::size_t kChunkSteps = 256;
  constexpr std::size_t kGraphBatchSteps = 32;
  const int numPostBlocks = std::max(1, (backend->nAtoms + 127) / 128);

  ScopedDeviceBuffer d_posX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_posZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_imgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_imgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_velX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_velZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_mass(rt, n * sizeof(double));
  ScopedDeviceBuffer d_eta(rt, 6 * sizeof(double));
  ScopedDeviceBuffer d_nextEta(rt, 6 * sizeof(double));
  ScopedDeviceBuffer d_nextCell(rt, 9 * sizeof(double));
  ScopedDeviceBuffer d_buildCell(rt, 9 * sizeof(double));
  ScopedDeviceBuffer d_pruneCell(rt, 9 * sizeof(double));
  ScopedDeviceBuffer d_nphKin6(rt, static_cast<std::size_t>(numPostBlocks) * 6uz * sizeof(double));
  ScopedDeviceBuffer d_nphPartials9(rt, static_cast<std::size_t>(numPostBlocks) * 9uz * sizeof(double));
  ScopedDeviceBuffer d_postMv2After(rt, static_cast<std::size_t>(numPostBlocks) * sizeof(double));
  ScopedDeviceBuffer d_stepInputs(rt, (kChunkSteps + 1) * sizeof(GPUNphStepInputHost));
  ScopedDeviceBuffer d_latchedStep(rt, sizeof(GPUNphStepInputHost));
  ScopedDeviceBuffer d_stepCursor(rt, sizeof(int));
  ScopedDeviceBuffer d_samples(rt, (kChunkSteps + 1) * sizeof(FLGpuNphStepSample));

  ScopedDeviceBuffer d_chkPosX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkPosZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkImgX(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgY(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkImgZ(rt, n * sizeof(int));
  ScopedDeviceBuffer d_chkVelX(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelY(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVelZ(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkRz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFx(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFy(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkFz(rt, n * sizeof(double));
  ScopedDeviceBuffer d_chkVirial(rt, 9 * sizeof(double));
  ScopedDeviceBuffer d_chkCell(rt, 9 * sizeof(double));
  ScopedDeviceBuffer d_chkEta(rt, 6 * sizeof(double));

  auto uploadAsync = [&](CUdeviceptr dst, const void* src, std::size_t bytes)
  { rt.check(rt.cuMemcpyHtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyHtoDAsync"); };
  auto copyDtoDAsync = [&](CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
  { rt.check(rt.cuMemcpyDtoDAsync(dst, src, bytes, backend->stream), "cuMemcpyDtoDAsync"); };

  const std::array<double, 9> initCell9 = packCellHost(state.cell);
  const std::array<double, 6> zeroEta{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  uploadAsync(backend->d_cell.ptr, initCell9.data(), sizeof(initCell9));
  uploadAsync(d_buildCell.ptr, initCell9.data(), sizeof(initCell9));
  uploadAsync(d_pruneCell.ptr, initCell9.data(), sizeof(initCell9));
  uploadAsync(d_eta.ptr, zeroEta.data(), sizeof(zeroEta));
  uploadAsync(backend->d_rx.ptr, backend->h_rx.data(), n * sizeof(double));
  uploadAsync(backend->d_ry.ptr, backend->h_ry.data(), n * sizeof(double));
  uploadAsync(backend->d_rz.ptr, backend->h_rz.data(), n * sizeof(double));
  uploadAsync(d_posX.ptr, h_posX.data(), n * sizeof(double));
  uploadAsync(d_posY.ptr, h_posY.data(), n * sizeof(double));
  uploadAsync(d_posZ.ptr, h_posZ.data(), n * sizeof(double));
  uploadAsync(d_imgX.ptr, h_imgX.data(), n * sizeof(int));
  uploadAsync(d_imgY.ptr, h_imgY.data(), n * sizeof(int));
  uploadAsync(d_imgZ.ptr, h_imgZ.data(), n * sizeof(int));
  uploadAsync(d_velX.ptr, h_velX.data(), n * sizeof(double));
  uploadAsync(d_velY.ptr, h_velY.data(), n * sizeof(double));
  uploadAsync(d_velZ.ptr, h_velZ.data(), n * sizeof(double));
  uploadAsync(d_mass.ptr, state.massesBySlot.data(), n * sizeof(double));

  auto makeConservativeBinConfig = [&](const FLCell& c) -> GridBinConfig
  {
    const FLCell shrunk(c.origin, 0.90 * c.lx, 0.90 * c.ly, 0.90 * c.lz, 0.90 * c.xy, 0.90 * c.xz, 0.90 * c.yz);
    GridBinConfig cfg = computeGridBinConfig(shrunk, backend->cutoffA, backend->skinA);
    const GridBinConfig exact = computeGridBinConfig(c, backend->cutoffA, backend->skinA);
    cfg.sxMax = std::max(cfg.sxMax, exact.sxMax);
    cfg.syMax = std::max(cfg.syMax, exact.syMax);
    cfg.szMax = std::max(cfg.szMax, exact.szMax);
    return cfg;
  };

  GridBinConfig binCfg = makeConservativeBinConfig(state.cell);
  backend->prepareBinBuffer(binCfg);

  // Step 0 force + virial evaluation
  for (;;)
  {
    const int oneFlag = 1;
    const int zeroErr = 0;
    uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
    uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
    backend->enqueuePackAtomsAndZeroScalars();
    backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
    backend->enqueueForceEvaluation(1, 1);

    int err0 = 0;
    rt.check(rt.cuMemcpyDtoHAsync(&err0, backend->d_errorCode.ptr, sizeof(int), backend->stream), "DtoH(nphErr0)");
    rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nph0)");
    if (err0 == 5)
    {
      backend->allocateNeighborTables(backend->maxNeighbors * 2);
      continue;
    }
    if (err0 != 0) throwFromGpuErrorCode(err0);
    break;
  }

  const std::size_t nu = 3 * n - 3;
  double nuReal = static_cast<double>(nu);
  double barostatMassW = ((nuReal + 3.0) * Constants::MD::boltz * temperatureK * tauBarostatFs * tauBarostatFs) / 3.0;
  double pExtKcalA3 = externalPressureAtm / Constants::MD::nktv2p;
  double dtArg = dtFs;
  double halfDtFs = 0.5 * dtFs;
  double halfDtAccel = 0.5 * dtFs * Constants::MD::ftm2v;
  double fixedX = fixedPoint.x;
  double fixedY = fixedPoint.y;
  double fixedZ = fixedPoint.z;
  double skinArg = backend->skinA;
  double pruneSkinArg = backend->pruneSkinA;
  double totalMassU = state.totalMassU;
  double boltzArg = Constants::MD::boltz;
  double mvv2eArg = Constants::MD::mvv2e;
  double csvrA = std::exp(-dtFs / tauThermostatFs);
  double csvrTargetK = 0.5 * nuReal * Constants::MD::boltz * temperatureK;
  int numBlocksArg = numPostBlocks;
  int useDualArg = backend->useDualList ? 1 : 0;
  int maxShiftBoundArg = std::max({binCfg.sxMax, binCfg.syMax, binCfg.szMax}) + 2 * maxAbsImg + 2;
  int baroModeArg = static_cast<int>(barostatMode);

  auto enqueueOneNphStep = [&]()
  {
    void* pK1[] = {&backend->nAtoms, &mvv2eArg, &d_mass.ptr, &d_velX.ptr, &d_velY.ptr, &d_velZ.ptr, &d_nphKin6.ptr};
    backend->launch1D(rt.fnNphStage1KineticReduce, numPostBlocks * 128, 128, pK1);

    void* pP1[] = {&backend->nAtoms,
                   &numBlocksArg,
                   &useDualArg,
                   &maxShiftBoundArg,
                   &baroModeArg,
                   &dtArg,
                   &halfDtFs,
                   &halfDtAccel,
                   &nuReal,
                   &barostatMassW,
                   &pExtKcalA3,
                   &fixedX,
                   &fixedY,
                   &fixedZ,
                   &skinArg,
                   &pruneSkinArg,
                   &backend->d_cell.ptr,
                   &d_eta.ptr,
                   &d_nextCell.ptr,
                   &d_nextEta.ptr,
                   &d_buildCell.ptr,
                   &d_pruneCell.ptr,
                   &backend->d_virial9.ptr,
                   &d_nphKin6.ptr,
                   &d_mass.ptr,
                   &backend->d_types.ptr,
                   &backend->d_fx.ptr,
                   &backend->d_fy.ptr,
                   &backend->d_fz.ptr,
                   &d_posX.ptr,
                   &d_posY.ptr,
                   &d_posZ.ptr,
                   &d_imgX.ptr,
                   &d_imgY.ptr,
                   &d_imgZ.ptr,
                   &d_velX.ptr,
                   &d_velY.ptr,
                   &d_velZ.ptr,
                   &backend->d_rx.ptr,
                   &backend->d_ry.ptr,
                   &backend->d_rz.ptr,
                   &backend->d_atomsPacked.ptr,
                   &backend->d_energyTerms.ptr,
                   &backend->d_buildRx.ptr,
                   &backend->d_buildRy.ptr,
                   &backend->d_buildRz.ptr,
                   &backend->d_pruneRx.ptr,
                   &backend->d_pruneRy.ptr,
                   &backend->d_pruneRz.ptr,
                   &backend->d_needsRebuild.ptr,
                   &backend->d_needsPrune.ptr};
    backend->launch1D(rt.fnNphStage1bPropagateAndWrap, numPostBlocks * 128, 128, pP1);

    void* pCommitCell[] = {&backend->d_cell.ptr, &d_eta.ptr, &d_nextCell.ptr, &d_nextEta.ptr, &backend->d_virial9.ptr};
    backend->launch1D(rt.fnNphCommitPropagatedCell, 32, 32, pCommitCell);

    backend->enqueueNeighborRebuildIfFlagged(binCfg, false);
    void* pCommitBuild[] = {&backend->d_cell.ptr, &d_buildCell.ptr, &d_pruneCell.ptr, &backend->d_needsRebuild.ptr,
                            &backend->d_needsPrune.ptr};
    backend->launch1D(rt.fnNphCommitBuildCellAndClearFlags, 1, 1, pCommitBuild);

    backend->enqueueForceEvaluation(1, 1);

    void* pS2[] = {&backend->nAtoms,   &halfDtFs,          &halfDtAccel, &nuReal,
                   &mvv2eArg,          &d_eta.ptr,         &d_mass.ptr,  &backend->d_fx.ptr,
                   &backend->d_fy.ptr, &backend->d_fz.ptr, &d_velX.ptr,  &d_velY.ptr,
                   &d_velZ.ptr,        &d_nphPartials9.ptr};
    backend->launch1D(rt.fnNphStage2HalfKickAndReduce, numPostBlocks * 128, 128, pS2);

    void* pS3[] = {&backend->nAtoms,    &numBlocksArg,     &baroModeArg,
                   &halfDtFs,           &nuReal,           &barostatMassW,
                   &pExtKcalA3,         &totalMassU,       &backend->d_cell.ptr,
                   &d_eta.ptr,          &d_nextEta.ptr,    &backend->d_virial9.ptr,
                   &d_nphPartials9.ptr, &d_mass.ptr,       &d_velX.ptr,
                   &d_velY.ptr,         &d_velZ.ptr,       &d_postMv2After.ptr,
                   &d_stepInputs.ptr,   &d_stepCursor.ptr, &d_latchedStep.ptr};
    backend->launch1D(rt.fnNphStage3Baro2AndRemoveVcm, numPostBlocks * 128, 128, pS3);

    void* pS4[] = {&backend->nAtoms,
                   &numBlocksArg,
                   &nuReal,
                   &boltzArg,
                   &mvv2eArg,
                   &csvrA,
                   &csvrTargetK,
                   &backend->d_cell.ptr,
                   &d_eta.ptr,
                   &d_nextEta.ptr,
                   &d_latchedStep.ptr,
                   &d_stepCursor.ptr,
                   &d_nphPartials9.ptr,
                   &d_postMv2After.ptr,
                   &backend->d_energyTerms.ptr,
                   &d_velX.ptr,
                   &d_velY.ptr,
                   &d_velZ.ptr,
                   &d_samples.ptr,
                   &backend->d_errorCode.ptr};
    backend->launch1D(rt.fnNphStage4CsvrAndSample, numPostBlocks * 128, 128, pS4);
  };

  const std::size_t totalNptSteps = equilibrationSteps + averagingSteps;
  ScopedCudaGraphExec nphGraph{};
  bool graphAttempted = false;
  std::vector<GPUNphStepInputHost> h_inputs(kChunkSteps);
  std::vector<FLGpuNphStepSample> h_chunkSamples(kChunkSteps);
  std::vector<FLGpuNphStepSample> outSamples;
  outSamples.reserve(averagingSteps);

  for (std::size_t chunkStart = 1; chunkStart <= totalNptSteps; chunkStart += kChunkSteps)
  {
    const std::size_t chunkCount = std::min(totalNptSteps, chunkStart + kChunkSteps - 1) - chunkStart + 1;
    const RandomNumber savedRng = nptCsvrRng;
    copyDtoDAsync(d_chkPosX.ptr, d_posX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosY.ptr, d_posY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkPosZ.ptr, d_posZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkImgX.ptr, d_imgX.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgY.ptr, d_imgY.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkImgZ.ptr, d_imgZ.ptr, n * sizeof(int));
    copyDtoDAsync(d_chkVelX.ptr, d_velX.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelY.ptr, d_velY.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVelZ.ptr, d_velZ.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRx.ptr, backend->d_rx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRy.ptr, backend->d_ry.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkRz.ptr, backend->d_rz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFx.ptr, backend->d_fx.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFy.ptr, backend->d_fy.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkFz.ptr, backend->d_fz.ptr, n * sizeof(double));
    copyDtoDAsync(d_chkVirial.ptr, backend->d_virial9.ptr, 9 * sizeof(double));
    copyDtoDAsync(d_chkCell.ptr, backend->d_cell.ptr, 9 * sizeof(double));
    copyDtoDAsync(d_chkEta.ptr, d_eta.ptr, 6 * sizeof(double));

    for (;;)
    {
      int sampleCount = 0;
      for (std::size_t offset = 0; offset < chunkCount; ++offset)
      {
        const std::size_t step = chunkStart + offset;
        GPUNphStepInputHost in{};
        in.csvrZ = nptCsvrRng.Gaussian();
        in.csvrY = sampleChiSquared(nptCsvrRng, nu - 1);
        in.sampleRecordIdx = (step > equilibrationSteps) ? sampleCount++ : -1;
        h_inputs[offset] = in;
      }

      const int zeroCur = 0;
      uploadAsync(d_stepInputs.ptr, h_inputs.data(), chunkCount * sizeof(GPUNphStepInputHost));
      uploadAsync(d_stepCursor.ptr, &zeroCur, sizeof(int));

      if (!graphAttempted && totalNptSteps >= kGraphBatchSteps)
      {
        graphAttempted = true;
        (void)nphGraph.capture(rt, backend->stream,
                               [&]()
                               {
                                 for (std::size_t s = 0; s < kGraphBatchSteps; ++s) enqueueOneNphStep();
                               });
      }

      std::size_t dispatched = 0;
      if (nphGraph.exec != nullptr)
      {
        while (dispatched + kGraphBatchSteps <= chunkCount)
        {
          rt.check(rt.cuGraphLaunch(nphGraph.exec, backend->stream), "cuGraphLaunch(nph32)");
          dispatched += kGraphBatchSteps;
        }
      }
      while (dispatched < chunkCount)
      {
        enqueueOneNphStep();
        ++dispatched;
      }

      std::array<double, 9> curCell9{};
      int errChunk = 0;
      if (sampleCount > 0)
      {
        rt.check(
            rt.cuMemcpyDtoHAsync(h_chunkSamples.data(), d_samples.ptr,
                                 static_cast<std::size_t>(sampleCount) * sizeof(FLGpuNphStepSample), backend->stream),
            "DtoH(nphSamples)");
      }
      rt.check(rt.cuMemcpyDtoHAsync(curCell9.data(), backend->d_cell.ptr, sizeof(curCell9), backend->stream),
               "DtoH(nphCell)");
      rt.check(rt.cuMemcpyDtoHAsync(&errChunk, backend->d_errorCode.ptr, sizeof(int), backend->stream),
               "DtoH(nphErrChunk)");
      rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nphChunk)");

      const FLCell curCell(double3(curCell9[0], curCell9[1], curCell9[2]), curCell9[3], curCell9[4], curCell9[5],
                           curCell9[6], curCell9[7], curCell9[8]);
      const double3 curW = curCell.perpendicularHeights();
      const double buildRad = backend->cutoffA + backend->skinA;
      const bool binInvalidated =
          (binCfg.kStencil == 2 && (2.0 * curW.x < static_cast<double>(binCfg.nxBins) * buildRad ||
                                    2.0 * curW.y < static_cast<double>(binCfg.nyBins) * buildRad ||
                                    2.0 * curW.z < static_cast<double>(binCfg.nzBins) * buildRad)) ||
          (binCfg.kStencil == 1 && (curW.x < static_cast<double>(binCfg.nxBins) * buildRad ||
                                    curW.y < static_cast<double>(binCfg.nyBins) * buildRad ||
                                    curW.z < static_cast<double>(binCfg.nzBins) * buildRad));

      if (errChunk == 5 || binInvalidated)
      {
        nphGraph.reset();
        graphAttempted = false;
        if (errChunk == 5)
        {
          backend->allocateNeighborTables(backend->maxNeighbors * 2);
        }
        if (binInvalidated)
        {
          binCfg = makeConservativeBinConfig(curCell);
          backend->prepareBinBuffer(binCfg);
          maxShiftBoundArg = std::max({binCfg.sxMax, binCfg.syMax, binCfg.szMax}) + 2 * maxAbsImg + 2;
        }
        nptCsvrRng = savedRng;
        copyDtoDAsync(d_posX.ptr, d_chkPosX.ptr, n * sizeof(double));
        copyDtoDAsync(d_posY.ptr, d_chkPosY.ptr, n * sizeof(double));
        copyDtoDAsync(d_posZ.ptr, d_chkPosZ.ptr, n * sizeof(double));
        copyDtoDAsync(d_imgX.ptr, d_chkImgX.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgY.ptr, d_chkImgY.ptr, n * sizeof(int));
        copyDtoDAsync(d_imgZ.ptr, d_chkImgZ.ptr, n * sizeof(int));
        copyDtoDAsync(d_velX.ptr, d_chkVelX.ptr, n * sizeof(double));
        copyDtoDAsync(d_velY.ptr, d_chkVelY.ptr, n * sizeof(double));
        copyDtoDAsync(d_velZ.ptr, d_chkVelZ.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rx.ptr, d_chkRx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_ry.ptr, d_chkRy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_rz.ptr, d_chkRz.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fx.ptr, d_chkFx.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fy.ptr, d_chkFy.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_fz.ptr, d_chkFz.ptr, n * sizeof(double));
        copyDtoDAsync(backend->d_virial9.ptr, d_chkVirial.ptr, 9 * sizeof(double));
        copyDtoDAsync(backend->d_cell.ptr, d_chkCell.ptr, 9 * sizeof(double));
        copyDtoDAsync(d_buildCell.ptr, d_chkCell.ptr, 9 * sizeof(double));
        copyDtoDAsync(d_pruneCell.ptr, d_chkCell.ptr, 9 * sizeof(double));
        copyDtoDAsync(d_eta.ptr, d_chkEta.ptr, 6 * sizeof(double));
        const int oneFlag = 1;
        const int zeroErr = 0;
        uploadAsync(backend->d_needsRebuild.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_needsPrune.ptr, &oneFlag, sizeof(int));
        uploadAsync(backend->d_errorCode.ptr, &zeroErr, sizeof(int));
        backend->enqueuePackAtomsAndZeroScalars();
        backend->enqueueNeighborRebuildIfFlagged(binCfg, true);
        copyDtoDAsync(backend->d_virial9.ptr, d_chkVirial.ptr, 9 * sizeof(double));
        continue;
      }
      if (errChunk != 0) throwFromGpuErrorCode(errChunk);

      outSamples.insert(outSamples.end(), h_chunkSamples.begin(), h_chunkSamples.begin() + sampleCount);
      state.cell = curCell;
      break;
    }
  }

  rt.check(rt.cuMemcpyDtoHAsync(h_posX.data(), d_posX.ptr, n * sizeof(double), backend->stream), "DtoH(nphPosX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posY.data(), d_posY.ptr, n * sizeof(double), backend->stream), "DtoH(nphPosY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_posZ.data(), d_posZ.ptr, n * sizeof(double), backend->stream), "DtoH(nphPosZ)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgX.data(), d_imgX.ptr, n * sizeof(int), backend->stream), "DtoH(nphImgX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgY.data(), d_imgY.ptr, n * sizeof(int), backend->stream), "DtoH(nphImgY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_imgZ.data(), d_imgZ.ptr, n * sizeof(int), backend->stream), "DtoH(nphImgZ)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velX.data(), d_velX.ptr, n * sizeof(double), backend->stream), "DtoH(nphVelX)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velY.data(), d_velY.ptr, n * sizeof(double), backend->stream), "DtoH(nphVelY)");
  rt.check(rt.cuMemcpyDtoHAsync(h_velZ.data(), d_velZ.ptr, n * sizeof(double), backend->stream), "DtoH(nphVelZ)");
  rt.check(rt.cuStreamSynchronize(backend->stream), "cuStreamSynchronize(nphDownload)");

  for (std::size_t s = 0; s < n; ++s)
  {
    state.atoms[s].position = double3(h_posX[s], h_posY[s], h_posZ[s]);
    state.atoms[s].image = int3(h_imgX[s], h_imgY[s], h_imgZ[s]);
    state.atoms[s].velocity = double3(h_velX[s], h_velY[s], h_velZ[s]);
  }
  backend->neighborListValid = false;
  return outSamples;
}
}  // namespace FrenkelLadd
