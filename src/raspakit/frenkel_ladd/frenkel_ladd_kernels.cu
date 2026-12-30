// FP64 CUDA kernels for RASPA3 Frenkel-Ladd flexible-framework free-energy calculations.
//
// This file is the source of the embedded PTX image in frenkel_ladd_cuda_ptx.cpp. After editing it, regenerate that
// file with:  python3 generate_cuda_ptx.py   (needs nvcc; see the script for the exact flags)
// Flags: nvcc -ptx -arch=compute_70 -O3 --fmad=false   (IEEE-754 FP64, no contraction to FMA)
//
// The host structs mirroring the ones below live in frenkel_ladd_cuda.cpp and must keep the same layout.
// Force accumulation of the bonded kernels uses atomicAdd, so the GPU summation order (and hence the last bits of
// forces and energies) differs from run to run: long trajectories are statistically, not bitwise, reproducible.

extern "C" {

struct alignas(16) GPUAtomCoordType {
  double x;
  double y;
  double z;
  int type;
  int pad;
};

struct GPUBondTerm {
  int coeffType;
  int s0;
  int s1;
  int shift1From0;
};

struct GPUBondCoeff {
  int style; // 0 = Harmonic, 1 = Morse, 2 = Quartic
  int pad;
  double k;
  double r0;
  double p3;
  double p4;
};

struct GPUAngleTerm {
  int coeffType;
  int s0;
  int s1;
  int s2;
  int shift0From1;
  int shift2From1;
};

struct GPUAngleCoeff {
  int style; // 0 = CosinePeriodic, 1 = Fourier, 2 = HarmonicTheta
  int periodicityN;
  double kOrC;
  double c0OrB;
  double c1;
  double c2;
};

struct GPUDihedralTerm {
  int coeffType;
  int s0;
  int s1;
  int s2;
  int s3;
  int shift1From0;
  int shift2From1;
  int shift3From2;
};

struct GPUDihedralCoeff {
  int style; // 0 = Harmonic, 1 = Opls
  int signD;
  int periodicityN;
  int pad;
  double p0;
  double p1;
  double p2;
  double p3;
  double p4;
};

struct GPUImproperGroup {
  int sCenter;
  int sNb[3];
  int shiftNb[3];
  int coeffType[3];
  unsigned int permPacked; // row r in [0..2]: 6 bits at (8 * r) encoding p1 | (p2 << 2) | (p3 << 4)
  int pad;
};

struct GPUFallbackImproper {
  int coeffType;
  int s0;
  int s1;
  int s2;
  int s3;
  int shift1From0;
  int shift2From0;
  int shift3From0;
};

struct GPUImproperCoeff {
  int style; // 0 = Fourier, 1 = HarmonicAngle
  int pad;
  double k;
  double c0;
  double c1;
  double c2;
};

struct GPULJPairPrecomp {
  double lj1;
  double lj2;
  double lj3;
  double lj4;
  double offset;
};

struct GPUSpecialPairTerm {
  int s0;
  int s1;
  int shift1From0;
  int pad;
  double scaleLJ;
  double scaleCoul;
};

struct GPUExcludedTarget {
  unsigned int slotB;
  int ox;
  int oy;
  int oz;
};

struct GPUStepInput {
  double lambdaVal;
  double csvrZ;
  double csvrY;
  unsigned long long stepIndex;
  int recordIdx;
  int monitorRecordIdx;
};

struct GPUStepRecord {
  double uReal;
  double uEC;
  double dEnergy;
  double lambda;
  double comX;
  double comY;
  double comZ;
  double resFx;
  double resFy;
  double resFz;
  double forceResidualNorm;
};

__device__ __forceinline__ void dToFractional(const double* cell, double x, double y, double z,
                                              double& sx, double& sy, double& sz) {
  const double dz = z - cell[2];
  sz = dz / cell[5];
  const double dy = (y - cell[1]) - sz * cell[8];
  sy = dy / cell[4];
  const double dx = (x - cell[0]) - sy * cell[6] - sz * cell[7];
  sx = dx / cell[3];
}

__device__ __forceinline__ void dRowMultiply(const double* cell, double sx, double sy, double sz,
                                             double& rx, double& ry, double& rz) {
  rx = sx * cell[3] + sy * cell[6] + sz * cell[7];
  ry = sy * cell[4] + sz * cell[8];
  rz = sz * cell[5];
}

__device__ __forceinline__ void dToCartesian(const double* cell, double sx, double sy, double sz,
                                             double& x, double& y, double& z) {
  double rx, ry, rz;
  dRowMultiply(cell, sx, sy, sz, rx, ry, rz);
  x = cell[0] + rx;
  y = cell[1] + ry;
  z = cell[2] + rz;
}

__device__ __forceinline__ int dPackShift(int sx, int sy, int sz) {
  return ((sx + 512) & 1023) | (((sy + 512) & 1023) << 10) | (((sz + 512) & 1023) << 20);
}

__device__ __forceinline__ void dUnpackShift(int packed, int& sx, int& sy, int& sz) {
  sx = (packed & 1023) - 512;
  sy = ((packed >> 10) & 1023) - 512;
  sz = ((packed >> 20) & 1023) - 512;
}

__device__ __forceinline__ void dLoadShared27Shifts(const double* cell,
                                                    double* sShiftX, double* sShiftY, double* sShiftZ) {
  if (threadIdx.x < 27) {
    const int c = (int)threadIdx.x;
    const int sx = (c / 9) - 1;
    const int sy = ((c / 3) % 3) - 1;
    const int sz = (c % 3) - 1;
    dRowMultiply(cell, (double)sx, (double)sy, (double)sz, sShiftX[c], sShiftY[c], sShiftZ[c]);
  }
}

__device__ __forceinline__ void dDecodeBondedShift(int packedShift, const double* cell,
                                                   const double* sShiftX, const double* sShiftY, const double* sShiftZ,
                                                   double& sx, double& sy, double& sz) {
  if (packedShift == 13) {
    sx = 0.0;
    sy = 0.0;
    sz = 0.0;
  } else if ((unsigned int)packedShift < 27u) {
    sx = sShiftX[packedShift];
    sy = sShiftY[packedShift];
    sz = sShiftZ[packedShift];
  } else {
    int ox, oy, oz;
    dUnpackShift(packedShift - 27, ox, oy, oz);
    dRowMultiply(cell, (double)ox, (double)oy, (double)oz, sx, sy, sz);
  }
}

__device__ __forceinline__ void dStorePackedAtom(GPUAtomCoordType* atomsPacked, int slot,
                                                 double ux, double uy, double uz, int typeId) {
  double2* p2 = reinterpret_cast<double2*>(&atomsPacked[slot]);
  p2[0] = make_double2(ux, uy);
  p2[1] = make_double2(uz, __hiloint2double(0, typeId));
}

__device__ __forceinline__ void dLoadPackedAtom(const GPUAtomCoordType* atomsPacked, int slot,
                                                double& ux, double& uy, double& uz, int& typeId) {
  const double2* p2 = reinterpret_cast<const double2*>(&atomsPacked[slot]);
  const double2 xy = __ldg(p2);
  const double2 zt = __ldg(p2 + 1);
  ux = xy.x;
  uy = xy.y;
  uz = zt.x;
  typeId = __double2loint(zt.y);
}

__device__ __forceinline__ void dLoadPackedCoordOnly(const GPUAtomCoordType* atomsPacked, int slot,
                                                     double& ux, double& uy, double& uz) {
  const double2* p2 = reinterpret_cast<const double2*>(&atomsPacked[slot]);
  const double2 xy = __ldg(p2);
  const double2 zt = __ldg(p2 + 1);
  ux = xy.x;
  uy = xy.y;
  uz = zt.x;
}

__device__ __forceinline__ bool dCosineWithGrad(double ux, double uy, double uz,
                                                double vx, double vy, double vz,
                                                double& cosAng,
                                                double& gux, double& guy, double& guz,
                                                double& gvx, double& gvy, double& gvz) {
  const double lenUSq = ux * ux + uy * uy + uz * uz;
  const double lenVSq = vx * vx + vy * vy + vz * vz;
  if (!(lenUSq > 1.0e-20) || !(lenVSq > 1.0e-20)) {
    return false;
  }
  const double invU = 1.0 / sqrt(lenUSq);
  const double invV = 1.0 / sqrt(lenVSq);
  const double ax = ux * invU, ay = uy * invU, az = uz * invU;
  const double bx = vx * invV, by = vy * invV, bz = vz * invV;
  double c = ax * bx + ay * by + az * bz;
  if (c < -1.0) c = -1.0;
  if (c > 1.0) c = 1.0;
  cosAng = c;
  gux = (bx - c * ax) * invU;
  guy = (by - c * ay) * invU;
  guz = (bz - c * az) * invU;
  gvx = (ax - c * bx) * invV;
  gvy = (ay - c * by) * invV;
  gvz = (az - c * bz) * invV;
  return true;
}

__device__ __forceinline__ void dChebyshev(double c, int n, double& tn, double& dtn) {
  if (n == 0) { tn = 1.0; dtn = 0.0; return; }
  if (n == 1) { tn = c; dtn = 1.0; return; }
  if (n == 2) { const double c2 = c * c; tn = 2.0 * c2 - 1.0; dtn = 4.0 * c; return; }
  if (n == 3) { const double c2 = c * c; tn = c * (4.0 * c2 - 3.0); dtn = 12.0 * c2 - 3.0; return; }
  if (n == 4) { const double c2 = c * c; tn = 8.0 * c2 * (c2 - 1.0) + 1.0; dtn = c * (32.0 * c2 - 16.0); return; }
  double tPrev2 = 1.0, tPrev1 = c, dPrev2 = 0.0, dPrev1 = 1.0;
  for (int k = 2; k <= n; ++k) {
    const double tk = 2.0 * c * tPrev1 - tPrev2;
    const double dk = 2.0 * tPrev1 + 2.0 * c * dPrev1 - dPrev2;
    tPrev2 = tPrev1; tPrev1 = tk;
    dPrev2 = dPrev1; dPrev1 = dk;
  }
  tn = tPrev1;
  dtn = dPrev1;
}

__device__ __forceinline__ void dCross(double ax, double ay, double az,
                                       double bx, double by, double bz,
                                       double& cx, double& cy, double& cz) {
  cx = ay * bz - az * by;
  cy = az * bx - ax * bz;
  cz = ax * by - ay * bx;
}

__device__ __forceinline__ void dAddAtomForce(double* fx, double* fy, double* fz,
                                              int slot, double dfx, double dfy, double dfz) {
  atomicAdd(&fx[slot], dfx);
  atomicAdd(&fy[slot], dfy);
  atomicAdd(&fz[slot], dfz);
}

__device__ __forceinline__ void dAccumVirialLocal(double* vLoc,
                                                  double dx, double dy, double dz,
                                                  double fox, double foy, double foz) {
  vLoc[0] -= dx * fox;
  vLoc[1] -= dx * foy;
  vLoc[2] -= dx * foz;
  vLoc[3] -= dy * fox;
  vLoc[4] -= dy * foy;
  vLoc[5] -= dy * foz;
  vLoc[6] -= dz * fox;
  vLoc[7] -= dz * foy;
  vLoc[8] -= dz * foz;
}

__device__ __forceinline__ double dWarpReduceSum(double val) {
  const unsigned int mask = 0xffffffffu;
  val += __shfl_down_sync(mask, val, 16);
  val += __shfl_down_sync(mask, val, 8);
  val += __shfl_down_sync(mask, val, 4);
  val += __shfl_down_sync(mask, val, 2);
  val += __shfl_down_sync(mask, val, 1);
  return val;
}

// Requires blockDim.x == 128 (4 warps). Returns block sum on threadIdx.x == 0.
__device__ __forceinline__ double dBlockReduceSum128ToTid0(double val, double* sWarp4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = dWarpReduceSum(val);
  __syncthreads();
  if (lane == 0) {
    sWarp4[wid] = val;
  }
  __syncthreads();
  double total = 0.0;
  if (threadIdx.x == 0) {
    total = (sWarp4[0] + sWarp4[1]) + (sWarp4[2] + sWarp4[3]);
  }
  return total;
}

// Kernel 0: Pack (rx, ry, rz, type) into 32B sector-aligned atomsPacked and clear scalar accumulators
__global__ void kPackAtomsAndZeroScalars(int nAtoms, const double* rx, const double* ry, const double* rz,
                                         const unsigned short* types, GPUAtomCoordType* atomsPacked,
                                         double* energyTerms, double* virial9) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < nAtoms) {
    dStorePackedAtom(atomsPacked, idx, rx[idx], ry[idx], rz[idx], (int)types[idx]);
  }
  if (idx < 6) {
    energyTerms[idx] = 0.0;
  }
  if (idx < 9) {
    virial9[idx] = 0.0;
  }
}

// Kernel 1: Skin check against outer build and optional inner prune coordinates (for standalone evaluate() calls)
__global__ void kCheckSkinDisplacement(int nAtoms, int useDualList,
                                       const double* rx, const double* ry, const double* rz,
                                       const double* buildRx, const double* buildRy, const double* buildRz,
                                       const double* pruneRx, const double* pruneRy, const double* pruneRz,
                                       double maxOuterDispSq, double maxPruneDispSq,
                                       int* needsRebuild, int* needsPrune) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < nAtoms) {
    const double ux = rx[idx];
    const double uy = ry[idx];
    const double uz = rz[idx];
    const double dx = ux - buildRx[idx];
    const double dy = uy - buildRy[idx];
    const double dz = uz - buildRz[idx];
    if (!(dx * dx + dy * dy + dz * dz <= maxOuterDispSq)) {
      *needsRebuild = 1;
      if (useDualList) {
        *needsPrune = 1;
      }
    } else if (useDualList) {
      const double px = ux - pruneRx[idx];
      const double py = uy - pruneRy[idx];
      const double pz = uz - pruneRz[idx];
      if (!(px * px + py * py + pz * pz <= maxPruneDispSq)) {
        *needsPrune = 1;
      }
    }
  }
}

// Kernel 2a: Clear 3D bin heads if *needsRebuild != 0
__global__ void kClearBinsIfNeeded(int totalBins, int* binHead, const int* needsRebuild) {
  if (*needsRebuild == 0) return;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < totalBins) {
    binHead[idx] = -1;
  }
}

// Kernel 2b: Wrap unwrapped coordinates into fractional [0,1)^3 and link into 3D bins if *needsRebuild != 0
__global__ void kBinAtomsIfNeeded(int nAtoms, const double* cell,
                                  const double* rx, const double* ry, const double* rz,
                                  double* buildRx, double* buildRy, double* buildRz,
                                  double* posWx, double* posWy, double* posWz,
                                  double* sWx, double* sWy, double* sWz,
                                  int* wrapIx, int* wrapIy, int* wrapIz,
                                  int nxBins, int nyBins, int nzBins, int kStencil,
                                  int* binHead, int* binNext, const int* needsRebuild) {
  if (*needsRebuild == 0) return;
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= nAtoms) return;

  const double ux = rx[slot];
  const double uy = ry[slot];
  const double uz = rz[slot];
  buildRx[slot] = ux;
  buildRy[slot] = uy;
  buildRz[slot] = uz;

  double sfx, sfy, sfz;
  dToFractional(cell, ux, uy, uz, sfx, sfy, sfz);
  int wx = (int)floor(sfx);
  int wy = (int)floor(sfy);
  int wz = (int)floor(sfz);
  double sx = sfx - (double)wx;
  double sy = sfy - (double)wy;
  double sz = sfz - (double)wz;
  if (sx >= 1.0) { sx -= 1.0; wx += 1; }
  if (sy >= 1.0) { sy -= 1.0; wy += 1; }
  if (sz >= 1.0) { sz -= 1.0; wz += 1; }

  wrapIx[slot] = wx;
  wrapIy[slot] = wy;
  wrapIz[slot] = wz;
  sWx[slot] = sx;
  sWy[slot] = sy;
  sWz[slot] = sz;

  double pwx, pwy, pwz;
  dToCartesian(cell, sx, sy, sz, pwx, pwy, pwz);
  posWx[slot] = pwx;
  posWy[slot] = pwy;
  posWz[slot] = pwz;

  if (kStencil >= 1) {
    int bx = (int)(sx * (double)nxBins);
    int by = (int)(sy * (double)nyBins);
    int bz = (int)(sz * (double)nzBins);
    if (bx < 0) bx = 0; else if (bx >= nxBins) bx = nxBins - 1;
    if (by < 0) by = 0; else if (by >= nyBins) by = nyBins - 1;
    if (bz < 0) bz = 0; else if (bz >= nzBins) bz = nzBins - 1;
    const int bIdx = (bx * nyBins + by) * nzBins + bz;
    binNext[slot] = atomicExch(&binHead[bIdx], slot);
  }
}

// Kernel 2c: Build warp-coalesced + shift-packed full neighbor list on GPU if *needsRebuild != 0
__global__ void kBuildFullNeighborsIfNeeded(
    int nAtoms, const double* cell,
    const double* posWx, const double* posWy, const double* posWz,
    const double* sWx, const double* sWy, const double* sWz,
    const int* wrapIx, const int* wrapIy, const int* wrapIz,
    int nxBins, int nyBins, int nzBins, int kStencil,
    int sxMax, int syMax, int szMax, double buildRadiusSq,
    const int* binHead, const int* binNext,
    const int* exclOffsets, const GPUExcludedTarget* exclTargets,
    int maxNeighbors, int* neighCounts, unsigned int* neighSlots, int* neighShifts,
    const int* needsRebuild, int* errorCode) {
  if (*needsRebuild == 0) return;
  const int slotI = blockIdx.x * blockDim.x + threadIdx.x;
  if (slotI >= nAtoms) return;

  const size_t nAtomsPad8 = (size_t)((nAtoms + 7) & ~7);
  const size_t rowStride4 = 4 * nAtomsPad8;
  const bool canBitPack = (nAtoms < (1 << 24));

  const double pix = posWx[slotI];
  const double piy = posWy[slotI];
  const double piz = posWz[slotI];
  const int wix = wrapIx[slotI];
  const int wiy = wrapIy[slotI];
  const int wiz = wrapIz[slotI];
  const int exStart = exclOffsets[slotI];
  const int exEnd = exclOffsets[slotI + 1];

  auto isExcluded = [&](int slotJ, int usx, int usy, int usz) -> bool {
    for (int e = exStart; e < exEnd; ++e) {
      const GPUExcludedTarget t = exclTargets[e];
      if ((int)t.slotB == slotJ && t.ox == usx && t.oy == usy && t.oz == usz) {
        return true;
      }
    }
    return false;
  };

  auto emitNeighbor = [&](int countIdx, int slotJ, int usx, int usy, int usz) {
    const size_t outIdx = (size_t)(countIdx >> 2) * rowStride4 + (size_t)(slotI * 4 + (countIdx & 3));
    if (canBitPack && usx >= -1 && usx <= 1 && usy >= -1 && usy <= 1 && usz >= -1 && usz <= 1) {
      const unsigned int sCode = (unsigned int)((usx + 1) * 9 + (usy + 1) * 3 + (usz + 1));
      neighSlots[outIdx] = (sCode << 24) | (unsigned int)slotJ;
    } else if (canBitPack) {
      neighSlots[outIdx] = (27u << 24) | (unsigned int)slotJ;
      neighShifts[outIdx] = dPackShift(usx, usy, usz);
    } else {
      neighSlots[outIdx] = (unsigned int)slotJ;
      neighShifts[outIdx] = dPackShift(usx, usy, usz);
    }
  };

  int count = 0;

  if (kStencil >= 1) {
    int bx = (int)(sWx[slotI] * (double)nxBins);
    int by = (int)(sWy[slotI] * (double)nyBins);
    int bz = (int)(sWz[slotI] * (double)nzBins);
    if (bx < 0) bx = 0; else if (bx >= nxBins) bx = nxBins - 1;
    if (by < 0) by = 0; else if (by >= nyBins) by = nyBins - 1;
    if (bz < 0) bz = 0; else if (bz >= nzBins) bz = nzBins - 1;

    for (int dz = -kStencil; dz <= kStencil; ++dz) {
      int nbz = bz + dz;
      int shiftZ = 0;
      if (nbz < 0) { nbz += nzBins; shiftZ = -1; }
      else if (nbz >= nzBins) { nbz -= nzBins; shiftZ = 1; }

      for (int dy = -kStencil; dy <= kStencil; ++dy) {
        int nby = by + dy;
        int shiftY = 0;
        if (nby < 0) { nby += nyBins; shiftY = -1; }
        else if (nby >= nyBins) { nby -= nyBins; shiftY = 1; }

        for (int dx = -kStencil; dx <= kStencil; ++dx) {
          int nbx = bx + dx;
          int shiftX = 0;
          if (nbx < 0) { nbx += nxBins; shiftX = -1; }
          else if (nbx >= nxBins) { nbx -= nxBins; shiftX = 1; }

          const int neighBin = (nbx * nyBins + nby) * nzBins + nbz;
          double svx, svy, svz;
          dRowMultiply(cell, (double)shiftX, (double)shiftY, (double)shiftZ, svx, svy, svz);

          for (int slotJ = binHead[neighBin]; slotJ != -1; slotJ = binNext[slotJ]) {
            if (slotJ == slotI && shiftX == 0 && shiftY == 0 && shiftZ == 0) continue;
            const double ddx = (posWx[slotJ] + svx) - pix;
            const double ddy = (posWy[slotJ] + svy) - piy;
            const double ddz = (posWz[slotJ] + svz) - piz;
            if (ddx * ddx + ddy * ddy + ddz * ddz < buildRadiusSq) {
              const int usx = shiftX - wrapIx[slotJ] + wix;
              const int usy = shiftY - wrapIy[slotJ] + wiy;
              const int usz = shiftZ - wrapIz[slotJ] + wiz;
              if (usx < -512 || usx > 511 || usy < -512 || usy > 511 || usz < -512 || usz > 511) {
                atomicExch(errorCode, 6);
              } else if (!isExcluded(slotJ, usx, usy, usz)) {
                if (count < maxNeighbors) {
                  emitNeighbor(count, slotJ, usx, usy, usz);
                }
                ++count;
              }
            }
          }
        }
      }
    }
  } else {
    const double six = sWx[slotI];
    const double siy = sWy[slotI];
    const double siz = sWz[slotI];
    for (int slotJ = 0; slotJ < nAtoms; ++slotJ) {
      const double pjx = posWx[slotJ];
      const double pjy = posWy[slotJ];
      const double pjz = posWz[slotJ];
      const int baseX = -(int)llround(sWx[slotJ] - six);
      const int baseY = -(int)llround(sWy[slotJ] - siy);
      const int baseZ = -(int)llround(sWz[slotJ] - siz);

      for (int ez = -szMax; ez <= szMax; ++ez) {
        const int wz = baseZ + ez;
        const double ddz = (pjz + (double)wz * cell[5]) - piz;
        const double dz2 = ddz * ddz;
        if (dz2 >= buildRadiusSq) continue;

        for (int ey = -syMax; ey <= syMax; ++ey) {
          const int wy = baseY + ey;
          const double ddy = (pjy + (double)wy * cell[4] + (double)wz * cell[8]) - piy;
          const double dyz2 = dz2 + ddy * ddy;
          if (dyz2 >= buildRadiusSq) continue;

          for (int ex = -sxMax; ex <= sxMax; ++ex) {
            const int wx = baseX + ex;
            if (slotJ == slotI && wx == 0 && wy == 0 && wz == 0) continue;
            const double ddx = (pjx + (double)wx * cell[3] + (double)wy * cell[6] + (double)wz * cell[7]) - pix;
            if (dyz2 + ddx * ddx < buildRadiusSq) {
              const int usx = wx - wrapIx[slotJ] + wix;
              const int usy = wy - wrapIy[slotJ] + wiy;
              const int usz = wz - wrapIz[slotJ] + wiz;
              if (usx < -512 || usx > 511 || usy < -512 || usy > 511 || usz < -512 || usz > 511) {
                atomicExch(errorCode, 6);
              } else if (!isExcluded(slotJ, usx, usy, usz)) {
                if (count < maxNeighbors) {
                  emitNeighbor(count, slotJ, usx, usy, usz);
                }
                ++count;
              }
            }
          }
        }
      }
    }
  }

  neighCounts[slotI] = count;
  if (count > maxNeighbors) {
    atomicExch(errorCode, 5); // neighbor capacity overflow
  }
}

// Kernel 2d: Lock-free 4-lane warp-ballot pruning from outer list (r_c + skin) into inner list (r_c + pruneSkin)
__global__ void __launch_bounds__(128) kPruneNeighborsIfNeeded(
    int nAtoms, int maxNeighbors, double innerRadiusSq, const double* cell,
    const GPUAtomCoordType* atomsPacked,
    const int* outerCounts, const unsigned int* outerSlots, const int* outerShifts,
    int* innerCounts, unsigned int* innerSlots, int* innerShifts,
    double* pruneRx, double* pruneRy, double* pruneRz,
    const int* needsRebuild, const int* needsPrune, const int* errorCode) {
  if (*needsPrune == 0 && *needsRebuild == 0) return;
  if (*errorCode != 0) return;

  __shared__ double sShiftX[27];
  __shared__ double sShiftY[27];
  __shared__ double sShiftZ[27];
  dLoadShared27Shifts(cell, sShiftX, sShiftY, sShiftZ);
  __syncthreads();

  const int globalTid = blockIdx.x * 128 + threadIdx.x;
  const int atomI = globalTid >> 2;
  const int lane = threadIdx.x & 3;
  const int groupShift = (int)(threadIdx.x & 28);
  const size_t nAtomsPad8 = (size_t)((nAtoms + 7) & ~7);
  const size_t rowStride4 = 4 * nAtomsPad8;
  const bool canBitPack = (nAtoms < (1 << 24));
  const int zeroShiftPacked = dPackShift(0, 0, 0);

  double xi = 0.0, yi = 0.0, zi = 0.0;
  int outerCnt = 0;
  if (atomI < nAtoms) {
    dLoadPackedCoordOnly(atomsPacked, atomI, xi, yi, zi);
    const int rawCnt = outerCounts[atomI];
    outerCnt = (rawCnt <= maxNeighbors) ? rawCnt : maxNeighbors;
  }

  int steps4 = (outerCnt + 3) >> 2;
  int maxSteps4 = steps4;
  maxSteps4 = max(maxSteps4, __shfl_xor_sync(0xffffffffu, maxSteps4, 4));
  maxSteps4 = max(maxSteps4, __shfl_xor_sync(0xffffffffu, maxSteps4, 8));
  maxSteps4 = max(maxSteps4, __shfl_xor_sync(0xffffffffu, maxSteps4, 16));

  int outCount = 0;
  for (int s = 0; s < maxSteps4; ++s) {
    const int k = (s << 2) + lane;
    bool keep = false;
    unsigned int entry = 0u;
    int rawShift = 0;

    if (k < outerCnt) {
      const size_t srcIdx = (size_t)s * rowStride4 + (size_t)(atomI * 4 + lane);
      entry = outerSlots[srcIdx];
      int slotJ;
      unsigned int sCode;
      if (canBitPack) {
        slotJ = (int)(entry & 0x00ffffffu);
        sCode = entry >> 24;
      } else {
        slotJ = (int)entry;
        sCode = 27u;
      }

      double xj, yj, zj;
      dLoadPackedCoordOnly(atomsPacked, slotJ, xj, yj, zj);

      double dx, dy, dz;
      if (sCode == 13u) {
        dx = xj - xi;
        dy = yj - yi;
        dz = zj - zi;
      } else if (sCode < 27u) {
        dx = (xj + sShiftX[sCode]) - xi;
        dy = (yj + sShiftY[sCode]) - yi;
        dz = (zj + sShiftZ[sCode]) - zi;
      } else {
        rawShift = outerShifts[srcIdx];
        if (rawShift == zeroShiftPacked) {
          dx = xj - xi;
          dy = yj - yi;
          dz = zj - zi;
        } else {
          int sx, sy, sz;
          dUnpackShift(rawShift, sx, sy, sz);
          double svx, svy, svz;
          dRowMultiply(cell, (double)sx, (double)sy, (double)sz, svx, svy, svz);
          dx = (xj + svx) - xi;
          dy = (yj + svy) - yi;
          dz = (zj + svz) - zi;
        }
      }

      if (dx * dx + dy * dy + dz * dz < innerRadiusSq) {
        keep = true;
      }
    }

    const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
    const unsigned int groupMask = (ballot >> groupShift) & 0xFu;
    if (keep) {
      const int localRank = __popc(groupMask & ((1u << lane) - 1u));
      const int dstK = outCount + localRank;
      const size_t dstIdx = (size_t)(dstK >> 2) * rowStride4 + (size_t)(atomI * 4 + (dstK & 3));
      innerSlots[dstIdx] = entry;
      if (!canBitPack || (entry >> 24) >= 27u) {
        innerShifts[dstIdx] = rawShift;
      }
    }
    outCount += __popc(groupMask);
  }

  if (atomI < nAtoms && lane == 0) {
    innerCounts[atomI] = outCount;
    pruneRx[atomI] = xi;
    pruneRy[atomI] = yi;
    pruneRz[atomI] = zi;
  }
}

__global__ void kClearRebuildFlags(int* needsRebuild, int* needsPrune) {
  if (*needsRebuild != 0) *needsRebuild = 0;
  if (*needsPrune != 0) *needsPrune = 0;
}

// Kernel 3: Nonbonded shifted geometric LJ (4 warp-cooperative lanes per atom i, coalesced neighbor table,
// shared-memory 27 shift vectors + LJ table, overwriteForces = 1 to avoid separate zero-force pass).
__global__ void __launch_bounds__(128) kEvalNonbondedLJWarp4(
    int nAtoms, int stride, int maxNeighbors, double rcSq, const double* cell,
    const GPUAtomCoordType* atomsPacked, const GPULJPairPrecomp* ljTable,
    const int* neighCounts, const unsigned int* neighSlots, const int* neighShifts,
    int coulStyle, double coulRcSq, double qqrd2eEff, double coulAlpha, double twoAlphaInvSqrtPi,
    double coulShiftA, double coulShiftB, double selfCoulEnergy, const double* charges,
    int computeEnergy, int computeVirial,
    double* fx, double* fy, double* fz,
    double* energyTerms, double* virial9, int* errorCode) {
  __shared__ double sWarp4[4];
  __shared__ double sShiftX[27];
  __shared__ double sShiftY[27];
  __shared__ double sShiftZ[27];
  __shared__ GPULJPairPrecomp sLJ[64];

  dLoadShared27Shifts(cell, sShiftX, sShiftY, sShiftZ);
  const bool useSharedLJ = (stride <= 8);
  if (useSharedLJ) {
    const int nLJ = stride * stride;
    for (int t = (int)threadIdx.x; t < nLJ; t += 128) {
      sLJ[t] = ljTable[t];
    }
  }
  __syncthreads();

  const int globalTid = blockIdx.x * 128 + threadIdx.x;
  const int atomI = globalTid >> 2;
  const int lane = threadIdx.x & 3;
  const size_t nAtomsPad8 = (size_t)((nAtoms + 7) & ~7);
  const size_t rowStride4 = 4 * nAtomsPad8;
  const bool canBitPack = (nAtoms < (1 << 24));
  const int zeroShiftPacked = dPackShift(0, 0, 0);
  const double maxPairRcSq = (coulStyle != 0 && coulRcSq > rcSq) ? coulRcSq : rcSq;

  double fxi = 0.0, fyi = 0.0, fzi = 0.0;
  double eHalf = 0.0;
  double eCoulHalf = 0.0;
  double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

  if (atomI < nAtoms) {
    double xi, yi, zi;
    int typeI;
    dLoadPackedAtom(atomsPacked, atomI, xi, yi, zi, typeI);
    const double qi = (coulStyle != 0) ? charges[atomI] : 0.0;
    const GPULJPairPrecomp* rowLJ = useSharedLJ ? &sLJ[typeI * stride] : &ljTable[typeI * stride];
    const int rawCnt = neighCounts[atomI];
    const int cnt = (rawCnt <= maxNeighbors) ? rawCnt : maxNeighbors;

    for (int k = lane; k < cnt; k += 4) {
      const size_t idx = (size_t)(k >> 2) * rowStride4 + (size_t)(atomI * 4 + lane);
      const unsigned int entry = neighSlots[idx];
      int slotJ;
      unsigned int sCode;
      if (canBitPack) {
        slotJ = (int)(entry & 0x00ffffffu);
        sCode = entry >> 24;
      } else {
        slotJ = (int)entry;
        sCode = 27u;
      }

      double xj, yj, zj;
      int typeJ;
      dLoadPackedAtom(atomsPacked, slotJ, xj, yj, zj, typeJ);

      double dx, dy, dz;
      if (sCode == 13u) {
        dx = xj - xi;
        dy = yj - yi;
        dz = zj - zi;
      } else if (sCode < 27u) {
        dx = (xj + sShiftX[sCode]) - xi;
        dy = (yj + sShiftY[sCode]) - yi;
        dz = (zj + sShiftZ[sCode]) - zi;
      } else {
        const int packed = neighShifts[idx];
        if (packed == zeroShiftPacked) {
          dx = xj - xi;
          dy = yj - yi;
          dz = zj - zi;
        } else {
          int sx, sy, sz;
          dUnpackShift(packed, sx, sy, sz);
          double svx, svy, svz;
          dRowMultiply(cell, (double)sx, (double)sy, (double)sz, svx, svy, svz);
          dx = (xj + svx) - xi;
          dy = (yj + svy) - yi;
          dz = (zj + svz) - zi;
        }
      }

      const double rSq = dx * dx + dy * dy + dz * dz;
      if (rSq < maxPairRcSq) {
        if (!(rSq > 1.0e-16)) {
          atomicExch(errorCode, 3);
        } else {
          const double r2inv = 1.0 / rSq;
          double fpair = 0.0;
          if (rSq < rcSq) {
            const GPULJPairPrecomp p = rowLJ[typeJ];
            if (p.lj3 != 0.0) {
              const double r6inv = r2inv * r2inv * r2inv;
              if (computeEnergy) {
                const double pairE = r6inv * (p.lj3 * r6inv - p.lj4) - p.offset;
                eHalf += 0.5 * pairE;
              }
              fpair += r2inv * r6inv * (p.lj1 * r6inv - p.lj2);
            }
          }
          if (coulStyle != 0 && rSq < coulRcSq) {
            const double qq = qi * charges[slotJ];
            if (qq != 0.0) {
              const double r = sqrt(rSq);
              const double rinv = 1.0 / r;
              const double cqq = qqrd2eEff * qq;
              if (coulStyle == 1) {
                if (computeEnergy) {
                  eCoulHalf += 0.5 * cqq * (rinv - coulShiftB);
                }
                fpair += cqq * rinv * r2inv;
              } else {
                const double ar = coulAlpha * r;
                const double erfcVal = erfc(ar);
                const double expVal = exp(-ar * ar);
                if (computeEnergy) {
                  eCoulHalf += 0.5 * cqq * (erfcVal * rinv - coulShiftB + coulShiftA * r);
                }
                const double fScalar = cqq * (erfcVal * r2inv + twoAlphaInvSqrtPi * expVal * rinv - coulShiftA);
                fpair += fScalar * rinv;
              }
            }
          }
          if (fpair != 0.0) {
            const double gx = fpair * dx;
            const double gy = fpair * dy;
            const double gz = fpair * dz;
            if (slotJ != atomI) {
              fxi -= gx;
              fyi -= gy;
              fzi -= gz;
            }
            if (computeVirial) {
              vxx += 0.5 * dx * gx;
              vyy += 0.5 * dy * gy;
              vzz += 0.5 * dz * gz;
              vxy += 0.5 * dx * gy;
              vxz += 0.5 * dx * gz;
              vyz += 0.5 * dy * gz;
            }
          }
        }
      }
    }
  }

  // Reduce force across the 4 lanes owning atomI. Executed unconditionally across all 32 warp lanes for partial-warp
  // safety when nAtoms % 8 != 0. Nonbonded runs FIRST and overwrites fx/fy/fz directly, eliminating kZeroAccumulators.
  const unsigned int mask = 0xffffffffu;
  fxi += __shfl_down_sync(mask, fxi, 2);
  fyi += __shfl_down_sync(mask, fyi, 2);
  fzi += __shfl_down_sync(mask, fzi, 2);
  fxi += __shfl_down_sync(mask, fxi, 1);
  fyi += __shfl_down_sync(mask, fyi, 1);
  fzi += __shfl_down_sync(mask, fzi, 1);
  if (atomI < nAtoms && lane == 0) {
    fx[atomI] = fxi;
    fy[atomI] = fyi;
    fz[atomI] = fzi;
  }

  if (computeEnergy) {
    const double eBlk = dBlockReduceSum128ToTid0(eHalf, sWarp4);
    if (threadIdx.x == 0 && eBlk != 0.0) {
      atomicAdd(&energyTerms[4], eBlk);
    }
    if (coulStyle != 0) {
      const double ecBlk = dBlockReduceSum128ToTid0(eCoulHalf, sWarp4);
      if (threadIdx.x == 0) {
        const double addSelf = (blockIdx.x == 0) ? selfCoulEnergy : 0.0;
        const double totC = ecBlk + addSelf;
        if (totC != 0.0) {
          atomicAdd(&energyTerms[5], totC);
        }
      }
    }
  }
  if (computeVirial) {
    const double bxx = dBlockReduceSum128ToTid0(vxx, sWarp4);
    if (threadIdx.x == 0 && bxx != 0.0) atomicAdd(&virial9[0], bxx);
    const double byy = dBlockReduceSum128ToTid0(vyy, sWarp4);
    if (threadIdx.x == 0 && byy != 0.0) atomicAdd(&virial9[4], byy);
    const double bzz = dBlockReduceSum128ToTid0(vzz, sWarp4);
    if (threadIdx.x == 0 && bzz != 0.0) atomicAdd(&virial9[8], bzz);
    const double bxy = dBlockReduceSum128ToTid0(vxy, sWarp4);
    if (threadIdx.x == 0 && bxy != 0.0) { atomicAdd(&virial9[1], bxy); atomicAdd(&virial9[3], bxy); }
    const double bxz = dBlockReduceSum128ToTid0(vxz, sWarp4);
    if (threadIdx.x == 0 && bxz != 0.0) { atomicAdd(&virial9[2], bxz); atomicAdd(&virial9[6], bxz); }
    const double byz = dBlockReduceSum128ToTid0(vyz, sWarp4);
    if (threadIdx.x == 0 && byz != 0.0) { atomicAdd(&virial9[5], byz); atomicAdd(&virial9[7], byz); }
  }
}

// Kernel 4: Unified block-specialized bonded kernel (Bonds + Angles + Dihedrals + Fused 3-Axis ImproperGroups +
// FallbackImpropers) in a single high-occupancy launch across all SMs.
__global__ void __launch_bounds__(128) kEvalAllBonded(
    int nBonds, int bEndBonds, const GPUBondTerm* bonds, const GPUBondCoeff* bondCoeffs,
    int nAngles, int bEndAngles, const GPUAngleTerm* angles, const GPUAngleCoeff* angleCoeffs,
    int nDihedrals, int bEndDiheds, const GPUDihedralTerm* dihedrals, const GPUDihedralCoeff* dihedralCoeffs,
    int nImpGroups, int bEndImpGroups, const GPUImproperGroup* impGroups,
    int nFallbackImp, int bEndFallbackImp, const GPUFallbackImproper* fallbackImpropers,
    const GPUImproperCoeff* improperCoeffs,
    int nSpecialPairs, const GPUSpecialPairTerm* specialPairs,
    int ljStride, double ljRcSq, const unsigned short* types, const GPULJPairPrecomp* ljTable,
    int coulStyle, double coulRcSq, double qqrd2eEff, double coulAlpha, double twoAlphaInvSqrtPi,
    double coulShiftA, double coulShiftB, const double* charges,
    const double* cell, const double* rx, const double* ry, const double* rz,
    int computeEnergy, int computeVirial,
    double* fx, double* fy, double* fz,
    double* energyTerms, double* virial9, int* errorCode) {
  __shared__ double sWarp4[4];
  __shared__ double sShiftX[27];
  __shared__ double sShiftY[27];
  __shared__ double sShiftZ[27];
  dLoadShared27Shifts(cell, sShiftX, sShiftY, sShiftZ);
  __syncthreads();

  const int bIdx = (int)blockIdx.x;
  double eLocal = 0.0;
  double eCoulSpecialLocal = 0.0;
  double vLoc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  int energySlot = 0;

  if (bIdx < bEndBonds) {
    energySlot = 0;
    const int idx = bIdx * 128 + (int)threadIdx.x;
    if (idx < nBonds) {
      const GPUBondTerm term = bonds[idx];
      const GPUBondCoeff coeff = bondCoeffs[term.coeffType];
      double sx, sy, sz;
      dDecodeBondedShift(term.shift1From0, cell, sShiftX, sShiftY, sShiftZ, sx, sy, sz);
      const double ux = (rx[term.s1] - rx[term.s0]) + sx;
      const double uy = (ry[term.s1] - ry[term.s0]) + sy;
      const double uz = (rz[term.s1] - rz[term.s0]) + sz;
      const double rSq = ux * ux + uy * uy + uz * uz;
      if (!(rSq > 1.0e-24)) {
        atomicExch(errorCode, 1);
      } else {
        const double r = sqrt(rSq);
        const double diff = r - coeff.r0;
        double dUdr = 0.0;
        if (coeff.style == 0) {
          if (computeEnergy) {
            eLocal = coeff.k * diff * diff;
          }
          dUdr = 2.0 * coeff.k * diff;
        } else if (coeff.style == 1) {
          const double ex = exp(-coeff.p3 * diff);
          const double oneMinusEx = 1.0 - ex;
          if (computeEnergy) {
            eLocal = coeff.k * oneMinusEx * oneMinusEx;
          }
          dUdr = 2.0 * coeff.k * coeff.p3 * ex * oneMinusEx;
        } else {
          if (computeEnergy) {
            eLocal = diff * diff * (coeff.k + diff * (coeff.p3 + coeff.p4 * diff));
          }
          dUdr = diff * (2.0 * coeff.k + diff * (3.0 * coeff.p3 + 4.0 * coeff.p4 * diff));
        }
        const double fac = dUdr / r;
        const double gx = fac * ux, gy = fac * uy, gz = fac * uz;
        dAddAtomForce(fx, fy, fz, term.s0, gx, gy, gz);
        dAddAtomForce(fx, fy, fz, term.s1, -gx, -gy, -gz);
        if (computeVirial) {
          dAccumVirialLocal(vLoc, ux, uy, uz, gx, gy, gz);
        }
      }
    }
  } else if (bIdx < bEndAngles) {
    energySlot = 1;
    const int idx = (bIdx - bEndBonds) * 128 + (int)threadIdx.x;
    if (idx < nAngles) {
      const GPUAngleTerm term = angles[idx];
      const GPUAngleCoeff coeff = angleCoeffs[term.coeffType];
      double s0x, s0y, s0z, s2x, s2y, s2z;
      dDecodeBondedShift(term.shift0From1, cell, sShiftX, sShiftY, sShiftZ, s0x, s0y, s0z);
      dDecodeBondedShift(term.shift2From1, cell, sShiftX, sShiftY, sShiftZ, s2x, s2y, s2z);

      const double jx = rx[term.s1], jy = ry[term.s1], jz = rz[term.s1];
      const double ux = (rx[term.s0] - jx) + s0x;
      const double uy = (ry[term.s0] - jy) + s0y;
      const double uz = (rz[term.s0] - jz) + s0z;
      const double vx = (rx[term.s2] - jx) + s2x;
      const double vy = (ry[term.s2] - jy) + s2y;
      const double vz = (rz[term.s2] - jz) + s2z;

      double cosAng, gux, guy, guz, gvx, gvy, gvz;
      if (!dCosineWithGrad(ux, uy, uz, vx, vy, vz, cosAng, gux, guy, guz, gvx, gvy, gvz)) {
        atomicExch(errorCode, 2);
      } else {
        double dEdCos = 0.0;
        if (coeff.style == 1) {
          if (computeEnergy) {
            eLocal = coeff.kOrC * (coeff.c0OrB + coeff.c1 * cosAng + coeff.c2 * (2.0 * cosAng * cosAng - 1.0));
          }
          dEdCos = coeff.kOrC * (coeff.c1 + 4.0 * coeff.c2 * cosAng);
        } else if (coeff.style == 2) {
          const double theta = acos(cosAng);
          const double dTheta = theta - coeff.c0OrB;
          if (computeEnergy) {
            eLocal = coeff.kOrC * dTheta * dTheta;
          }
          const double rem = 1.0 - cosAng * cosAng;
          const double sinTheta = sqrt(rem > 0.0 ? rem : 0.0);
          if (sinTheta > 1.0e-12) {
            dEdCos = -(2.0 * coeff.kOrC * dTheta) / sinTheta;
          } else if (cosAng < -0.5 && fabs(coeff.c0OrB - 3.14159265358979323846) < 1.0e-12) {
            dEdCos = 2.0 * coeff.kOrC;
          } else if (cosAng > 0.5 && fabs(coeff.c0OrB) < 1.0e-12) {
            dEdCos = -2.0 * coeff.kOrC;
          } else {
            dEdCos = -(2.0 * coeff.kOrC * dTheta) / 1.0e-12;
          }
        } else {
          double tn, dtn;
          dChebyshev(cosAng, coeff.periodicityN, tn, dtn);
          const double parity = (coeff.periodicityN % 2 == 0) ? 1.0 : -1.0;
          const double invN2 = 1.0 / (double)(coeff.periodicityN * coeff.periodicityN);
          if (computeEnergy) {
            eLocal = 2.0 * coeff.kOrC * invN2 * (1.0 - coeff.c0OrB * parity * tn);
          }
          dEdCos = -2.0 * coeff.kOrC * invN2 * coeff.c0OrB * parity * dtn;
        }
        const double fux = dEdCos * gux, fuy = dEdCos * guy, fuz = dEdCos * guz;
        const double fvx = dEdCos * gvx, fvy = dEdCos * gvy, fvz = dEdCos * gvz;
        dAddAtomForce(fx, fy, fz, term.s0, -fux, -fuy, -fuz);
        dAddAtomForce(fx, fy, fz, term.s1, fux + fvx, fuy + fvy, fuz + fvz);
        dAddAtomForce(fx, fy, fz, term.s2, -fvx, -fvy, -fvz);
        if (computeVirial) {
          dAccumVirialLocal(vLoc, ux, uy, uz, fux, fuy, fuz);
          dAccumVirialLocal(vLoc, vx, vy, vz, fvx, fvy, fvz);
        }
      }
    }
  } else if (bIdx < bEndDiheds) {
    energySlot = 2;
    const int idx = (bIdx - bEndAngles) * 128 + (int)threadIdx.x;
    if (idx < nDihedrals) {
      const GPUDihedralTerm term = dihedrals[idx];
      const GPUDihedralCoeff coeff = dihedralCoeffs[term.coeffType];
      double s01x, s01y, s01z, s12x, s12y, s12z, s23x, s23y, s23z;
      dDecodeBondedShift(term.shift1From0, cell, sShiftX, sShiftY, sShiftZ, s01x, s01y, s01z);
      dDecodeBondedShift(term.shift2From1, cell, sShiftX, sShiftY, sShiftZ, s12x, s12y, s12z);
      dDecodeBondedShift(term.shift3From2, cell, sShiftX, sShiftY, sShiftZ, s23x, s23y, s23z);

      const double jx = rx[term.s1], jy = ry[term.s1], jz = rz[term.s1];
      const double kx = rx[term.s2], ky = ry[term.s2], kz = rz[term.s2];
      const double ux = (jx - rx[term.s0]) + s01x;
      const double uy = (jy - ry[term.s0]) + s01y;
      const double uz = (jz - rz[term.s0]) + s01z;
      const double vx = (kx - jx) + s12x;
      const double vy = (ky - jy) + s12y;
      const double vz = (kz - jz) + s12z;
      const double wx = (rx[term.s3] - kx) + s23x;
      const double wy = (ry[term.s3] - ky) + s23y;
      const double wz = (rz[term.s3] - kz) + s23z;

      double uvx, uvy, uvz, vwx, vwy, vwz;
      dCross(ux, uy, uz, vx, vy, vz, uvx, uvy, uvz);
      dCross(vx, vy, vz, wx, wy, wz, vwx, vwy, vwz);

      double cosAng, gux, guy, guz, gvx, gvy, gvz;
      if (!dCosineWithGrad(uvx, uvy, uvz, vwx, vwy, vwz, cosAng, gux, guy, guz, gvx, gvy, gvz)) {
        atomicExch(errorCode, 2);
      } else {
        double factor = 0.0;
        if (coeff.style == 1) {
          if (computeEnergy) {
            eLocal = coeff.p0 + cosAng * (coeff.p1 + cosAng * (coeff.p2 + cosAng * (coeff.p3 + cosAng * coeff.p4)));
          }
          factor = coeff.p1 + cosAng * (2.0 * coeff.p2 + cosAng * (3.0 * coeff.p3 + 4.0 * coeff.p4 * cosAng));
        } else {
          double tn, dtn;
          dChebyshev(cosAng, coeff.periodicityN, tn, dtn);
          if (computeEnergy) {
            eLocal = coeff.p0 + coeff.p1 * tn;
          }
          factor = coeff.p1 * dtn;
        }
        const double g1x = factor * gux, g1y = factor * guy, g1z = factor * guz;
        const double g2x = factor * gvx, g2y = factor * gvy, g2z = factor * gvz;

        double e0x, e0y, e0z, c1x, c1y, c1z, c2x, c2y, c2z, e2x, e2y, e2z;
        dCross(vx, vy, vz, g1x, g1y, g1z, e0x, e0y, e0z);
        dCross(g1x, g1y, g1z, ux, uy, uz, c1x, c1y, c1z);
        dCross(wx, wy, wz, g2x, g2y, g2z, c2x, c2y, c2z);
        dCross(g2x, g2y, g2z, vx, vy, vz, e2x, e2y, e2z);

        const double e1x = c1x + c2x, e1y = c1y + c2y, e1z = c1z + c2z;
        dAddAtomForce(fx, fy, fz, term.s0, e0x, e0y, e0z);
        dAddAtomForce(fx, fy, fz, term.s1, -e0x + e1x, -e0y + e1y, -e0z + e1z);
        dAddAtomForce(fx, fy, fz, term.s2, -e1x + e2x, -e1y + e2y, -e1z + e2z);
        dAddAtomForce(fx, fy, fz, term.s3, -e2x, -e2y, -e2z);
        if (computeVirial) {
          dAccumVirialLocal(vLoc, ux, uy, uz, e0x, e0y, e0z);
          dAccumVirialLocal(vLoc, vx, vy, vz, e1x, e1y, e1z);
          dAccumVirialLocal(vLoc, wx, wy, wz, e2x, e2y, e2z);
        }
      }
    }
  } else if (bIdx < bEndImpGroups) {
    energySlot = 3;
    const int idx = (bIdx - bEndDiheds) * 128 + (int)threadIdx.x;
    if (idx < nImpGroups) {
      const GPUImproperGroup grp = impGroups[idx];
      const double cx = rx[grp.sCenter];
      const double cy = ry[grp.sCenter];
      const double cz = rz[grp.sCenter];

      double vx[3], vy[3], vz[3];
      double hx[3], hy[3], hz[3];
      double invLen[3];
      bool ok = true;
      #pragma unroll
      for (int m = 0; m < 3; ++m) {
        double sx, sy, sz;
        dDecodeBondedShift(grp.shiftNb[m], cell, sShiftX, sShiftY, sShiftZ, sx, sy, sz);
        const int nb = grp.sNb[m];
        vx[m] = (rx[nb] - cx) + sx;
        vy[m] = (ry[nb] - cy) + sy;
        vz[m] = (rz[nb] - cz) + sz;
        const double lSq = vx[m] * vx[m] + vy[m] * vy[m] + vz[m] * vz[m];
        if (!(lSq > 1.0e-20)) {
          ok = false;
        } else {
          const double inv = 1.0 / sqrt(lSq);
          invLen[m] = inv;
          hx[m] = vx[m] * inv;
          hy[m] = vy[m] * inv;
          hz[m] = vz[m] * inv;
        }
      }

      if (!ok) {
        atomicExch(errorCode, 2);
      } else {
        double fEx[3] = {0.0, 0.0, 0.0};
        double fEy[3] = {0.0, 0.0, 0.0};
        double fEz[3] = {0.0, 0.0, 0.0};

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
          const unsigned int bits = (grp.permPacked >> (8 * r)) & 0x3fu;
          const int i1 = (int)(bits & 3u);
          const int i2 = (int)((bits >> 2) & 3u);
          const int i3 = (int)((bits >> 4) & 3u);
          const GPUImproperCoeff coeff = improperCoeffs[grp.coeffType[r]];

          double nx, ny, nz;
          dCross(vx[i1], vy[i1], vz[i1], vx[i2], vy[i2], vz[i2], nx, ny, nz);
          const double nSq = nx * nx + ny * ny + nz * nz;
          if (!(nSq > 1.0e-20)) {
            atomicExch(errorCode, 2);
            ok = false;
            break;
          }
          const double invN = 1.0 / sqrt(nSq);
          const double nhx = nx * invN, nhy = ny * invN, nhz = nz * invN;
          double c = nhx * hx[i3] + nhy * hy[i3] + nhz * hz[i3];
          if (c < -1.0) c = -1.0;
          if (c > 1.0) c = 1.0;

          const double gnx = (hx[i3] - c * nhx) * invN;
          const double gny = (hy[i3] - c * nhy) * invN;
          const double gnz = (hz[i3] - c * nhz) * invN;
          const double gwx = (nhx - c * hx[i3]) * invLen[i3];
          const double gwy = (nhy - c * hy[i3]) * invLen[i3];
          const double gwz = (nhz - c * hz[i3]) * invLen[i3];

          const double rem = 1.0 - c * c;
          const double sAbs = sqrt(rem > 0.0 ? rem : 0.0);
          if (coeff.style == 1) {
            const double chi = asin(c);
            const double dChi = chi - coeff.c0;
            if (computeEnergy) {
              eLocal += coeff.k * dChi * dChi;
            }
            const double denom = (sAbs > 1.0e-12) ? sAbs : 1.0e-12;
            const double g = (2.0 * coeff.k * dChi) / denom;
            double c1x, c1y, c1z, c2x, c2y, c2z;
            dCross(vx[i2], vy[i2], vz[i2], gnx, gny, gnz, c1x, c1y, c1z);
            dCross(gnx, gny, gnz, vx[i1], vy[i1], vz[i1], c2x, c2y, c2z);
            fEx[i1] += g * c1x; fEy[i1] += g * c1y; fEz[i1] += g * c1z;
            fEx[i2] += g * c2x; fEy[i2] += g * c2y; fEz[i2] += g * c2z;
            fEx[i3] += g * gwx; fEy[i3] += g * gwy; fEz[i3] += g * gwz;
          } else {
            const double dotW = vx[i3] * (hx[i1] + hx[i2]) + vy[i3] * (hy[i1] + hy[i2]) + vz[i3] * (hz[i1] + hz[i2]);
            const double signS = (dotW > 0.0) ? -1.0 : 1.0;
            const double s = signS * sAbs;
            if (computeEnergy) {
              eLocal += coeff.k * (coeff.c0 + coeff.c1 * s + coeff.c2 * (2.0 * s * s - 1.0));
            }
            if (sAbs > 1.0e-12) {
              const double g = -coeff.k * (coeff.c1 + 4.0 * coeff.c2 * s) * (c / s);
              double c1x, c1y, c1z, c2x, c2y, c2z;
              dCross(vx[i2], vy[i2], vz[i2], gnx, gny, gnz, c1x, c1y, c1z);
              dCross(gnx, gny, gnz, vx[i1], vy[i1], vz[i1], c2x, c2y, c2z);
              fEx[i1] += g * c1x; fEy[i1] += g * c1y; fEz[i1] += g * c1z;
              fEx[i2] += g * c2x; fEy[i2] += g * c2y; fEz[i2] += g * c2z;
              fEx[i3] += g * gwx; fEy[i3] += g * gwy; fEz[i3] += g * gwz;
            }
          }
        }

        if (ok) {
          dAddAtomForce(fx, fy, fz, grp.sCenter,
                        fEx[0] + fEx[1] + fEx[2], fEy[0] + fEy[1] + fEy[2], fEz[0] + fEz[1] + fEz[2]);
          #pragma unroll
          for (int m = 0; m < 3; ++m) {
            dAddAtomForce(fx, fy, fz, grp.sNb[m], -fEx[m], -fEy[m], -fEz[m]);
            if (computeVirial) {
              dAccumVirialLocal(vLoc, vx[m], vy[m], vz[m], fEx[m], fEy[m], fEz[m]);
            }
          }
        }
      }
    }
  } else if (bIdx < bEndFallbackImp) {
    energySlot = 3;
    const int idx = (bIdx - bEndImpGroups) * 128 + (int)threadIdx.x;
    if (idx < nFallbackImp) {
      const GPUFallbackImproper term = fallbackImpropers[idx];
      const GPUImproperCoeff coeff = improperCoeffs[term.coeffType];
      double s1x, s1y, s1z, s2x, s2y, s2z, s3x, s3y, s3z;
      dDecodeBondedShift(term.shift1From0, cell, sShiftX, sShiftY, sShiftZ, s1x, s1y, s1z);
      dDecodeBondedShift(term.shift2From0, cell, sShiftX, sShiftY, sShiftZ, s2x, s2y, s2z);
      dDecodeBondedShift(term.shift3From0, cell, sShiftX, sShiftY, sShiftZ, s3x, s3y, s3z);

      const double pIx = rx[term.s0], pIy = ry[term.s0], pIz = rz[term.s0];
      const double ux = (rx[term.s1] - pIx) + s1x;
      const double uy = (ry[term.s1] - pIy) + s1y;
      const double uz = (rz[term.s1] - pIz) + s1z;
      const double vx = (rx[term.s2] - pIx) + s2x;
      const double vy = (ry[term.s2] - pIy) + s2y;
      const double vz = (rz[term.s2] - pIz) + s2z;
      const double wx = (rx[term.s3] - pIx) + s3x;
      const double wy = (ry[term.s3] - pIy) + s3y;
      const double wz = (rz[term.s3] - pIz) + s3z;

      double uvx, uvy, uvz;
      dCross(ux, uy, uz, vx, vy, vz, uvx, uvy, uvz);

      double cosAng, gux, guy, guz, gvx, gvy, gvz;
      if (!dCosineWithGrad(uvx, uvy, uvz, wx, wy, wz, cosAng, gux, guy, guz, gvx, gvy, gvz)) {
        atomicExch(errorCode, 2);
      } else {
        const double rem = 1.0 - cosAng * cosAng;
        const double sAbs = sqrt(rem > 0.0 ? rem : 0.0);
        if (coeff.style == 1) {
          const double chi = asin(cosAng);
          const double dChi = chi - coeff.c0;
          if (computeEnergy) {
            eLocal = coeff.k * dChi * dChi;
          }
          const double denom = (sAbs > 1.0e-12) ? sAbs : 1.0e-12;
          const double g = (2.0 * coeff.k * dChi) / denom;
          double c1x, c1y, c1z, c2x, c2y, c2z;
          dCross(vx, vy, vz, gux, guy, guz, c1x, c1y, c1z);
          dCross(gux, guy, guz, ux, uy, uz, c2x, c2y, c2z);
          const double f1x = g * c1x, f1y = g * c1y, f1z = g * c1z;
          const double f2x = g * c2x, f2y = g * c2y, f2z = g * c2z;
          const double f3x = g * gvx, f3y = g * gvy, f3z = g * gvz;
          dAddAtomForce(fx, fy, fz, term.s0, f1x + f2x + f3x, f1y + f2y + f3y, f1z + f2z + f3z);
          dAddAtomForce(fx, fy, fz, term.s1, -f1x, -f1y, -f1z);
          dAddAtomForce(fx, fy, fz, term.s2, -f2x, -f2y, -f2z);
          dAddAtomForce(fx, fy, fz, term.s3, -f3x, -f3y, -f3z);
          if (computeVirial) {
            dAccumVirialLocal(vLoc, ux, uy, uz, f1x, f1y, f1z);
            dAccumVirialLocal(vLoc, vx, vy, vz, f2x, f2y, f2z);
            dAccumVirialLocal(vLoc, wx, wy, wz, f3x, f3y, f3z);
          }
        } else {
          const double invULen = 1.0 / sqrt(ux * ux + uy * uy + uz * uz);
          const double invVLen = 1.0 / sqrt(vx * vx + vy * vy + vz * vz);
          const double dotW = wx * (ux * invULen + vx * invVLen) +
                              wy * (uy * invULen + vy * invVLen) +
                              wz * (uz * invULen + vz * invVLen);
          const double signS = (dotW > 0.0) ? -1.0 : 1.0;
          const double s = signS * sAbs;
          if (computeEnergy) {
            eLocal = coeff.k * (coeff.c0 + coeff.c1 * s + coeff.c2 * (2.0 * s * s - 1.0));
          }

          if (sAbs > 1.0e-12) {
            const double g = -coeff.k * (coeff.c1 + 4.0 * coeff.c2 * s) * (cosAng / s);
            double c1x, c1y, c1z, c2x, c2y, c2z;
            dCross(vx, vy, vz, gux, guy, guz, c1x, c1y, c1z);
            dCross(gux, guy, guz, ux, uy, uz, c2x, c2y, c2z);
            const double f1x = g * c1x, f1y = g * c1y, f1z = g * c1z;
            const double f2x = g * c2x, f2y = g * c2y, f2z = g * c2z;
            const double f3x = g * gvx, f3y = g * gvy, f3z = g * gvz;
            dAddAtomForce(fx, fy, fz, term.s0, f1x + f2x + f3x, f1y + f2y + f3y, f1z + f2z + f3z);
            dAddAtomForce(fx, fy, fz, term.s1, -f1x, -f1y, -f1z);
            dAddAtomForce(fx, fy, fz, term.s2, -f2x, -f2y, -f2z);
            dAddAtomForce(fx, fy, fz, term.s3, -f3x, -f3y, -f3z);
            if (computeVirial) {
              dAccumVirialLocal(vLoc, ux, uy, uz, f1x, f1y, f1z);
              dAccumVirialLocal(vLoc, vx, vy, vz, f2x, f2y, f2z);
              dAccumVirialLocal(vLoc, wx, wy, wz, f3x, f3y, f3z);
            }
          }
        }
      }
    }
  } else {
    energySlot = 4;
    const int idx = (bIdx - bEndFallbackImp) * 128 + (int)threadIdx.x;
    if (idx < nSpecialPairs) {
      const GPUSpecialPairTerm sp = specialPairs[idx];
      double sx, sy, sz;
      dDecodeBondedShift(sp.shift1From0, cell, sShiftX, sShiftY, sShiftZ, sx, sy, sz);
      const double dx = (rx[sp.s1] - rx[sp.s0]) + sx;
      const double dy = (ry[sp.s1] - ry[sp.s0]) + sy;
      const double dz = (rz[sp.s1] - rz[sp.s0]) + sz;
      const double rSq = dx * dx + dy * dy + dz * dz;
      if (!(rSq > 1.0e-16)) {
        atomicExch(errorCode, 3);
      } else {
        const double r2inv = 1.0 / rSq;
        double fpair = 0.0;
        if (sp.scaleLJ != 0.0 && rSq < ljRcSq) {
          const GPULJPairPrecomp p = ljTable[(int)types[sp.s0] * ljStride + (int)types[sp.s1]];
          if (p.lj3 != 0.0) {
            const double r6inv = r2inv * r2inv * r2inv;
            if (computeEnergy) {
              eLocal = sp.scaleLJ * (r6inv * (p.lj3 * r6inv - p.lj4) - p.offset);
            }
            fpair += sp.scaleLJ * r2inv * r6inv * (p.lj1 * r6inv - p.lj2);
          }
        }
        if (coulStyle != 0 && rSq < coulRcSq) {
          const double qq = charges[sp.s0] * charges[sp.s1];
          if (qq != 0.0) {
            const double r = sqrt(rSq);
            const double rinv = 1.0 / r;
            const double cqq = qqrd2eEff * qq;
            if (coulStyle == 1) {
              if (sp.scaleCoul != 0.0) {
                if (computeEnergy) {
                  eCoulSpecialLocal = sp.scaleCoul * cqq * (rinv - coulShiftB);
                }
                fpair += sp.scaleCoul * cqq * rinv * r2inv;
              }
            } else {
              const double ar = coulAlpha * r;
              const double erfcVal = erfc(ar);
              const double expVal = exp(-ar * ar);
              const double exclOneMinusW = 1.0 - sp.scaleCoul;
              if (computeEnergy) {
                eCoulSpecialLocal = cqq * ((erfcVal - exclOneMinusW) * rinv - coulShiftB + coulShiftA * r);
              }
              const double fScalar =
                  cqq * ((erfcVal - exclOneMinusW) * r2inv + twoAlphaInvSqrtPi * expVal * rinv - coulShiftA);
              fpair += fScalar * rinv;
            }
          }
        }
        if (fpair != 0.0) {
          const double gx = fpair * dx;
          const double gy = fpair * dy;
          const double gz = fpair * dz;
          dAddAtomForce(fx, fy, fz, sp.s0, -gx, -gy, -gz);
          dAddAtomForce(fx, fy, fz, sp.s1, gx, gy, gz);
          if (computeVirial) {
            dAccumVirialLocal(vLoc, dx, dy, dz, -gx, -gy, -gz);
          }
        }
      }
    }
  }

  if (computeEnergy) {
    const double eBlk = dBlockReduceSum128ToTid0(eLocal, sWarp4);
    if (threadIdx.x == 0 && eBlk != 0.0) {
      atomicAdd(&energyTerms[energySlot], eBlk);
    }
    if (bIdx >= bEndFallbackImp && coulStyle != 0) {
      const double ecBlk = dBlockReduceSum128ToTid0(eCoulSpecialLocal, sWarp4);
      if (threadIdx.x == 0 && ecBlk != 0.0) {
        atomicAdd(&energyTerms[5], ecBlk);
      }
    }
  }
  if (computeVirial) {
    for (int m = 0; m < 9; ++m) {
      const double vBlk = dBlockReduceSum128ToTid0(vLoc[m], sWarp4);
      if (threadIdx.x == 0 && vBlk != 0.0) {
        atomicAdd(&virial9[m], vBlk);
      }
    }
  }
}

// Kernel 5: GPU-resident Velocity-Verlet first (or fused double) half-kick, drift, PBC wrap, unwrap, atom pack,
// energy-accumulator reset, and dual-list skin check.
__global__ void kVerletHalfKickDriftWrapAndSkin(
    int nAtoms, int doubleHalfKick, int useDualList,
    double dtFs, double halfDtAccel, double maxOuterDispSq, double maxPruneDispSq,
    const double* cell, const double* mass, const unsigned short* types,
    const double* fUsedX, const double* fUsedY, const double* fUsedZ,
    double* posX, double* posY, double* posZ,
    int* imgX, int* imgY, int* imgZ,
    double* velX, double* velY, double* velZ,
    double* rx, double* ry, double* rz,
    GPUAtomCoordType* atomsPacked, double* energyTerms,
    const double* buildRx, const double* buildRy, const double* buildRz,
    const double* pruneRx, const double* pruneRy, const double* pruneRz,
    int* needsRebuild, int* needsPrune) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot < 6) {
    energyTerms[slot] = 0.0;
  }
  if (slot >= nAtoms) return;

  const double fac = halfDtAccel / mass[slot];
  const double dvx = fac * fUsedX[slot];
  const double dvy = fac * fUsedY[slot];
  const double dvz = fac * fUsedZ[slot];
  double vx = velX[slot] + dvx;
  double vy = velY[slot] + dvy;
  double vz = velZ[slot] + dvz;
  if (doubleHalfKick) {
    vx += dvx;
    vy += dvy;
    vz += dvz;
  }
  velX[slot] = vx;
  velY[slot] = vy;
  velZ[slot] = vz;

  double px = posX[slot] + dtFs * vx;
  double py = posY[slot] + dtFs * vy;
  double pz = posZ[slot] + dtFs * vz;
  int ix = imgX[slot];
  int iy = imgY[slot];
  int iz = imgZ[slot];

  double sx, sy, sz;
  dToFractional(cell, px, py, pz, sx, sy, sz);
  const int dx = (int)floor(sx);
  const int dy = (int)floor(sy);
  const int dz = (int)floor(sz);
  if (dx != 0 || dy != 0 || dz != 0) {
    double shiftX, shiftY, shiftZ;
    dRowMultiply(cell, (double)dx, (double)dy, (double)dz, shiftX, shiftY, shiftZ);
    px -= shiftX;
    py -= shiftY;
    pz -= shiftZ;
    ix += dx;
    iy += dy;
    iz += dz;
  }
  posX[slot] = px;
  posY[slot] = py;
  posZ[slot] = pz;
  imgX[slot] = ix;
  imgY[slot] = iy;
  imgZ[slot] = iz;

  double imShiftX, imShiftY, imShiftZ;
  dRowMultiply(cell, (double)ix, (double)iy, (double)iz, imShiftX, imShiftY, imShiftZ);
  const double ux = px + imShiftX;
  const double uy = py + imShiftY;
  const double uz = pz + imShiftZ;
  rx[slot] = ux;
  ry[slot] = uy;
  rz[slot] = uz;
  dStorePackedAtom(atomsPacked, slot, ux, uy, uz, (int)types[slot]);

  const double ddx = ux - buildRx[slot];
  const double ddy = uy - buildRy[slot];
  const double ddz = uz - buildRz[slot];
  if (!(ddx * ddx + ddy * ddy + ddz * ddz <= maxOuterDispSq)) {
    *needsRebuild = 1;
    if (useDualList) {
      *needsPrune = 1;
    }
  } else if (useDualList) {
    const double pdx = ux - pruneRx[slot];
    const double pdy = uy - pruneRy[slot];
    const double pdz = uz - pruneRz[slot];
    if (!(pdx * pdx + pdy * pdy + pdz * pdz <= maxPruneDispSq)) {
      *needsPrune = 1;
    }
  }
}

// Kernel 6a: Multi-block (128 threads/block across all SMs) post-force Stage 1 (shared by GlobalCSVR and
// ProjectedLangevin): Einstein evaluation, unprojected force mixing, deterministic per-block partial sums (7 doubles),
// and optional per-type Einstein energy partial sums.
__global__ void __launch_bounds__(128) kSwitchingPostStage1(
    int nAtoms, int nTypes,
    const GPUStepInput* stepInputs, const int* stepCursor,
    const double* rx, const double* ry, const double* rz,
    const double* x0X, const double* x0Y, const double* x0Z,
    const double* mass, const double* springBySlot, const int* typeTableIdxBySlot,
    const double* fRealX, const double* fRealY, const double* fRealZ,
    double* fUsedX, double* fUsedY, double* fUsedZ,
    double* postPartials1, double* postTypePartials) {
  __shared__ double sWarp[4 * 7];
  __shared__ double sWarp4[4];

  const GPUStepInput in = stepInputs[*stepCursor];
  const double lambdaVal = in.lambdaVal;
  const double wReal = 1.0 - lambdaVal;
  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  double locGx = 0.0, locGy = 0.0, locGz = 0.0;
  double locMx = 0.0, locMy = 0.0, locMz = 0.0;
  double locUEC = 0.0;
  double termE = 0.0;
  int atomTypeIdx = -1;

  if (slot < nAtoms) {
    const double rxi = rx[slot];
    const double ryi = ry[slot];
    const double rzi = rz[slot];
    const double ux = rxi - x0X[slot];
    const double uy = ryi - x0Y[slot];
    const double uz = rzi - x0Z[slot];
    const double kSpr = springBySlot[slot];
    termE = 0.5 * kSpr * (ux * ux + uy * uy + uz * uz);
    locUEC = termE;

    const double gx = wReal * fRealX[slot] - lambdaVal * kSpr * ux;
    const double gy = wReal * fRealY[slot] - lambdaVal * kSpr * uy;
    const double gz = wReal * fRealZ[slot] - lambdaVal * kSpr * uz;
    fUsedX[slot] = gx;
    fUsedY[slot] = gy;
    fUsedZ[slot] = gz;
    locGx = gx;
    locGy = gy;
    locGz = gz;

    const double m = mass[slot];
    locMx = m * rxi;
    locMy = m * ryi;
    locMz = m * rzi;
    if (in.monitorRecordIdx >= 0 && nTypes > 0) {
      atomTypeIdx = typeTableIdxBySlot[slot];
    }
  }

  locGx = dWarpReduceSum(locGx);
  locGy = dWarpReduceSum(locGy);
  locGz = dWarpReduceSum(locGz);
  locMx = dWarpReduceSum(locMx);
  locMy = dWarpReduceSum(locMy);
  locMz = dWarpReduceSum(locMz);
  locUEC = dWarpReduceSum(locUEC);
  if (lane == 0) {
    const int base = 7 * wid;
    sWarp[base + 0] = locGx;
    sWarp[base + 1] = locGy;
    sWarp[base + 2] = locGz;
    sWarp[base + 3] = locMx;
    sWarp[base + 4] = locMy;
    sWarp[base + 5] = locMz;
    sWarp[base + 6] = locUEC;
  }
  __syncthreads();

  if (threadIdx.x < 7) {
    const int q = (int)threadIdx.x;
    postPartials1[7 * blockIdx.x + q] =
        (sWarp[0 * 7 + q] + sWarp[1 * 7 + q]) + (sWarp[2 * 7 + q] + sWarp[3 * 7 + q]);
  }

  if (in.monitorRecordIdx >= 0 && nTypes > 0 && postTypePartials != nullptr) {
    for (int t = 0; t < nTypes; ++t) {
      const double v = (atomTypeIdx == t) ? termE : 0.0;
      const double bSum = dBlockReduceSum128ToTid0(v, sWarp4);
      if (threadIdx.x == 0) {
        postTypePartials[(size_t)blockIdx.x * (size_t)nTypes + (size_t)t] = bSum;
      }
    }
  }
}

// Kernel 6b: Multi-block post-force Stage 2 (shared by GlobalCSVR and ProjectedLangevin):
// Deterministic sum of Stage 1 partials -> COM force projection -> optional second velocity half-kick -> Stage 2
// partials (resF, P, mv2Before) + monitorTypeEnergies finalization + latched step input for race-free Stage 3.
__global__ void __launch_bounds__(128) kSwitchingPostStage2(
    int nAtoms, int numBlocks, int nTypes, int doVelocityUpdate,
    double totalMassU, double halfDtAccel,
    const GPUStepInput* stepInputs, const int* stepCursor, GPUStepInput* latchedStep,
    const double* postPartials1, const double* postTypePartials,
    const double* mass,
    double* fUsedX, double* fUsedY, double* fUsedZ,
    double* velX, double* velY, double* velZ,
    double* postPartials2, double* monitorTypeEnergies) {
  __shared__ double sAccelCorr[3];
  __shared__ double sWarp[4 * 7];

  const GPUStepInput in = stepInputs[*stepCursor];
  if (threadIdx.x == 0) {
    double sumGx = 0.0, sumGy = 0.0, sumGz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      sumGx += postPartials1[7 * b + 0];
      sumGy += postPartials1[7 * b + 1];
      sumGz += postPartials1[7 * b + 2];
    }
    sAccelCorr[0] = sumGx / totalMassU;
    sAccelCorr[1] = sumGy / totalMassU;
    sAccelCorr[2] = sumGz / totalMassU;
    if (blockIdx.x == 0) {
      *latchedStep = in;
    }
  }
  if (blockIdx.x == 0 && in.monitorRecordIdx >= 0 && nTypes > 0 && monitorTypeEnergies != nullptr) {
    for (int t = (int)threadIdx.x; t < nTypes; t += 128) {
      double te = 0.0;
      for (int b = 0; b < numBlocks; ++b) {
        te += postTypePartials[(size_t)b * (size_t)nTypes + (size_t)t];
      }
      monitorTypeEnergies[(size_t)in.monitorRecordIdx * (size_t)nTypes + (size_t)t] = te;
    }
  }
  __syncthreads();

  const double accelCorrX = sAccelCorr[0];
  const double accelCorrY = sAccelCorr[1];
  const double accelCorrZ = sAccelCorr[2];
  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  double locResFx = 0.0, locResFy = 0.0, locResFz = 0.0;
  double locPx = 0.0, locPy = 0.0, locPz = 0.0;
  double locMv2Before = 0.0;

  if (slot < nAtoms) {
    const double m = mass[slot];
    const double fux = fUsedX[slot] - m * accelCorrX;
    const double fuy = fUsedY[slot] - m * accelCorrY;
    const double fuz = fUsedZ[slot] - m * accelCorrZ;
    fUsedX[slot] = fux;
    fUsedY[slot] = fuy;
    fUsedZ[slot] = fuz;
    locResFx = fux;
    locResFy = fuy;
    locResFz = fuz;

    if (doVelocityUpdate) {
      const double fac = halfDtAccel / m;
      const double vx = velX[slot] + fac * fux;
      const double vy = velY[slot] + fac * fuy;
      const double vz = velZ[slot] + fac * fuz;
      velX[slot] = vx;
      velY[slot] = vy;
      velZ[slot] = vz;
      locPx = m * vx;
      locPy = m * vy;
      locPz = m * vz;
      locMv2Before = m * (vx * vx + vy * vy + vz * vz);
    }
  }

  locResFx = dWarpReduceSum(locResFx);
  locResFy = dWarpReduceSum(locResFy);
  locResFz = dWarpReduceSum(locResFz);
  locPx = dWarpReduceSum(locPx);
  locPy = dWarpReduceSum(locPy);
  locPz = dWarpReduceSum(locPz);
  locMv2Before = dWarpReduceSum(locMv2Before);
  if (lane == 0) {
    const int base = 7 * wid;
    sWarp[base + 0] = locResFx;
    sWarp[base + 1] = locResFy;
    sWarp[base + 2] = locResFz;
    sWarp[base + 3] = locPx;
    sWarp[base + 4] = locPy;
    sWarp[base + 5] = locPz;
    sWarp[base + 6] = locMv2Before;
  }
  __syncthreads();

  if (threadIdx.x < 7) {
    const int q = (int)threadIdx.x;
    postPartials2[7 * blockIdx.x + q] =
        (sWarp[0 * 7 + q] + sWarp[1 * 7 + q]) + (sWarp[2 * 7 + q] + sWarp[3 * 7 + q]);
  }
}

// Kernel 6c: Multi-block GlobalCSVR Stage 2b (COM velocity removal + deterministic per-block mv2After partial sum)
__global__ void __launch_bounds__(128) kSwitchingCsvrStage2b(
    int nAtoms, int numBlocks, double totalMassU,
    const double* postPartials2, const double* mass,
    double* velX, double* velY, double* velZ,
    double* postMv2After) {
  __shared__ double sVcm[3];
  __shared__ double sWarp4[4];

  if (threadIdx.x == 0) {
    double sumPx = 0.0, sumPy = 0.0, sumPz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      sumPx += postPartials2[7 * b + 3];
      sumPy += postPartials2[7 * b + 4];
      sumPz += postPartials2[7 * b + 5];
    }
    sVcm[0] = sumPx / totalMassU;
    sVcm[1] = sumPy / totalMassU;
    sVcm[2] = sumPz / totalMassU;
  }
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  double locMv2After = 0.0;
  if (slot < nAtoms) {
    const double vx = velX[slot] - sVcm[0];
    const double vy = velY[slot] - sVcm[1];
    const double vz = velZ[slot] - sVcm[2];
    velX[slot] = vx;
    velY[slot] = vy;
    velZ[slot] = vz;
    locMv2After = mass[slot] * (vx * vx + vy * vy + vz * vz);
  }

  const double bMv2 = dBlockReduceSum128ToTid0(locMv2After, sWarp4);
  if (threadIdx.x == 0) {
    postMv2After[blockIdx.x] = bMv2;
  }
}

// Kernel 6d: Multi-block GlobalCSVR Stage 3 (momentum KE rescale + global CSVR velocity scale + step diagnostic record
// + atomic-free stepCursor advance). Reads *latchedStep so *stepCursor increment on block 0 is 100% race-free.
__global__ void __launch_bounds__(128) kSwitchingCsvrStage3(
    int nAtoms, int numBlocks, int doVelocityUpdate,
    double totalMassU, double mvv2e, double csvrA, double csvrTargetK,
    const GPUStepInput* latchedStep, int* stepCursor,
    const double* postPartials1, const double* postPartials2, const double* postMv2After,
    const double* energyTerms,
    double* velX, double* velY, double* velZ,
    GPUStepRecord* stepRecords, int* errorCode) {
  __shared__ double sVelScale;

  const GPUStepInput in = *latchedStep;
  if (doVelocityUpdate) {
    if (threadIdx.x == 0) {
      double totMv2Before = 0.0;
      double totMv2After = 0.0;
      for (int b = 0; b < numBlocks; ++b) {
        totMv2Before += postPartials2[7 * b + 6];
        totMv2After += postMv2After[b];
      }
      const double keBefore = 0.5 * mvv2e * totMv2Before;
      const double keAfter = 0.5 * mvv2e * totMv2After;
      const double momScale = (keBefore > 0.0 && keAfter > 0.0) ? sqrt(keBefore / keAfter) : 1.0;
      const double kineticK = (keBefore > 0.0 && keAfter > 0.0) ? keBefore : keAfter;
      if (!(kineticK > 0.0)) {
        if (blockIdx.x == 0) {
          atomicExch(errorCode, 4);
        }
        sVelScale = 1.0;
      } else {
        const double nuReal = (double)(3 * nAtoms - 3);
        const double b = ((1.0 - csvrA) * csvrTargetK) / (nuReal * kineticK);
        double alphaSq = csvrA + b * (in.csvrZ * in.csvrZ + in.csvrY) + 2.0 * in.csvrZ * sqrt(csvrA * b);
        if (alphaSq < 0.0) alphaSq = 0.0;
        sVelScale = momScale * sqrt(alphaSq);
      }
    }
    __syncthreads();

    const int slot = blockIdx.x * 128 + threadIdx.x;
    if (slot < nAtoms) {
      const double scale = sVelScale;
      velX[slot] *= scale;
      velY[slot] *= scale;
      velZ[slot] *= scale;
    }
  }

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    double totMx = 0.0, totMy = 0.0, totMz = 0.0, totUEC = 0.0;
    double resFx = 0.0, resFy = 0.0, resFz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      totMx += postPartials1[7 * b + 3];
      totMy += postPartials1[7 * b + 4];
      totMz += postPartials1[7 * b + 5];
      totUEC += postPartials1[7 * b + 6];
      resFx += postPartials2[7 * b + 0];
      resFy += postPartials2[7 * b + 1];
      resFz += postPartials2[7 * b + 2];
    }
    const double uReal =
        energyTerms[0] + energyTerms[1] + energyTerms[2] + energyTerms[3] + energyTerms[4] + energyTerms[5];
    GPUStepRecord rec;
    rec.uReal = uReal;
    rec.uEC = totUEC;
    rec.dEnergy = uReal - totUEC;
    rec.lambda = in.lambdaVal;
    rec.comX = totMx / totalMassU;
    rec.comY = totMy / totalMassU;
    rec.comZ = totMz / totalMassU;
    rec.resFx = resFx;
    rec.resFy = resFy;
    rec.resFz = resFz;
    rec.forceResidualNorm = sqrt(resFx * resFx + resFy * resFy + resFz * resFz);
    stepRecords[in.recordIdx] = rec;
    *stepCursor += 1;
  }
}

// Kernel 7: Second Velocity-Verlet half-step velocity kick for chunk boundaries / final pure NVE step
__global__ void kVerletSecondHalfKick(int nAtoms, double halfDtAccel, const double* mass,
                                      const double* fx, const double* fy, const double* fz,
                                      double* velX, double* velY, double* velZ) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= nAtoms) return;
  const double fac = halfDtAccel / mass[slot];
  velX[slot] += fac * fx[slot];
  velY[slot] += fac * fy[slot];
  velZ[slot] += fac * fz[slot];
}

// Counter-based Philox4x32-10 + Box-Muller (keyed by seed, 1-based step, and immutable 1-based atom ID)
__device__ __forceinline__ void dPhilox4x32_10(unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3,
                                               unsigned int k0, unsigned int k1,
                                               unsigned int& r0, unsigned int& r1,
                                               unsigned int& r2, unsigned int& r3) {
  #pragma unroll
  for (int round = 0; round < 10; ++round) {
    const unsigned long long p0 = (unsigned long long)0xD2511F53u * (unsigned long long)c0;
    const unsigned long long p1 = (unsigned long long)0xCD9E8D57u * (unsigned long long)c2;
    const unsigned int lo0 = (unsigned int)p0;
    const unsigned int hi0 = (unsigned int)(p0 >> 32);
    const unsigned int lo1 = (unsigned int)p1;
    const unsigned int hi1 = (unsigned int)(p1 >> 32);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  r0 = c0; r1 = c1; r2 = c2; r3 = c3;
}

__device__ __forceinline__ double dUniformOpen53(unsigned int a, unsigned int b) {
  const unsigned long long bits = (((unsigned long long)a) << 21) | (((unsigned long long)b) >> 11);
  return ((double)bits + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void dPhiloxBaoabGaussian3(unsigned long long seed, unsigned long long step,
                                                      unsigned int atomId,
                                                      double& gx, double& gy, double& gz) {
  const unsigned int k0 = (unsigned int)seed;
  const unsigned int k1 = (unsigned int)(seed >> 32);
  const unsigned int sLo = (unsigned int)step;
  const unsigned int sHi = (unsigned int)(step >> 32);

  unsigned int r0, r1, r2, r3;
  dPhilox4x32_10(sLo, sHi, atomId, 0x4C414E47u, k0, k1, r0, r1, r2, r3);
  const double u0 = dUniformOpen53(r0, r1);
  const double u1 = dUniformOpen53(r2, r3);
  const double mag0 = sqrt(-2.0 * log(u0));
  const double ang0 = 6.283185307179586476925286766559 * u1;
  gx = mag0 * cos(ang0);
  gy = mag0 * sin(ang0);

  unsigned int t0, t1, t2, t3;
  dPhilox4x32_10(sLo, sHi, atomId, 0x42414F41u, k0, k1, t0, t1, t2, t3);
  const double u2 = dUniformOpen53(t0, t1);
  const double u3 = dUniformOpen53(t2, t3);
  const double mag1 = sqrt(-2.0 * log(u2));
  const double ang1 = 6.283185307179586476925286766559 * u3;
  gz = mag1 * cos(ang1);
}

// Kernel 8a: Multi-block (128 threads/block across all SMs) COM-projected BAOAB pre-force Stage 1
__global__ void __launch_bounds__(128) kLangevinBaoabHalf1AndO(
    int nAtoms, unsigned long long seed,
    const GPUStepInput* stepInputs, const int* stepCursor,
    double halfDtFs, double halfDtAccel, double langC1,
    const double* mass, const double* langNoiseScale, const unsigned int* atomIds,
    const double* fUsedX, const double* fUsedY, const double* fUsedZ,
    double* posX, double* posY, double* posZ,
    double* velX, double* velY, double* velZ,
    double* blockMomXYZ) {
  __shared__ double sWarp[4 * 3];
  const unsigned long long stepIndex = stepInputs[*stepCursor].stepIndex;
  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  double locPx = 0.0, locPy = 0.0, locPz = 0.0;

  if (slot < nAtoms) {
    const double m = mass[slot];
    const double fac = halfDtAccel / m;
    const double vpX = velX[slot] + fac * fUsedX[slot];
    const double vpY = velY[slot] + fac * fUsedY[slot];
    const double vpZ = velZ[slot] + fac * fUsedZ[slot];

    posX[slot] += halfDtFs * vpX;
    posY[slot] += halfDtFs * vpY;
    posZ[slot] += halfDtFs * vpZ;

    double xiX, xiY, xiZ;
    dPhiloxBaoabGaussian3(seed, stepIndex, atomIds[slot], xiX, xiY, xiZ);
    const double ns = langNoiseScale[slot];
    const double vtX = langC1 * vpX + ns * xiX;
    const double vtY = langC1 * vpY + ns * xiY;
    const double vtZ = langC1 * vpZ + ns * xiZ;
    velX[slot] = vtX;
    velY[slot] = vtY;
    velZ[slot] = vtZ;
    locPx = m * vtX;
    locPy = m * vtY;
    locPz = m * vtZ;
  }

  locPx = dWarpReduceSum(locPx);
  locPy = dWarpReduceSum(locPy);
  locPz = dWarpReduceSum(locPz);
  if (lane == 0) {
    sWarp[3 * wid + 0] = locPx;
    sWarp[3 * wid + 1] = locPy;
    sWarp[3 * wid + 2] = locPz;
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    const int q = (int)threadIdx.x;
    blockMomXYZ[3 * blockIdx.x + q] =
        (sWarp[0 * 3 + q] + sWarp[1 * 3 + q]) + (sWarp[2 * 3 + q] + sWarp[3 * 3 + q]);
  }
}

// Kernel 8b: Multi-block (128 threads/block across all SMs) COM-projected BAOAB pre-force Stage 2:
// Deterministic sum of per-block momenta -> subtract v_COM (no KE rescale) -> second A(dt/2) + PBC wrap/unwrap +
// atom pack + energy-accumulator reset + dual-list skin check.
__global__ void __launch_bounds__(128) kLangevinBaoabProjectAndWrap(
    int nAtoms, int numBlocks, int useDualList,
    double halfDtFs, double totalMassU, double maxOuterDispSq, double maxPruneDispSq,
    const double* cell, const unsigned short* types, const double* blockMomXYZ,
    double* posX, double* posY, double* posZ,
    int* imgX, int* imgY, int* imgZ,
    double* velX, double* velY, double* velZ,
    double* rx, double* ry, double* rz,
    GPUAtomCoordType* atomsPacked, double* energyTerms,
    const double* buildRx, const double* buildRy, const double* buildRz,
    const double* pruneRx, const double* pruneRy, const double* pruneRz,
    int* needsRebuild, int* needsPrune) {
  __shared__ double sVcm[3];
  if (threadIdx.x == 0) {
    double sumPx = 0.0, sumPy = 0.0, sumPz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      sumPx += blockMomXYZ[3 * b + 0];
      sumPy += blockMomXYZ[3 * b + 1];
      sumPz += blockMomXYZ[3 * b + 2];
    }
    sVcm[0] = sumPx / totalMassU;
    sVcm[1] = sumPy / totalMassU;
    sVcm[2] = sumPz / totalMassU;
  }
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  if (slot < 6) {
    energyTerms[slot] = 0.0;
  }
  if (slot >= nAtoms) return;

  const double vX = velX[slot] - sVcm[0];
  const double vY = velY[slot] - sVcm[1];
  const double vZ = velZ[slot] - sVcm[2];
  velX[slot] = vX;
  velY[slot] = vY;
  velZ[slot] = vZ;

  double px = posX[slot] + halfDtFs * vX;
  double py = posY[slot] + halfDtFs * vY;
  double pz = posZ[slot] + halfDtFs * vZ;
  int ix = imgX[slot];
  int iy = imgY[slot];
  int iz = imgZ[slot];

  double sx, sy, sz;
  dToFractional(cell, px, py, pz, sx, sy, sz);
  int dx = (int)floor(sx);
  int dy = (int)floor(sy);
  int dz = (int)floor(sz);
  if (sx - (double)dx >= 1.0) dx += 1;
  if (sy - (double)dy >= 1.0) dy += 1;
  if (sz - (double)dz >= 1.0) dz += 1;
  if (dx != 0 || dy != 0 || dz != 0) {
    double shiftX, shiftY, shiftZ;
    dRowMultiply(cell, (double)dx, (double)dy, (double)dz, shiftX, shiftY, shiftZ);
    px -= shiftX;
    py -= shiftY;
    pz -= shiftZ;
    ix += dx;
    iy += dy;
    iz += dz;
  }
  posX[slot] = px;
  posY[slot] = py;
  posZ[slot] = pz;
  imgX[slot] = ix;
  imgY[slot] = iy;
  imgZ[slot] = iz;

  double imShiftX, imShiftY, imShiftZ;
  dRowMultiply(cell, (double)ix, (double)iy, (double)iz, imShiftX, imShiftY, imShiftZ);
  const double ux = px + imShiftX;
  const double uy = py + imShiftY;
  const double uz = pz + imShiftZ;
  rx[slot] = ux;
  ry[slot] = uy;
  rz[slot] = uz;
  dStorePackedAtom(atomsPacked, slot, ux, uy, uz, (int)types[slot]);

  const double ddx = ux - buildRx[slot];
  const double ddy = uy - buildRy[slot];
  const double ddz = uz - buildRz[slot];
  if (!(ddx * ddx + ddy * ddy + ddz * ddz <= maxOuterDispSq)) {
    *needsRebuild = 1;
    if (useDualList) {
      *needsPrune = 1;
    }
  } else if (useDualList) {
    const double pdx = ux - pruneRx[slot];
    const double pdy = uy - pruneRy[slot];
    const double pdz = uz - pruneRz[slot];
    if (!(pdx * pdx + pdy * pdy + pdz * pdz <= maxPruneDispSq)) {
      *needsPrune = 1;
    }
  }
}

// Kernel 9: Multi-block (128 threads/block across all SMs) COM-projected BAOAB post-force Stage 3:
// Zero-momentum rounding cleanup (NO kinetic-energy rescaling) + step diagnostic record + race-free stepCursor advance.
__global__ void __launch_bounds__(128) kLangevinPostStage3(
    int nAtoms, int numBlocks, int doVelocityUpdate, double totalMassU,
    const GPUStepInput* latchedStep, int* stepCursor,
    const double* postPartials1, const double* postPartials2, const double* energyTerms,
    double* velX, double* velY, double* velZ,
    GPUStepRecord* stepRecords) {
  __shared__ double sEpsV[3];

  if (doVelocityUpdate) {
    if (threadIdx.x == 0) {
      double sumPx = 0.0, sumPy = 0.0, sumPz = 0.0;
      for (int b = 0; b < numBlocks; ++b) {
        sumPx += postPartials2[7 * b + 3];
        sumPy += postPartials2[7 * b + 4];
        sumPz += postPartials2[7 * b + 5];
      }
      sEpsV[0] = sumPx / totalMassU;
      sEpsV[1] = sumPy / totalMassU;
      sEpsV[2] = sumPz / totalMassU;
    }
    __syncthreads();

    const int slot = blockIdx.x * 128 + threadIdx.x;
    if (slot < nAtoms) {
      velX[slot] -= sEpsV[0];
      velY[slot] -= sEpsV[1];
      velZ[slot] -= sEpsV[2];
    }
  }

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const GPUStepInput in = *latchedStep;
    double totMx = 0.0, totMy = 0.0, totMz = 0.0, totUEC = 0.0;
    double resFx = 0.0, resFy = 0.0, resFz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      totMx += postPartials1[7 * b + 3];
      totMy += postPartials1[7 * b + 4];
      totMz += postPartials1[7 * b + 5];
      totUEC += postPartials1[7 * b + 6];
      resFx += postPartials2[7 * b + 0];
      resFy += postPartials2[7 * b + 1];
      resFz += postPartials2[7 * b + 2];
    }
    const double uReal =
        energyTerms[0] + energyTerms[1] + energyTerms[2] + energyTerms[3] + energyTerms[4] + energyTerms[5];
    GPUStepRecord rec;
    rec.uReal = uReal;
    rec.uEC = totUEC;
    rec.dEnergy = uReal - totUEC;
    rec.lambda = in.lambdaVal;
    rec.comX = totMx / totalMassU;
    rec.comY = totMy / totalMassU;
    rec.comZ = totMz / totalMassU;
    rec.resFx = resFx;
    rec.resFy = resFy;
    rec.resFz = resFz;
    rec.forceResidualNorm = sqrt(resFx * resFx + resFy * resFy + resFz * resFz);
    stepRecords[in.recordIdx] = rec;
    *stepCursor += 1;
  }
}

// ============================================================================
// GPU-Resident Fixed-Cell FIRE Minimization Kernels
// ============================================================================

struct GPUFireControl {
  double dt;
  double alpha;
  double prevPE;
  double lastPower;
  double initialPE;
  double finalPE;
  double maxForceNorm;
  int positiveSteps;
  int iterations;
  int evaluations;
  int pendingCheck;
  int converged; // 0 = running, 1 = converged, 2 = iteration/evaluation limit reached
};

__device__ __forceinline__ double dWarpReduceMax(double val) {
  const unsigned int mask = 0xffffffffu;
  val = fmax(val, __shfl_down_sync(mask, val, 16));
  val = fmax(val, __shfl_down_sync(mask, val, 8));
  val = fmax(val, __shfl_down_sync(mask, val, 4));
  val = fmax(val, __shfl_down_sync(mask, val, 2));
  val = fmax(val, __shfl_down_sync(mask, val, 1));
  return val;
}

__global__ void __launch_bounds__(128) kFireReduceStage1(
    int nAtoms, const GPUFireControl* ctrl, const int* errorCode,
    const double* velX, const double* velY, const double* velZ,
    const double* fx, const double* fy, const double* fz,
    double* firePartials1) {
  if (ctrl->converged != 0 || *errorCode != 0) return;

  __shared__ double sWarp[4 * 4];
  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  double locPower = 0.0, locV2 = 0.0, locF2 = 0.0, locMaxF2 = 0.0;
  if (slot < nAtoms) {
    const double vx = velX[slot], vy = velY[slot], vz = velZ[slot];
    const double fxi = fx[slot], fyi = fy[slot], fzi = fz[slot];
    const double fSq = fxi * fxi + fyi * fyi + fzi * fzi;
    locPower = vx * fxi + vy * fyi + vz * fzi;
    locV2 = vx * vx + vy * vy + vz * vz;
    locF2 = fSq;
    locMaxF2 = fSq;
  }

  locPower = dWarpReduceSum(locPower);
  locV2 = dWarpReduceSum(locV2);
  locF2 = dWarpReduceSum(locF2);
  locMaxF2 = dWarpReduceMax(locMaxF2);
  if (lane == 0) {
    sWarp[4 * wid + 0] = locPower;
    sWarp[4 * wid + 1] = locV2;
    sWarp[4 * wid + 2] = locF2;
    sWarp[4 * wid + 3] = locMaxF2;
  }
  __syncthreads();

  if (threadIdx.x < 3) {
    const int q = (int)threadIdx.x;
    firePartials1[4 * blockIdx.x + q] =
        (sWarp[0 * 4 + q] + sWarp[1 * 4 + q]) + (sWarp[2 * 4 + q] + sWarp[3 * 4 + q]);
  } else if (threadIdx.x == 3) {
    firePartials1[4 * blockIdx.x + 3] =
        fmax(fmax(sWarp[0 * 4 + 3], sWarp[1 * 4 + 3]), fmax(sWarp[2 * 4 + 3], sWarp[3 * 4 + 3]));
  }
}

__global__ void kFireInitControl(int numBlocks, double ftolKcalMolA,
                                 const double* energyTerms, const double* firePartials1,
                                 GPUFireControl* ctrl, GPUFireControl* nextCtrl) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const double pe0 =
        energyTerms[0] + energyTerms[1] + energyTerms[2] + energyTerms[3] + energyTerms[4] + energyTerms[5];
    double maxF2 = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      maxF2 = fmax(maxF2, firePartials1[4 * b + 3]);
    }
    const double maxF = sqrt(maxF2);
    GPUFireControl c;
    c.dt = 1.0;
    c.alpha = 0.1;
    c.prevPE = pe0;
    c.lastPower = 0.0;
    c.initialPE = pe0;
    c.finalPE = pe0;
    c.maxForceNorm = maxF;
    c.positiveSteps = 0;
    c.iterations = 0;
    c.evaluations = 1;
    c.pendingCheck = 0;
    c.converged = (ftolKcalMolA > 0.0 && maxF <= ftolKcalMolA) ? 1 : 0;
    *ctrl = c;
    *nextCtrl = c;
  }
}

__global__ void __launch_bounds__(128) kFireControlAndVelStage2(
    int nAtoms, int numBlocks, int maxIterations, int maxEvaluations,
    double etolRel, double ftolKcalMolA, double ftm2v,
    const GPUFireControl* ctrl, GPUFireControl* nextCtrl, const int* errorCode,
    const double* energyTerms, const double* firePartials1, const double* mass,
    const double* fx, const double* fy, const double* fz,
    double* velX, double* velY, double* velZ,
    double* fireMaxStep) {
  if (*errorCode != 0) return;
  const GPUFireControl c = *ctrl;
  if (c.converged != 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *nextCtrl = c;
    }
    return;
  }

  __shared__ int sStop;
  __shared__ int sZeroVel;
  __shared__ double sMixAlpha;
  __shared__ double sMixScale;
  __shared__ double sStepDt;
  __shared__ double sWarpMax[4];

  if (threadIdx.x == 0) {
    double power = 0.0, v2 = 0.0, f2 = 0.0, maxF2 = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      power += firePartials1[4 * b + 0];
      v2 += firePartials1[4 * b + 1];
      f2 += firePartials1[4 * b + 2];
      maxF2 = fmax(maxF2, firePartials1[4 * b + 3]);
    }
    const double curPE =
        energyTerms[0] + energyTerms[1] + energyTerms[2] + energyTerms[3] + energyTerms[4] + energyTerms[5];
    const double maxF = sqrt(maxF2);
    GPUFireControl nc = c;
    nc.finalPE = curPE;
    nc.maxForceNorm = maxF;

    int stopCode = 0;
    if (c.pendingCheck != 0) {
      if (ftolKcalMolA > 0.0 && maxF <= ftolKcalMolA) {
        stopCode = 1;
      } else if (etolRel > 0.0 && c.iterations > 5) {
        const double denom = 0.5 * (fabs(c.prevPE) + fabs(curPE)) + 1.0e-12;
        if (fabs(curPE - c.prevPE) <= etolRel * denom && c.lastPower >= 0.0) {
          stopCode = 1;
        }
      }
    }
    if (stopCode == 0 && (c.iterations >= maxIterations || c.evaluations >= maxEvaluations)) {
      stopCode = 2;
    }

    if (stopCode != 0) {
      nc.pendingCheck = 0;
      nc.converged = stopCode;
      sStop = 1;
    } else {
      sStop = 0;
      double dt = c.dt;
      double alpha = c.alpha;
      int posSteps = c.positiveSteps;
      if (power > 0.0) {
        sZeroVel = 0;
        sMixAlpha = alpha;
        sMixScale = (f2 > 0.0) ? sqrt(v2 / f2) : 0.0;
        posSteps += 1;
        if (posSteps > 5) {
          dt = fmin(dt * 1.1, 10.0);
          alpha *= 0.99;
        }
      } else {
        sZeroVel = 1;
        sMixAlpha = 0.0;
        sMixScale = 0.0;
        alpha = 0.1;
        dt = fmax(dt * 0.5, 0.02);
        posSteps = 0;
      }
      sStepDt = dt;
      nc.dt = dt;
      nc.alpha = alpha;
      nc.prevPE = curPE;
      nc.lastPower = power;
      nc.positiveSteps = posSteps;
      nc.iterations = c.iterations + 1;
      nc.evaluations = c.evaluations + 1;
      nc.pendingCheck = 1;
    }
    if (blockIdx.x == 0) {
      *nextCtrl = nc;
    }
  }
  __syncthreads();

  if (sStop != 0) return;

  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const double dt = sStepDt;
  const int zeroVel = sZeroVel;
  const double oneMinusA = 1.0 - sMixAlpha;
  const double aScale = sMixAlpha * sMixScale;

  double locMaxComp = 0.0;
  if (slot < nAtoms) {
    const double fxi = fx[slot], fyi = fy[slot], fzi = fz[slot];
    double vx = zeroVel ? 0.0 : (oneMinusA * velX[slot] + aScale * fxi);
    double vy = zeroVel ? 0.0 : (oneMinusA * velY[slot] + aScale * fyi);
    double vz = zeroVel ? 0.0 : (oneMinusA * velZ[slot] + aScale * fzi);
    const double dtAcc = dt * (ftm2v / mass[slot]);
    vx += dtAcc * fxi;
    vy += dtAcc * fyi;
    vz += dtAcc * fzi;
    velX[slot] = vx;
    velY[slot] = vy;
    velZ[slot] = vz;
    locMaxComp = fmax(fabs(dt * vx), fmax(fabs(dt * vy), fabs(dt * vz)));
  }

  locMaxComp = dWarpReduceMax(locMaxComp);
  if (lane == 0) {
    sWarpMax[wid] = locMaxComp;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    fireMaxStep[blockIdx.x] = fmax(fmax(sWarpMax[0], sWarpMax[1]), fmax(sWarpMax[2], sWarpMax[3]));
  }
}

__global__ void __launch_bounds__(128) kFireStepWrapAndSkinStage3(
    int nAtoms, int numBlocks, int useDualList,
    double dmaxA, double maxOuterDispSq, double maxPruneDispSq,
    const GPUFireControl* nextCtrl, const int* errorCode, const double* fireMaxStep,
    const double* cell, const unsigned short* types,
    const double* velX, const double* velY, const double* velZ,
    double* posX, double* posY, double* posZ,
    int* imgX, int* imgY, int* imgZ,
    double* rx, double* ry, double* rz,
    GPUAtomCoordType* atomsPacked, double* energyTerms,
    const double* buildRx, const double* buildRy, const double* buildRz,
    const double* pruneRx, const double* pruneRy, const double* pruneRz,
    int* needsRebuild, int* needsPrune) {
  const int slot = blockIdx.x * 128 + threadIdx.x;
  if (slot < 6) {
    energyTerms[slot] = 0.0;
  }
  if (*errorCode != 0 || nextCtrl->converged != 0) return;

  __shared__ double sStepDt;
  if (threadIdx.x == 0) {
    double maxComp = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      maxComp = fmax(maxComp, fireMaxStep[b]);
    }
    const double stepScale = (maxComp > dmaxA) ? (dmaxA / maxComp) : 1.0;
    sStepDt = stepScale * nextCtrl->dt;
  }
  __syncthreads();

  if (slot >= nAtoms) return;
  const double stepDt = sStepDt;
  double px = posX[slot] + stepDt * velX[slot];
  double py = posY[slot] + stepDt * velY[slot];
  double pz = posZ[slot] + stepDt * velZ[slot];
  int ix = imgX[slot];
  int iy = imgY[slot];
  int iz = imgZ[slot];

  double sx, sy, sz;
  dToFractional(cell, px, py, pz, sx, sy, sz);
  int dx = (int)floor(sx);
  int dy = (int)floor(sy);
  int dz = (int)floor(sz);
  if (sx - (double)dx >= 1.0) dx += 1;
  if (sy - (double)dy >= 1.0) dy += 1;
  if (sz - (double)dz >= 1.0) dz += 1;
  if (dx != 0 || dy != 0 || dz != 0) {
    double shiftX, shiftY, shiftZ;
    dRowMultiply(cell, (double)dx, (double)dy, (double)dz, shiftX, shiftY, shiftZ);
    px -= shiftX;
    py -= shiftY;
    pz -= shiftZ;
    ix += dx;
    iy += dy;
    iz += dz;
  }
  posX[slot] = px;
  posY[slot] = py;
  posZ[slot] = pz;
  imgX[slot] = ix;
  imgY[slot] = iy;
  imgZ[slot] = iz;

  double imShiftX, imShiftY, imShiftZ;
  dRowMultiply(cell, (double)ix, (double)iy, (double)iz, imShiftX, imShiftY, imShiftZ);
  const double ux = px + imShiftX;
  const double uy = py + imShiftY;
  const double uz = pz + imShiftZ;
  rx[slot] = ux;
  ry[slot] = uy;
  rz[slot] = uz;
  dStorePackedAtom(atomsPacked, slot, ux, uy, uz, (int)types[slot]);

  const double ddx = ux - buildRx[slot];
  const double ddy = uy - buildRy[slot];
  const double ddz = uz - buildRz[slot];
  if (!(ddx * ddx + ddy * ddy + ddz * ddz <= maxOuterDispSq)) {
    *needsRebuild = 1;
    if (useDualList) *needsPrune = 1;
  } else if (useDualList) {
    const double pdx = ux - pruneRx[slot];
    const double pdy = uy - pruneRy[slot];
    const double pdz = uz - pruneRz[slot];
    if (!(pdx * pdx + pdy * pdy + pdz * pdz <= maxPruneDispSq)) {
      *needsPrune = 1;
    }
  }
}

__global__ void kFireCommitControlAndClearFlags(GPUFireControl* ctrl, const GPUFireControl* nextCtrl,
                                                int* needsRebuild, int* needsPrune) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *ctrl = *nextCtrl;
    if (*needsRebuild != 0) *needsRebuild = 0;
    if (*needsPrune != 0) *needsPrune = 0;
  }
}

// ============================================================================
// GPU-Resident Triclinic MTK NPH + Global CSVR Kernels
// ============================================================================

struct GPUNphStepInput {
  double csvrZ;
  double csvrY;
  int sampleRecordIdx; // >= 0 during averaging window, -1 during equilibration
  int pad;
};

struct GPUNphStepSample {
  double peKcalMol;
  double tempK;
  double volumeA3;
  double lx;
  double ly;
  double lz;
  double xy;
  double xz;
  double yz;
};

__device__ __forceinline__ double dCellMinPerpHeight(const double* c) {
  const double lx = c[3], ly = c[4], lz = c[5], xy = c[6], xz = c[7], yz = c[8];
  const double h00 = 1.0 / lx;
  const double h10 = -xy / (lx * ly);
  const double h20 = (xy * yz - xz * ly) / (lx * ly * lz);
  const double h11 = 1.0 / ly;
  const double h21 = -yz / (ly * lz);
  const double wx = 1.0 / sqrt(h00 * h00 + h10 * h10 + h20 * h20);
  const double wy = 1.0 / sqrt(h11 * h11 + h21 * h21);
  const double wz = fabs(lz);
  return fmin(wx, fmin(wy, wz));
}

__global__ void __launch_bounds__(128) kNphStage1KineticReduce(
    int nAtoms, double mvv2e,
    const double* mass, const double* velX, const double* velY, const double* velZ,
    double* nphKinPartials6) {
  __shared__ double sWarp[4 * 6];
  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  double kxx = 0.0, kyy = 0.0, kzz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
  if (slot < nAtoms) {
    const double m = mass[slot] * mvv2e;
    const double vx = velX[slot], vy = velY[slot], vz = velZ[slot];
    kxx = m * vx * vx;
    kyy = m * vy * vy;
    kzz = m * vz * vz;
    kxy = m * vx * vy;
    kxz = m * vx * vz;
    kyz = m * vy * vz;
  }

  kxx = dWarpReduceSum(kxx);
  kyy = dWarpReduceSum(kyy);
  kzz = dWarpReduceSum(kzz);
  kxy = dWarpReduceSum(kxy);
  kxz = dWarpReduceSum(kxz);
  kyz = dWarpReduceSum(kyz);
  if (lane == 0) {
    const int base = 6 * wid;
    sWarp[base + 0] = kxx;
    sWarp[base + 1] = kyy;
    sWarp[base + 2] = kzz;
    sWarp[base + 3] = kxy;
    sWarp[base + 4] = kxz;
    sWarp[base + 5] = kyz;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const int q = (int)threadIdx.x;
    nphKinPartials6[6 * blockIdx.x + q] =
        (sWarp[0 * 6 + q] + sWarp[1 * 6 + q]) + (sWarp[2 * 6 + q] + sWarp[3 * 6 + q]);
  }
}

__global__ void __launch_bounds__(128) kNphStage1bPropagateAndWrap(
    int nAtoms, int numBlocks, int useDualList, int maxShiftBound, int baroMode,
    double dtFs, double halfDtFs, double halfDtAccel,
    double nuReal, double barostatMassW, double pExtKcalA3,
    double fixedX, double fixedY, double fixedZ,
    double skinA, double pruneSkinA,
    const double* cell, const double* eta,
    double* nextCell, double* nextEta,
    const double* buildCell, const double* pruneCell,
    const double* virial9, const double* nphKinPartials6,
    const double* mass, const unsigned short* types,
    const double* fx, const double* fy, const double* fz,
    double* posX, double* posY, double* posZ,
    int* imgX, int* imgY, int* imgZ,
    double* velX, double* velY, double* velZ,
    double* rx, double* ry, double* rz,
    GPUAtomCoordType* atomsPacked, double* energyTerms,
    const double* buildRx, const double* buildRy, const double* buildRz,
    const double* pruneRx, const double* pruneRy, const double* pruneRz,
    int* needsRebuild, int* needsPrune) {
  __shared__ double sOldCell[9];
  __shared__ double sNewCell[9];
  __shared__ double sMidEta[6];
  __shared__ double sMaxOuterSq;
  __shared__ double sMaxPruneSq;
  __shared__ int sForceOuter;
  __shared__ int sForcePrune;

  if (threadIdx.x < 9) {
    sOldCell[threadIdx.x] = cell[threadIdx.x];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double kxx = 0.0, kyy = 0.0, kzz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      kxx += nphKinPartials6[6 * b + 0];
      kyy += nphKinPartials6[6 * b + 1];
      kzz += nphKinPartials6[6 * b + 2];
      kxy += nphKinPartials6[6 * b + 3];
      kxz += nphKinPartials6[6 * b + 4];
      kyz += nphKinPartials6[6 * b + 5];
    }
    const double traceKE = kxx + kyy + kzz;
    const double mtkMeasure = (2.0 * traceKE) / nuReal;
    const double volOld = sOldCell[3] * sOldCell[4] * sOldCell[5];
    const double pv = pExtKcalA3 * volOld;
    double baroF1[6] = {
        (virial9[0] + kxx - pv) + mtkMeasure,
        (virial9[4] + kyy - pv) + mtkMeasure,
        (virial9[8] + kzz - pv) + mtkMeasure,
        0.5 * (virial9[1] + virial9[3]) + kxy,
        0.5 * (virial9[2] + virial9[6]) + kxz,
        0.5 * (virial9[5] + virial9[7]) + kyz};
    if (baroMode == 2) {
      const double fIso = (baroF1[0] + baroF1[1] + baroF1[2]) / 3.0;
      baroF1[0] = fIso; baroF1[1] = fIso; baroF1[2] = fIso;
      baroF1[3] = 0.0; baroF1[4] = 0.0; baroF1[5] = 0.0;
    } else if (baroMode == 1) {
      baroF1[3] = 0.0; baroF1[4] = 0.0; baroF1[5] = 0.0;
    }
    const double etaStep = halfDtFs / barostatMassW;
    for (int k = 0; k < 6; ++k) {
      sMidEta[k] = (baroMode >= 1 && k >= 3) ? 0.0 : (eta[k] + etaStep * baroF1[k]);
    }
    if (baroMode == 2) {
      const double eIso = (sMidEta[0] + sMidEta[1] + sMidEta[2]) / 3.0;
      sMidEta[0] = eIso; sMidEta[1] = eIso; sMidEta[2] = eIso;
    }

    const double expX = exp(dtFs * sMidEta[0]);
    const double expY = exp(dtFs * sMidEta[1]);
    const double expZ = exp(dtFs * sMidEta[2]);
    sNewCell[0] = sOldCell[0];
    sNewCell[1] = sOldCell[1];
    sNewCell[2] = sOldCell[2];
    sNewCell[3] = sOldCell[3] * expX;
    sNewCell[4] = sOldCell[4] * expY;
    sNewCell[5] = sOldCell[5] * expZ;
    if (baroMode == 0) {
      sNewCell[6] = sOldCell[6] * expX + dtFs * sOldCell[4] * sMidEta[3];
      sNewCell[7] = sOldCell[7] * expX + dtFs * (sOldCell[8] * sMidEta[3] + sOldCell[5] * sMidEta[4]);
      sNewCell[8] = sOldCell[8] * expY + dtFs * sOldCell[5] * sMidEta[5];
    } else {
      // Scale row vectors (a, b, c) along their own directions so lattice angles alpha, beta, gamma stay exact
      sNewCell[6] = sOldCell[6] * expY;
      sNewCell[7] = sOldCell[7] * expZ;
      sNewCell[8] = sOldCell[8] * expZ;
    }

    if (blockIdx.x == 0) {
      for (int k = 0; k < 9; ++k) nextCell[k] = sNewCell[k];
      for (int k = 0; k < 6; ++k) nextEta[k] = sMidEta[k];
    }

    const double da = fabs(sNewCell[3] - buildCell[3]);
    const double dxy = sNewCell[6] - buildCell[6], dly = sNewCell[4] - buildCell[4];
    const double db = sqrt(dxy * dxy + dly * dly);
    const double dxz = sNewCell[7] - buildCell[7], dyz = sNewCell[8] - buildCell[8], dlz = sNewCell[5] - buildCell[5];
    const double dc = sqrt(dxz * dxz + dyz * dyz + dlz * dlz);
    const double minBuildH = dCellMinPerpHeight(buildCell);
    const double shiftBound = (double)maxShiftBound * (da + db + dc);
    const double skinBudget = 0.95 * skinA;
    if ((da + db + dc) > 0.05 * minBuildH || shiftBound >= skinBudget) {
      sForceOuter = 1;
      sForcePrune = 1;
      sMaxOuterSq = 0.0;
      sMaxPruneSq = 0.0;
      if (blockIdx.x == 0) {
        *needsRebuild = 1;
        if (useDualList) *needsPrune = 1;
      }
    } else {
      sForceOuter = 0;
      const double maxD = 0.5 * (skinBudget - shiftBound);
      sMaxOuterSq = maxD * maxD;
      if (useDualList) {
        const double pda = fabs(sNewCell[3] - pruneCell[3]);
        const double pdxy = sNewCell[6] - pruneCell[6], pdly = sNewCell[4] - pruneCell[4];
        const double pdb = sqrt(pdxy * pdxy + pdly * pdly);
        const double pdxz = sNewCell[7] - pruneCell[7], pdyz = sNewCell[8] - pruneCell[8], pdlz = sNewCell[5] - pruneCell[5];
        const double pdc = sqrt(pdxz * pdxz + pdyz * pdyz + pdlz * pdlz);
        const double pShiftBound = (double)maxShiftBound * (pda + pdb + pdc);
        const double pBudget = 0.95 * pruneSkinA;
        if (pShiftBound >= pBudget) {
          sForcePrune = 1;
          sMaxPruneSq = 0.0;
          if (blockIdx.x == 0) *needsPrune = 1;
        } else {
          sForcePrune = 0;
          const double maxPD = 0.5 * (pBudget - pShiftBound);
          sMaxPruneSq = maxPD * maxPD;
        }
      } else {
        sForcePrune = 0;
        sMaxPruneSq = 0.0;
      }
    }
  }
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  if (slot < 6) energyTerms[slot] = 0.0;
  if (slot >= nAtoms) return;

  const double traceEta = (sMidEta[0] + sMidEta[1] + sMidEta[2]) / nuReal;
  const double invM = 1.0 / mass[slot];
  double vx = velX[slot];
  double vy = velY[slot];
  double vz = velZ[slot];
  const double dampX = (sMidEta[0] + traceEta) * vx + sMidEta[3] * vy + sMidEta[4] * vz;
  const double dampY = (sMidEta[1] + traceEta) * vy + sMidEta[5] * vz;
  const double dampZ = (sMidEta[2] + traceEta) * vz;
  vx += halfDtAccel * invM * fx[slot] - halfDtFs * dampX;
  vy += halfDtAccel * invM * fy[slot] - halfDtFs * dampY;
  vz += halfDtAccel * invM * fz[slot] - halfDtFs * dampZ;
  velX[slot] = vx;
  velY[slot] = vy;
  velZ[slot] = vz;

  double oldShiftX, oldShiftY, oldShiftZ;
  dRowMultiply(sOldCell, (double)imgX[slot], (double)imgY[slot], (double)imgZ[slot],
               oldShiftX, oldShiftY, oldShiftZ);
  const double rOldX = posX[slot] + oldShiftX;
  const double rOldY = posY[slot] + oldShiftY;
  const double rOldZ = posZ[slot] + oldShiftZ;

  double relFracX, relFracY, relFracZ;
  dToFractional(sOldCell, sOldCell[0] + (rOldX - fixedX), sOldCell[1] + (rOldY - fixedY),
                sOldCell[2] + (rOldZ - fixedZ), relFracX, relFracY, relFracZ);
  double affOffX, affOffY, affOffZ;
  dRowMultiply(sNewCell, relFracX, relFracY, relFracZ, affOffX, affOffY, affOffZ);

  double px = fixedX + affOffX + dtFs * vx;
  double py = fixedY + affOffY + dtFs * vy;
  double pz = fixedZ + affOffZ + dtFs * vz;
  int ix = 0, iy = 0, iz = 0;

  double sx, sy, sz;
  dToFractional(sNewCell, px, py, pz, sx, sy, sz);
  int dx = (int)floor(sx);
  int dy = (int)floor(sy);
  int dz = (int)floor(sz);
  if (sx - (double)dx >= 1.0) dx += 1;
  if (sy - (double)dy >= 1.0) dy += 1;
  if (sz - (double)dz >= 1.0) dz += 1;
  if (dx != 0 || dy != 0 || dz != 0) {
    double shiftX, shiftY, shiftZ;
    dRowMultiply(sNewCell, (double)dx, (double)dy, (double)dz, shiftX, shiftY, shiftZ);
    px -= shiftX;
    py -= shiftY;
    pz -= shiftZ;
    ix = dx;
    iy = dy;
    iz = dz;
  }
  posX[slot] = px;
  posY[slot] = py;
  posZ[slot] = pz;
  imgX[slot] = ix;
  imgY[slot] = iy;
  imgZ[slot] = iz;

  double imShiftX, imShiftY, imShiftZ;
  dRowMultiply(sNewCell, (double)ix, (double)iy, (double)iz, imShiftX, imShiftY, imShiftZ);
  const double ux = px + imShiftX;
  const double uy = py + imShiftY;
  const double uz = pz + imShiftZ;
  rx[slot] = ux;
  ry[slot] = uy;
  rz[slot] = uz;
  dStorePackedAtom(atomsPacked, slot, ux, uy, uz, (int)types[slot]);

  if (!sForceOuter) {
    const double ddx = ux - buildRx[slot];
    const double ddy = uy - buildRy[slot];
    const double ddz = uz - buildRz[slot];
    if (!(ddx * ddx + ddy * ddy + ddz * ddz <= sMaxOuterSq)) {
      *needsRebuild = 1;
      if (useDualList) *needsPrune = 1;
    } else if (useDualList && !sForcePrune) {
      const double pdx = ux - pruneRx[slot];
      const double pdy = uy - pruneRy[slot];
      const double pdz = uz - pruneRz[slot];
      if (!(pdx * pdx + pdy * pdy + pdz * pdz <= sMaxPruneSq)) {
        *needsPrune = 1;
      }
    }
  }
}

__global__ void kNphCommitPropagatedCell(double* cell, double* eta, const double* nextCell, const double* nextEta,
                                         double* virial9) {
  const int tid = threadIdx.x;
  if (tid < 9) {
    cell[tid] = nextCell[tid];
    virial9[tid] = 0.0;
  }
  if (tid < 6) eta[tid] = nextEta[tid];
}

__global__ void kNphCommitBuildCellAndClearFlags(const double* cell, double* buildCell, double* pruneCell,
                                                 int* needsRebuild, int* needsPrune) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int reb = *needsRebuild;
    const int prn = *needsPrune;
    if (reb != 0) {
      for (int k = 0; k < 9; ++k) buildCell[k] = cell[k];
      *needsRebuild = 0;
    }
    if (reb != 0 || prn != 0) {
      for (int k = 0; k < 9; ++k) pruneCell[k] = cell[k];
      *needsPrune = 0;
    }
  }
}

__global__ void __launch_bounds__(128) kNphStage2HalfKickAndReduce(
    int nAtoms, double halfDtFs, double halfDtAccel, double nuReal, double mvv2e,
    const double* eta, const double* mass,
    const double* fx, const double* fy, const double* fz,
    double* velX, double* velY, double* velZ,
    double* nphPartials9) {
  __shared__ double sEta[6];
  __shared__ double sWarp[4 * 9];
  if (threadIdx.x < 6) sEta[threadIdx.x] = eta[threadIdx.x];
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const double traceEta = (sEta[0] + sEta[1] + sEta[2]) / nuReal;

  double kxx = 0.0, kyy = 0.0, kzz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
  double px = 0.0, py = 0.0, pz = 0.0;
  if (slot < nAtoms) {
    const double m = mass[slot];
    const double invM = 1.0 / m;
    double vx = velX[slot], vy = velY[slot], vz = velZ[slot];
    const double dampX = (sEta[0] + traceEta) * vx + sEta[3] * vy + sEta[4] * vz;
    const double dampY = (sEta[1] + traceEta) * vy + sEta[5] * vz;
    const double dampZ = (sEta[2] + traceEta) * vz;
    vx += halfDtAccel * invM * fx[slot] - halfDtFs * dampX;
    vy += halfDtAccel * invM * fy[slot] - halfDtFs * dampY;
    vz += halfDtAccel * invM * fz[slot] - halfDtFs * dampZ;
    velX[slot] = vx;
    velY[slot] = vy;
    velZ[slot] = vz;

    const double me = m * mvv2e;
    kxx = me * vx * vx;
    kyy = me * vy * vy;
    kzz = me * vz * vz;
    kxy = me * vx * vy;
    kxz = me * vx * vz;
    kyz = me * vy * vz;
    px = m * vx;
    py = m * vy;
    pz = m * vz;
  }

  double vals[9] = {kxx, kyy, kzz, kxy, kxz, kyz, px, py, pz};
  #pragma unroll
  for (int q = 0; q < 9; ++q) {
    vals[q] = dWarpReduceSum(vals[q]);
  }
  if (lane == 0) {
    const int base = 9 * wid;
    #pragma unroll
    for (int q = 0; q < 9; ++q) sWarp[base + q] = vals[q];
  }
  __syncthreads();
  if (threadIdx.x < 9) {
    const int q = (int)threadIdx.x;
    nphPartials9[9 * blockIdx.x + q] =
        (sWarp[0 * 9 + q] + sWarp[1 * 9 + q]) + (sWarp[2 * 9 + q] + sWarp[3 * 9 + q]);
  }
}

__global__ void __launch_bounds__(128) kNphStage3Baro2AndRemoveVcm(
    int nAtoms, int numBlocks, int baroMode, double halfDtFs, double nuReal, double barostatMassW,
    double pExtKcalA3, double totalMassU,
    const double* cell, const double* eta, double* nextEta,
    const double* virial9, const double* nphPartials9,
    const double* mass, double* velX, double* velY, double* velZ,
    double* postMv2After, const GPUNphStepInput* stepInputs, const int* stepCursor,
    GPUNphStepInput* latchedStep) {
  __shared__ double sVcm[3];
  __shared__ double sWarp4[4];

  if (threadIdx.x == 0) {
    double sum[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < numBlocks; ++b) {
      #pragma unroll
      for (int q = 0; q < 9; ++q) sum[q] += nphPartials9[9 * b + q];
    }
    sVcm[0] = sum[6] / totalMassU;
    sVcm[1] = sum[7] / totalMassU;
    sVcm[2] = sum[8] / totalMassU;

    if (blockIdx.x == 0) {
      const double traceKE = sum[0] + sum[1] + sum[2];
      const double mtkMeasure = (2.0 * traceKE) / nuReal;
      const double vol = cell[3] * cell[4] * cell[5];
      const double pv = pExtKcalA3 * vol;
      double baroF2[6] = {
          (virial9[0] + sum[0] - pv) + mtkMeasure,
          (virial9[4] + sum[1] - pv) + mtkMeasure,
          (virial9[8] + sum[2] - pv) + mtkMeasure,
          0.5 * (virial9[1] + virial9[3]) + sum[3],
          0.5 * (virial9[2] + virial9[6]) + sum[4],
          0.5 * (virial9[5] + virial9[7]) + sum[5]};
      if (baroMode == 2) {
        const double fIso = (baroF2[0] + baroF2[1] + baroF2[2]) / 3.0;
        baroF2[0] = fIso; baroF2[1] = fIso; baroF2[2] = fIso;
        baroF2[3] = 0.0; baroF2[4] = 0.0; baroF2[5] = 0.0;
      } else if (baroMode == 1) {
        baroF2[3] = 0.0; baroF2[4] = 0.0; baroF2[5] = 0.0;
      }
      const double etaStep = halfDtFs / barostatMassW;
      for (int k = 0; k < 6; ++k) {
        nextEta[k] = (baroMode >= 1 && k >= 3) ? 0.0 : (eta[k] + etaStep * baroF2[k]);
      }
      if (baroMode == 2) {
        const double eIso = (nextEta[0] + nextEta[1] + nextEta[2]) / 3.0;
        nextEta[0] = eIso; nextEta[1] = eIso; nextEta[2] = eIso;
      }
      *latchedStep = stepInputs[*stepCursor];
    }
  }
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  double locMv2After = 0.0;
  if (slot < nAtoms) {
    const double vx = velX[slot] - sVcm[0];
    const double vy = velY[slot] - sVcm[1];
    const double vz = velZ[slot] - sVcm[2];
    velX[slot] = vx;
    velY[slot] = vy;
    velZ[slot] = vz;
    locMv2After = mass[slot] * (vx * vx + vy * vy + vz * vz);
  }
  const double bMv2 = dBlockReduceSum128ToTid0(locMv2After, sWarp4);
  if (threadIdx.x == 0) {
    postMv2After[blockIdx.x] = bMv2;
  }
}

__global__ void __launch_bounds__(128) kNphStage4CsvrAndSample(
    int nAtoms, int numBlocks,
    double nuReal, double boltz, double mvv2e, double csvrA, double csvrTargetK,
    const double* cell, double* eta, const double* nextEta,
    const GPUNphStepInput* latchedStep, int* stepCursor,
    const double* nphPartials9, const double* postMv2After, const double* energyTerms,
    double* velX, double* velY, double* velZ,
    GPUNphStepSample* samples, int* errorCode) {
  __shared__ double sVelScale;
  __shared__ double sKeFinal;

  const GPUNphStepInput in = *latchedStep;
  if (threadIdx.x == 0) {
    double traceKEBefore = 0.0;
    double totMv2After = 0.0;
    for (int b = 0; b < numBlocks; ++b) {
      traceKEBefore += nphPartials9[9 * b + 0] + nphPartials9[9 * b + 1] + nphPartials9[9 * b + 2];
      totMv2After += postMv2After[b];
    }
    const double keBefore = 0.5 * traceKEBefore;
    const double keAfter = 0.5 * mvv2e * totMv2After;
    const double momScale = (keBefore > 0.0 && keAfter > 0.0) ? sqrt(keBefore / keAfter) : 1.0;
    const double kineticK = (keBefore > 0.0 && keAfter > 0.0) ? keBefore : keAfter;
    if (!(kineticK > 0.0)) {
      if (blockIdx.x == 0) atomicExch(errorCode, 4);
      sVelScale = 1.0;
      sKeFinal = keAfter;
    } else {
      const double b = ((1.0 - csvrA) * csvrTargetK) / (nuReal * kineticK);
      double alphaSq = csvrA + b * (in.csvrZ * in.csvrZ + in.csvrY) + 2.0 * in.csvrZ * sqrt(csvrA * b);
      if (alphaSq < 0.0) alphaSq = 0.0;
      sVelScale = momScale * sqrt(alphaSq);
      sKeFinal = kineticK * alphaSq;
    }
  }
  __syncthreads();

  const int slot = blockIdx.x * 128 + threadIdx.x;
  if (slot < nAtoms) {
    const double scale = sVelScale;
    velX[slot] *= scale;
    velY[slot] *= scale;
    velZ[slot] *= scale;
  }

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    for (int k = 0; k < 6; ++k) eta[k] = nextEta[k];
    if (in.sampleRecordIdx >= 0 && samples != nullptr) {
      GPUNphStepSample smp;
      smp.peKcalMol =
          energyTerms[0] + energyTerms[1] + energyTerms[2] + energyTerms[3] + energyTerms[4] + energyTerms[5];
      smp.tempK = (2.0 * sKeFinal) / (nuReal * boltz);
      smp.lx = cell[3];
      smp.ly = cell[4];
      smp.lz = cell[5];
      smp.xy = cell[6];
      smp.xz = cell[7];
      smp.yz = cell[8];
      smp.volumeA3 = smp.lx * smp.ly * smp.lz;
      samples[in.sampleRecordIdx] = smp;
    }
    *stepCursor += 1;
  }
}

} // extern "C"
