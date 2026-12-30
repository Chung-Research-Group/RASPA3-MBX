#pragma once
// Incremental triclinic real-space candidate sets for framework water.
// Each source owns one bit in every target bin. Test its actual bin after
// every trial (including rejected moves and atom reordering). Only bin
// crossings change those bits. Distinct sources may share a 32-bit word.
#include "periodic_cell_list.cuh"
#include <cstring>
#include <array>
#include <vector>
namespace periodic_cells {
__device__ inline void markStencil(int cell, Grid g, unsigned* bits, int i, bool add) {
    const int cx=cell/(g.dims[1]*g.dims[2]), cy=cell/g.dims[2]%g.dims[1], cz=cell%g.dims[2];
    const unsigned bit=1u<<(i&31);
    for(int x=-int(g.dims[0]>=3); x<=int(g.dims[0]>=2); ++x)
      for(int y=-int(g.dims[1]>=3); y<=int(g.dims[1]>=2); ++y)
        for(int z=-int(g.dims[2]>=3); z<=int(g.dims[2]>=2); ++z) {
          const int row=(wrapBin(cx+x,g.dims[0])*g.dims[1]+wrapBin(cy+y,g.dims[1]))*g.dims[2]+wrapBin(cz+z,g.dims[2]);
          unsigned* word=bits+row*g.words+(i>>5);
          if(add) atomicOr(word,bit);
          else atomicAnd(word,~bit);
        }
}
static __global__ void updateBins(int n, const double3* xyz, Inverse inv, Grid g,
                                  unsigned* sites, unsigned* bits, unsigned long long* crossings) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const double3 r=xyz[i];
    int index=0;
    for(int k=0;k<3;++k) {
        const double f=inv.h[k]*r.x + inv.h[k+3]*r.y + inv.h[k+6]*r.z;
        index=index*g.dims[k]+binOf(f,g.dims[k]);
    }
    const unsigned old=sites[i];
    if(old==unsigned(index))return;
    markStencil(old,g,bits,i,false);
    markStencil(index,g,bits,i,true);
    sites[i]=index;
    if(crossings)atomicAdd(crossings,1ULL);
}
struct Incremental {
    List base{"WATER_INCREMENTAL_BASE"};
    List reference{"WATER_INCREMENTAL_CHECK"};
    int count{};
    Grid last{};
    double radius{};
    std::array<double,9> previous{};
    bool valid{};
    unsigned long long updates{},checks{},crossings{};
    full_electrostatics::Buffer<unsigned long long> monitor;
    View prepare(int n,const double3* xyz,const double* inverse,double cutoff,double bound) {
        const auto g=gridFor(n,inverse,cutoff,bound);
        const bool increment=valid && n==count && cutoff==radius &&
            std::equal(g.dims,g.dims+3,last.dims) &&
            std::equal(previous.begin(),previous.end(),inverse);
        valid=false;
        View view{};
        static const bool verify=[](){
            const char* v=std::getenv("MBX_VERIFY_INCREMENTAL_CELLS");
            return v && std::strcmp(v,"1")==0;
        }();
        if(!increment) {
            view=base.prepare(n,xyz,inverse,cutoff,bound);
            if(!view.siteBins)return {};
            count=n;last=g;radius=cutoff;std::copy_n(inverse,9,previous.begin());
        } else {
            auto* sites=base.storage.p;
            auto* bits=sites+n+g.count()*g.words;
            Inverse inv;std::copy_n(inverse,9,inv.h);
            if(verify && !monitor.p)monitor.upload(&crossings,1);
            updateBins<<<(n+127)/128,128>>>(n,xyz,inv,g,sites,bits,verify?monitor.p:nullptr);
            full_electrostatics::checkCuda(cudaGetLastError(),"increment periodic cell list");
            ++updates;
            view={sites,bits,g.words};
            if(verify) {
                auto ref=reference.prepare(n,xyz,inverse,cutoff,bound);
                if(!ref.siteBins)throw std::runtime_error("Cell list verification unavailable");
                std::vector<unsigned> a(n+g.count()*g.words),b(a.size());
                auto fetch=[&](View src, std::vector<unsigned>& h) {
                    full_electrostatics::checkCuda(cudaMemcpy(h.data(),src.siteBins,n*sizeof(unsigned),cudaMemcpyDeviceToHost),"verify bins");
                    full_electrostatics::checkCuda(cudaMemcpy(h.data()+n,src.neighbors,g.count()*g.words*sizeof(unsigned),cudaMemcpyDeviceToHost),"verify neighbors");
                };
                fetch(view,a);fetch(ref,b);
                if(a!=b)throw std::runtime_error("Incremental water cell list differs from full rebuild");
                full_electrostatics::checkCuda(cudaMemcpy(&crossings,monitor.p,sizeof(crossings),cudaMemcpyDeviceToHost),"verify crossings");
                ++checks;
            }
        }
        // Committed only after the calling electrostatic evaluation returns successfully.
        return view;
    }
    ~Incremental() {
        if(base.builds||base.fallbacks||updates) {
            const char* v=std::getenv("RASPA_MBX_CACHE_STATS");
            if(v && std::strcmp(v,"1")==0)
              std::fprintf(stderr,"MBX_FRAMEWORK_CELLS builds=%llu updates=%llu checks=%llu verified_crossings=%llu fallbacks=%llu\n",
                           base.builds,updates,checks,crossings,base.fallbacks);
        }
    }
};
} // namespace periodic_cells
