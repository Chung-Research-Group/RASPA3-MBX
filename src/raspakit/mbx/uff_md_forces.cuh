// Included at the end of uff_host_gpu.cu. Units are kcal/mol/angstrom.
// Differentiate the same UFF model used for the endpoint energy, including
// its minimum image convention and exclusions. No atomics: one fixed slot
// per term endpoint, followed by a fixed-order gather for each atom.
#pragma once
namespace {
namespace uff_motion {
__device__ inline Vec plusV(Vec a, Vec b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ inline Vec timesV(Vec v, double s) {return {v.x*s,v.y*s,v.z*s};}
__device__ inline Vec minusV(Vec a, Vec b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}

// Chain rule through unit vectors. ga and gb are gradients, not forces.
__device__ inline void cosineGrad(Vec a, Vec b, double z, double prefactor,
                                  Vec& ga, Vec& gb) {
  const double ia=1./sqrt(a.dot(a)), ib=1./sqrt(b.dot(b));
  const Vec ah=timesV(a,ia), bh=timesV(b,ib);
  ga=timesV(minusV(bh,timesV(ah,z)),prefactor*ia);
  gb=timesV(minusV(ah,timesV(bh,z)),prefactor*ib);
}
__device__ inline void bondedForce(const Host& h, int t, Vec* f) {
  const int* id=h.ids+size_t(t)*5;
  const int kind=id[0],i=id[1],j=id[2],k=id[3],l=id[4];
  const double K=h.coeff[2*t],q=h.coeff[2*t+1];
  const Vec b=h.diff(i,j);
  if(kind==1){
    const double r=sqrt(b.dot(b));
    f[0]=timesV(b,-2.*K*(r-q)/r);
    f[1]=timesV(f[0],-1.);
    return;
  }
  if(kind==5){
    const Vec v=h.diff(k,i),u=h.diff(l,i),normal=v.cross(u);
    const double z=b.unit().dot(normal.unit());
    const double r=1.-z*z;
    // At the exact cusp choose the symmetric zero subgradient. This only
    // defines the proposal, never the acceptance energy.
    const double prefactor=r>0.?K*z/sqrt(r):0.;
    Vec gb,gn;
    cosineGrad(b,normal,z,prefactor,gb,gn);
    const Vec gv=u.cross(gn),gu=gn.cross(v);
    f[0]=minusV(plusV(gv,gu),gb);
    f[1]=gb;
    f[2]=timesV(gv,-1.);
    f[3]=timesV(gu,-1.);
    return;
  }
  const Vec d=h.diff(k,j);
  if(kind==4){
    const Vec e=h.diff(l,k),normal=b.cross(d),second=d.cross(e);
    const double z=normal.unit().dot(second.unit());
    Vec gn,gs;
    cosineGrad(normal,second,z,4.*K*q*z,gn,gs);
    const Vec gb=d.cross(gn),gd=plusV(gn.cross(b),e.cross(gs)),ge=gs.cross(d);
    f[0]=timesV(gb,-1.);
    f[1]=plusV(gb,gd);
    f[2]=minusV(ge,gd);
    f[3]=timesV(ge,-1.);
    return;
  }
  const double z=b.dot(d)/sqrt(b.dot(b)*d.dot(d));
  const double prefactor=(kind==3)?2.*K*(z-q):3.*K*(1.-4.*z*z);
  Vec gb,gd;
  cosineGrad(b,d,z,prefactor,gb,gd);
  f[0]=timesV(gb,-1.);
  f[1]=plusV(gb,gd);
  f[2]=timesV(gd,-1.);
}
__device__ inline Vec pairForce(const Host& h,int i,int j) {
  if(i==j || h.skip[size_t(i)*h.n+j]) return {0.,0.,0.};
  const Vec v=h.diff(i,j);
  const double rr=v.dot(v);
  if(rr>=100.) return {0.,0.,0.};
  const double s=sqrt(h.sig[i]*h.sig[j]);
  double y=s*s/rr;
  y*=y*y;
  return timesV(v,24.*sqrt(h.eps[i]*h.eps[j])*y*(2.*y-1.)/rr);
}

#ifndef UFF_FORCE_HOST_CHECK
__global__ void bondedKernel(Host h,int nt,Vec* endpoint) {
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t<nt) bondedForce(h,t,endpoint+size_t(4)*t);
}
__global__ void gatherKernel(Host h,const Vec* endpoint,const int* offset,
                             const int* incidence,double* force) {
  const int lane=threadIdx.x%32;
  const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(i>=h.n)return; // uniform within each warp
  Vec f{0.,0.,0.};
  for(int k=offset[i]+lane;k<offset[i+1];k+=32)f=plusV(f,endpoint[incidence[k]]);
  for(int j=lane;j<h.n;j+=32)f=plusV(f,pairForce(h,i,j));
  f.x=warpSum(f.x); f.y=warpSum(f.y); f.z=warpSum(f.z);
  if(!lane){force[3*i]=f.x;force[3*i+1]=f.y;force[3*i+2]=f.z;}
}

struct ForceScratch: Scratch {
  Buffer<Vec> endpoint;
  Buffer<int> offset,incidence;
  Buffer<double> force;
  explicit ForceScratch(int id):Scratch(id){}
  ~ForceScratch(){
    int old;
    if(cudaGetDevice(&old)!=cudaSuccess)return;
    if(old!=device && cudaSetDevice(device)!=cudaSuccess)return;
    if(endpoint.ptr) cudaFree(endpoint.ptr);
    if(offset.ptr) cudaFree(offset.ptr);
    if(incidence.ptr) cudaFree(incidence.ptr);
    if(force.ptr) cudaFree(force.ptr);
    if(old!=device) cudaSetDevice(old);
  }
  bool topology(int n,int nt,const int* id){
    if(offset.mirror.size()==size_t(n)+1 && ids.matches(id,5ull*nt))return true;
    std::vector<int> starts(n+1,0);
    for(int t=0;t<nt;t++){
      const int* row=id+size_t(t)*5;
      if(row[0]<1 || row[0]>5)return false;
      const int count=row[0]==1?2:(row[0]<=3?3:4);
      for(int k=1;k<=count;k++){
        if(row[k]<0||row[k]>=n)return false;
        ++starts[row[k]+1];
      }
      for(int k=count+1;k<=4;k++)if(row[k]!=-1)return false;
    }
    for(int i=1;i<=n;i++)starts[i]+=starts[i-1];
    std::vector<int> cursor=starts, list(starts.back());
    for(int t=0;t<nt;t++){
      const int* row=id+size_t(t)*5;
      for(int k=1;k<=4 && row[k]>=0;k++)list[cursor[row[k]]++]=4*t+k-1;
    }
    ids.update(id,5ull*nt);
    offset.update(starts.data(),starts.size());
    incidence.update(list.data(),list.size());
    endpoint.reserve(4ull*nt);
    return true;
  }
};
#endif
} // namespace uff_motion
} // namespace

#ifndef UFF_FORCE_HOST_CHECK
extern "C" int raspa_uff_gpu_force(int n,const double* xyz,const double* sigma,
  const double* epsilon,const unsigned char* skip,int num_terms,const int* ids,
  const double* coeff,const double* box,double* force) noexcept {
  if(n<=0 || n>16384 || num_terms<0 || num_terms>256*n || !xyz || !sigma ||
     !epsilon || !skip || (num_terms && (!ids || !coeff)) || !box || !force)
    return cudaErrorInvalidValue;
  for(int k=0;k<3;k++)if(!(box[k]>0.)||!std::isfinite(box[k]))return cudaErrorInvalidValue;
  thread_local std::unique_ptr<uff_motion::ForceScratch> cache;
  try{
    int device;
    check(cudaGetDevice(&device));
    if(!cache || cache->device!=device)cache=std::make_unique<uff_motion::ForceScratch>(device);
    auto& s=*cache;
    if(!s.topology(n,num_terms,ids))return cudaErrorInvalidValue;
    s.xyz.upload(xyz,3ull*n);
    s.sig.update(sigma,n);
    s.eps.update(epsilon,n);
    s.skip.update(skip,size_t(n)*n);
    s.coeff.update(coeff,2ull*num_terms);
    s.force.reserve(3ull*n);
    Host h{s.xyz.ptr,s.sig.ptr,s.eps.ptr,s.skip.ptr,s.ids.ptr,s.coeff.ptr,box[0],box[1],box[2],n,-1};
    if(num_terms){
      uff_motion::bondedKernel<<<(num_terms+threads-1)/threads,threads>>>(h,num_terms,s.endpoint.ptr);
      check(cudaGetLastError());
    }
    constexpr int atomsPerBlock=threads/32;
    uff_motion::gatherKernel<<<(n+atomsPerBlock-1)/atomsPerBlock,threads>>>(
      h,s.endpoint.ptr,s.offset.ptr,s.incidence.ptr,s.force.ptr);
    check(cudaGetLastError());
    check(cudaMemcpy(force,s.force.ptr,3ull*n*sizeof(double),cudaMemcpyDeviceToHost));
    for(int i=0;i<3*n;i++)if(!std::isfinite(force[i]))return cudaErrorInvalidValue;
    return cudaSuccess;
  }catch(cudaError_t err){
    cache.reset();
    return err;
  }catch(...){
    cache.reset();
    return cudaErrorMemoryAllocation;
  }
}
#endif
