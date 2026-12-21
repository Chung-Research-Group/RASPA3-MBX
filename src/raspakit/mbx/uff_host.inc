// In a guest sweep each host is a fixed snapshot. The next host kernel changes this
// snapshot explicitly, with full recomputation of the Ewald state on either outcome.
#ifdef RASPA_UFF_CUDA
extern "C" int raspa_uff_gpu_energy(int,const double*,const double*,const double*,const unsigned char*,int,
                                    const int*,const double*,const double*,int,double*) noexcept;
#endif
namespace
{
struct UffVector
{
  double x,y,z;
  double dot(UffVector b) const {return x*b.x+y*b.y+z*b.z;}
  UffVector cross(UffVector v) const {return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
  UffVector unit() const {double s=1/std::sqrt(dot(*this));return {x*s,y*s,z*s};}
};
double evaluateUFF(const System::UffHost& host, const std::vector<double>& p, int target, bool gpu)
{
  const auto n=host.sigma.size();
  const double a=host.box[0],h=host.box[1],c=host.box[2];
  if(gpu)
  {
#ifdef RASPA_UFF_CUDA
    double energy{};
    int error=raspa_uff_gpu_energy(static_cast<int>(n),p.data(),host.sigma.data(),host.epsilon.data(),
               host.skip.data(),static_cast<int>(host.ids.size()/5),host.ids.data(),host.coeff.data(),
               host.box.data(),target,&energy);
    if(error) throw std::runtime_error(std::format("UFF host CUDA error {}",error));
    return energy;
#else
    throw std::runtime_error("Build with -DBUILD_MBX_UFF_CUDA=ON for MBXGPUFrameworkInternal");
#endif
  }
  auto diff=[&](int i,int j)
  {
    UffVector v{p[3*i]-p[3*j],p[3*i+1]-p[3*j+1],p[3*i+2]-p[3*j+2]};
    const double b=std::nearbyint(v.y/h);
    v.y-=b*h; v.x+=.5*a*b; v.x-=a*std::nearbyint(v.x/a); v.z-=c*std::nearbyint(v.z/c);
    return v;
  };
  double result=0;
  for(std::size_t t=0;t<host.ids.size()/5;t++)
  {
    const int *id=host.ids.data()+5*t;
    const int kind=id[0], i=id[1],j=id[2],k=id[3],l=id[4];
    if(target>=0 && i!=target && j!=target && k!=target && l!=target) continue;
    const auto v=diff(i,j);
    const double K=host.coeff[2*t], q=host.coeff[2*t+1];
    if(kind==1){const double r=std::sqrt(v.dot(v))-q;result+=K*r*r;}
    else if(kind==5){
      const double w=v.unit().dot(diff(k,i).cross(diff(l,i)).unit());
      result+=K*(1-std::sqrt(std::max(0.,1-w*w)));
    }else{
      const auto d=diff(k,j);
      if(kind==4){
        const double w=v.cross(d).unit().dot(d.cross(diff(l,k)).unit());
        result+=K*(1+q*(2*w*w-1));
      }else{
        const double w=v.dot(d)/std::sqrt(v.dot(v)*d.dot(d));
        result+=kind==3?K*(w-q)*(w-q):K*(1-w*(4*w*w-3));
      }
    }
  }
  for(int i=target<0?0:target;i<(target<0?int(n):target+1);i++)
    for(int j=0;j<(target<0?i:int(n));j++)
    {
      if(i==j||host.skip[std::size_t(i)*n+j]) continue;
      const auto v=diff(i,j);const double rr=v.dot(v);
      if(rr>=100.) continue;
      double y=host.sigma[i]*host.sigma[j]/rr;
      y=y*y*y;
      result+=4*std::sqrt(host.epsilon[i]*host.epsilon[j])*y*(y-1);
    }
  if(!isFiniteDouble(result)) throw std::runtime_error("Nonfinite UFF host energy");
  return result;
}
std::vector<double> uffPositions(const System& s)
{
  auto atoms=s.spanOfFrameworkAtoms(); std::vector<double> p;
  p.reserve(3*atoms.size());
  for(auto i:s.uffHost->map){
    auto v=atoms[i].position;
    p.insert(p.end(),{v.x,v.y,v.z});
  }
  return p;
}
}
void System::configureUFFHost(const std::string& file,bool gpu,std::size_t steps,double amplitude,bool verify,std::size_t mdSteps,double dtFs)
{
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Incompatible UFF topology, host coordinates or fixed cell");};
  std::ifstream in(file);std::size_t n{},m{};std::vector<bool> assigned;
  auto data=std::make_shared<UffHost>();
  auto& u=*data;u.gpu=gpu;u.steps=steps;u.amplitude=amplitude;u.verify=verify;
  u.mdSteps=mdSteps;u.dtFs=dtFs;
  require((!mdSteps && dtFs==0.) || (gpu && mdSteps>0 && mdSteps<=256 && dtFs>0. && dtFs<=1.0));
  in>>n>>u.box[0]>>u.box[1]>>u.box[2];
  const auto atoms=spanOfFrameworkAtoms();
  require(in && n>0 && n==atoms.size() && n<=16384 && steps>0 && steps<=10*n && amplitude>0 && amplitude<=0.25);
  const auto shape=mbxHost().cell;
  const std::array<double,9> expected={u.box[0],0,0,-.5*u.box[0],u.box[1],0,0,0,u.box[2]};
  for(int i=0;i<9;i++) require(std::abs(shape[i]-expected[i])<1e-6);
  require(u.box[0]>20 && u.box[1]>20 && u.box[2]>20);
  assigned.resize(n);u.skip.resize(n*n);
  for(std::size_t i=0;i<n;i++)
  {
    int type{};double3 r{}; double q{},s{},e{};
    in>>type>>r.x>>r.y>>r.z>>q>>s>>e;
    require(in&&type>=0&&s>0&&e>=0);
    std::size_t j=0;
    for(;j<n;j++)if(!assigned[j]&&std::abs(atoms[j].charge-q)<1e-7)
    {
      const double3 d=simulationBox.applyPeriodicBoundaryConditions(atoms[j].position-r);
      if(double3::dot(d,d)<1e-10) break;
    }
    if(j==n) throw std::runtime_error(std::format("UFF atom {} not matched to CIF by position and charge",i));
    if(u.mdSteps){
      double mass=forceField.pseudoAtoms[static_cast<std::size_t>(atoms[j].type)].mass;
      require(isFiniteDouble(mass)&&mass>0.);u.mass.push_back(mass);
    }
    assigned[j]=true;u.map.push_back(j);u.sigma.push_back(s);u.epsilon.push_back(e);
  }
  in>>m; require(in&&m<=n*(n-1)/2);
  for(std::size_t t=0;t<m;t++){
    std::size_t i{},j{};in>>i>>j;require(in&&i<n&&j<n&&i!=j&&!u.skip[i*n+j]);u.skip[i*n+j]=u.skip[j*n+i]=1;
  }
  in>>m;require(in&&m>0&&m<=256*n);
  for(std::size_t t=0;t<m;t++){
    int kind{},a[4]{};double K{},p{};
    in>>kind>>a[0]>>a[1]>>a[2]>>a[3]>>K>>p;
    require(in&&kind>=1&&kind<=5&&K>0&&isFiniteDouble(p));
    u.ids.push_back(kind);
    for(int j=0;j<4;j++){
      require(j<(kind==1?2:kind<=3?3:4)?(a[j]>=0&&a[j]<int(n)):a[j]==-1);
      u.ids.push_back(a[j]);
    }
    u.coeff.insert(u.coeff.end(),{K,p});
  }
  std::string extra; require(!(in>>extra));
  uffHost=std::move(data);
  auto xyz=uffPositions(*this);
  const double e=evaluateUFF(u,xyz,-1,gpu);
  const double cpu=evaluateUFF(u,xyz,-1,false);
  double error=std::abs(cpu-e);
  for(int id:{0,int(n/2),int(n-1)}){
    const double prev=evaluateUFF(u,xyz,id,gpu);
    double was=xyz[3*id];xyz[3*id]+=.031;
    const double delta=evaluateUFF(u,xyz,id,gpu)-prev;
    error=std::max(error,std::abs(evaluateUFF(u,xyz,-1,false)-cpu-delta));xyz[3*id]=was;
  }
  std::println(std::cout,"UFF_CHECK n={} gpu={} energy={:.15g} max_error={:.9g}",n,gpu,e,error);
  if(!(error<1.e-7)) throw std::runtime_error("UFF CPU/GPU or local/full energy check failed");
}

double System::uffInternalEnergy() const
{
  return uffHost?evaluateUFF(*uffHost,uffPositions(*this),-1,uffHost->gpu)/Units::EnergyToKCalPerMol:0.0;
}

#include "uff_hmc.inc"
void System::sampleUFFHost(RandomNumber& rng,std::size_t cycle,bool production)
{
  const auto& u=*uffHost;
  if(std::ranges::any_of(interpolationGrids,[](const auto& v){return v.has_value();}))
    throw std::runtime_error("Fixed host interpolation grids cannot be used for UFF MC");
  endMBXTrialWindow();
  const std::size_t repeats=(u.mdSteps && production)?u.steps:1;
  // No intermediate GCMC proposal consumes the classical Ewald arrays.
  // The MBX target still sees the full displaced host on every attempt.
  const bool defer=uffDeferEwald && u.mdSteps;
  const bool lazyBare=uffDeferBare && u.mdSteps && mbxBlockUsesHostField() &&
     !mbx.acceleration.espValidationEvery && !mbx.blockGuestEwaldActive &&
     components.size()==1 && (components[0].name=="co2" || components[0].name=="co2cm590") &&
     MBXEngine::supportsClusterDefault(mbx.settings,mbxHost(),true,components[0].name=="co2cm590");
  bool changed=false;
  auto rebuildReference=[&](){
    precomputeTotalRigidEnergy();
    const auto host=spanOfFrameworkAtoms();
    const auto guests=spanOfMoleculeAtoms();
    (void)Interactions::computeEwaldFourierEnergy(eik_x, eik_y, eik_z, eik_xy, fixedFrameworkStoredEik, storedEik,
                                                forceField, simulationBox, components, numberOfMoleculesPerComponent,
                                                guests, netChargeFramework, framework, host);
  };
  using ClockHMC=std::chrono::steady_clock;
  auto tick=ClockHMC::now();
  auto lap=[&](){const auto now=ClockHMC::now();
    const double ms=std::chrono::duration<double,std::milli>(now-tick).count();tick=now;return ms;};
  std::ofstream perf;
  if(u.mdSteps && u.verify){
    perf.open("uff-perf.csv",std::ios::app);
    if(perf.tellp()==0)perf<<"phase,cycle,keep,integrate_ms,extra_uff_ms,trial_ms,rollback_ms,verify_ms,finalize_ms,deferred_bare\n";
  }
  for(std::size_t sub=0;sub<repeats;++sub){
  tick=ClockHMC::now();
  double integrateMS=0.,extraMS=0.,trialMS=0.,rollbackMS=0.,verifyMS=0.;
  const double oldBare=mbx.frameworkPermanentEnergy;
  const auto prevMol=moleculeData;
  auto guests=spanOfMoleculeAtoms();
  const std::vector<Atom> prevGas(guests.begin(),guests.end());
  auto restoreGuests=[&](){
    std::copy(prevMol.begin(),prevMol.end(),moleculeData.begin());
    std::copy(prevGas.begin(),prevGas.end(),spanOfMoleculeAtoms().begin());
  };
  auto atoms=spanOfFrameworkAtoms();
  auto p=uffPositions(*this); const auto old=p;
  const auto was=runningEnergies;
  const double conv=Units::EnergyToKCalPerMol;
  const double initial=was.frameworkInternal*conv;
  double inner=0.;std::size_t accepted=0;
  // K is a random-scan MH kernel for the UFF host alone. A fixed power K^m is
  // reversible. Correct once for all other terms at the endpoint of K^m.
  UffHmcInfo md{};
  const bool hmc=u.mdSteps>0;
  if(hmc) {
    try{
        md=uffProposal(u,rng,beta,*this,p,cycle==1&&sub==0,u.verify && cycle%100==0 && sub==0,uffGPUIntegrate);
        if(cycle==1||cycle%100==0)checkCartesianPositions();
      }catch(...){restoreGuests();throw;}
    integrateMS=lap();
    if(!uffReuseEnergy)inner=evaluateUFF(u,p,-1,u.gpu)-initial;
    extraMS=lap();
  }
  else for(std::size_t step=0;step<u.steps;step++)
  {
    const int i=std::min(int(rng.uniform()*u.map.size()),int(u.map.size()-1));
    const double prev=evaluateUFF(u,p,i,u.gpu);
    double save[3];for(int k=0;k<3;k++){save[k]=p[3*i+k];p[3*i+k]+=u.amplitude*(2*rng.uniform()-1);}
    const double du=evaluateUFF(u,p,i,u.gpu)-prev;
    if(std::log(rng.uniform()) < -beta*du/conv){inner+=du;++accepted;}
    else for(int k=0;k<3;k++)p[3*i+k]=save[k];
  }
  auto setPositions=[&](const std::vector<double>& coords)
  {
    for(std::size_t i=0;i<u.map.size();i++){
      const auto j=u.map[i];
      atoms[j].position=double3(coords[3*i],coords[3*i+1],coords[3*i+2]);
      framework->atoms[j].position=atoms[j].position;
    }
      invalidateCellList();invalidateFrameworkCellList();
  };
  auto refresh=[&](const std::vector<double>& coords,bool* overlap,bool full=false)
  {
    setPositions(coords);
    // synchronize() compares both charges and coordinates and invalidates
    // the field, sites and memo. Keep storage, never trial energies.
    if(uffKeepSlots && lazyBare && !full) mbx.engine.forgetEnergies();
    else mbx.engine.clear();
    if(!defer)precomputeTotalRigidEnergy();
    // Field mode adds only the external potential contribution. The
    // NaN guard makes any accidental Charges subtraction fail closed.
    if(lazyBare && !full)mbx.frameworkPermanentEnergy=std::numeric_limits<double>::quiet_NaN();
    else refreshMBXFrameworkEnergy();
    return computeMBXEnergies(overlap,{},defer,uffGPUHostGuest && !full,
          u.verify && sub==0 && (cycle<=3 || cycle%50==0));
  };
  bool overlap=false,keep=false;
  double err=0.,correction=0.,replay=0.;
  try
  {
    auto trial=refresh(p,&overlap);
    trialMS=lap();
    if(hmc && uffReuseEnergy){
      inner=trial.frameworkInternal*conv-initial;
      if(u.verify && sub==0 && (cycle<=3 || cycle%50==0) &&
         !(std::abs(trial.frameworkInternal*conv-evaluateUFF(u,p,-1,false))<1.e-7))
        throw std::runtime_error("Joint HMC trial UFF mismatch");
    }
    err=std::abs(trial.frameworkInternal*conv-initial-inner);
    if(!(err<1.e-7)) throw std::runtime_error("UFF incremental mismatch");
    if(!overlap){
      correction=(trial.potentialEnergy()-was.potentialEnergy())*conv + (hmc?md.dK:-inner);
      if(!isFiniteDouble(correction)) throw std::runtime_error("Nonfinite UFF correction");
      keep=std::log(rng.uniform()) < -beta*correction/conv;
    }
    if(keep){runningEnergies=trial;changed=true;}
    else{
      restoreGuests();
      if(uffRollback && hmc){
        // Restore BOTH atom arrays, the complete molecular records and the
        // accepted energy. Discard all displaced-host device and thread state.
        setPositions(old);
        if(uffKeepSlots && lazyBare)mbx.engine.forgetEnergies();else mbx.engine.clear();
        runningEnergies=was;
        mbx.frameworkPermanentEnergy=oldBare;
        if(!defer)rebuildReference();
      }else runningEnergies=refresh(old,nullptr);
      replay=std::abs((runningEnergies.potentialEnergy()-was.potentialEnergy())*conv);
    }
    rollbackMS=lap();
    if(u.verify && (cycle<=3 || cycle%50==0)){
      const auto current=keep?p:old;
      replay=std::max(replay,std::abs(evaluateUFF(u,current,-1,false)-runningEnergies.frameworkInternal*conv));
      const auto fresh=refresh(current,nullptr,true);
      replay=std::max(replay,std::abs((fresh.potentialEnergy()-runningEnergies.potentialEnergy())*conv));
    }
    if(!(replay<1e-6)) throw std::runtime_error("UFF/MBX retained state mismatch");
    verifyMS=lap();
    if(sub+1==repeats){
      if(changed && defer)rebuildReference();
      if(lazyBare && !isFiniteDouble(mbx.frameworkPermanentEnergy)){
        if(uffKeepSlots && lazyBare)mbx.engine.forgetEnergies();else mbx.engine.clear();
        refreshMBXFrameworkEnergy();
      }
      if(!isFiniteDouble(mbx.frameworkPermanentEnergy))throw std::runtime_error("Unrestored bare host energy");
    }
    const double finalizeMS=lap();
    if(perf.is_open())
      perf<<std::setprecision(12)<<(production?"prod":"eq")<<','<<cycle<<','<<keep<<','<<integrateMS<<','<<extraMS<<','
          <<trialMS<<','<<rollbackMS<<','<<verifyMS<<','<<finalizeMS<<','<<lazyBare<<'\n';
  }catch(...){restoreGuests();runningEnergies=refresh(old,nullptr,true);if(defer)rebuildReference();throw;}
  if(hmc){
    std::ofstream trace("uff-hmc.csv",std::ios::app);
    if(trace.tellp()==0)trace<<"phase,cycle,N,MD_steps,dt_fs,keep,overlap,draw_T_K,rms_trial_A,dUFF_kcal,dK_kcal,dH_kcal,reverse_x_A,reverse_v_A_ps,fd_force_error,Uff_kcal_mol,HG_kcal_mol,MBX_kcal_mol,local_error,replay_error,attempt,com_rms_A,axis_rms_rad,guest_reverse_A,guest_reverse_v,dKguest_kcal,pair_force_FD\n";
    trace<<std::setprecision(16)<<(production?"prod":"eq")<<','<<cycle<<','<<numberOfIntegerMolecules()<<','
         <<u.mdSteps<<','<<u.dtFs<<','<<keep<<','<<overlap<<','<<md.temperature<<','<<md.rms<<','<<inner<<','<<md.dK<<',';
    if(!overlap)trace<<correction;
    trace<<','<<md.revX<<','<<md.revV<<','<<md.fdError<<','<<runningEnergies.frameworkInternal*conv<<','<<runningEnergies.frameworkMoleculeVDW*conv<<','<<runningEnergies.mbxEnergy*conv<<','<<err<<','<<replay<<','<<sub+1<<','<<md.guestRMS<<','<<md.rotRMS<<','<<md.revG<<','<<md.revGV<<','<<md.dKg<<','<<md.pairFD<<'\n';
    if(!trace)throw std::runtime_error("UFF HMC trace write failed");
  } else {
  std::ofstream log("uff-host.csv",std::ios::app);
  if(log.tellp()==0)log<<"phase,cycle,N,attempts,inner,keep,overlap,Uff_kcal_mol,HG_kcal_mol,MBX_kcal_mol,dUcorr_kcal_mol,local_error,replay_error\n";
  log<<std::setprecision(16)<<(production?"prod":"eq")<<','<<cycle<<','<<numberOfIntegerMolecules()<<','
     <<u.steps<<','<<accepted<<','<<keep<<','<<overlap<<','<<runningEnergies.frameworkInternal*conv<<','
     <<runningEnergies.frameworkMoleculeVDW*conv<<','<<runningEnergies.mbxEnergy*conv<<','<<correction<<','<<err<<','<<replay<<'\n';
  if(!log)throw std::runtime_error("UFF trace write failed");
  }
  if(sub+1==repeats && (cycle==1||cycle%10==0)){
    std::ofstream frame("uff-host.xyz",std::ios::app);
    frame<<atoms.size()<<'\n'<<(production?"prod":"eq")<<" cycle="<<cycle<<" N="<<numberOfIntegerMolecules()<<'\n';
    frame<<std::setprecision(16);
    for(auto j:u.map){const auto& r=atoms[j].position;frame<<forceField.pseudoAtoms[atoms[j].type].name<<' '<<r.x<<' '<<r.y<<' '<<r.z<<'\n';}
    if(!frame)throw std::runtime_error("UFF coordinates write failed");
  }
}

}
