// Whole-molecule correction to target energies, never the classical reference.
// Supply a full triatomic molecule ordered center, terminal, terminal.
// The HMC radial guide omits this force; the exact endpoint includes this term.
#define ORIENTATION_KERNEL_IMPORT_STD
#include "orientation_kernel.hpp"
#undef ORIENTATION_KERNEL_IMPORT_STD
namespace
{
double frameworkOrientation(const ForceField& ff, const SimulationBox& box, std::span<const Atom> host,
                            std::span<const Atom> gas, std::span<AtomDynamics> derivatives = {},
                            double3x3* strain = nullptr, RunningEnergy::HGValues* parts = nullptr)
{
  if (ff.orientationRows.empty() || gas.empty()) return 0.0;
  if (gas.size()%3 || (strain && derivatives.size()!=gas.size()))
    throw std::runtime_error("Incomplete guest in framework orientation calculation");
  using namespace OrientationKernel;
  struct Basis
  {
    std::optional<AngularMorse> morse;
    std::vector<Gaussian> radial;
    double rmax2{};
  };
  std::vector<Basis> byType(ff.pseudoAtoms.size());
  for (const auto& row : ff.orientationRows)
  {
    const auto& p = row.p;
    auto& table = byType.at(row.host);
    if (row.angular)
      table.morse = AngularMorse{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                                 p[10], p[11], p[10] == 0.0 ? 1.0 : p[12], row.switchOn};
    else
    {
      table.radial.push_back({p[0],p[1],p[2],p[3],p[4]});
      table.rmax2 = std::max(table.rmax2,p[4]*p[4]);
    }
  }
  double energy = 0.0;
  const auto& order = ff.orientationRows.front();
  for (std::size_t i=0; i<gas.size(); i+=3)
  {
    const Atom& center = gas[i];
    if (center.type!=order.center || gas[i+1].type!=order.terminal || gas[i+2].type!=order.terminal)
      throw std::runtime_error("Framework orientation requires center, terminal, terminal atom order");
    const auto co1 = box.applyPeriodicBoundaryConditions(center.position-gas[i+1].position);
    const auto co2 = box.applyPeriodicBoundaryConditions(center.position-gas[i+2].position);
    const auto axis = co2-co1;
    for (const auto& site : host)
    {
      const auto& t = byType[site.type];
      if (t.morse)
        for (std::size_t k=1; k<=2; ++k)
        {
          const auto d = box.applyPeriodicBoundaryConditions(site.position-gas[i+k].position);
          const auto b = k==1 ? co1 : co2;
          auto term = angular(d, b, *t.morse, parts ? &(*parts)[RunningEnergy::XMorse] : nullptr,
                              parts ? &(*parts)[RunningEnergy::XLocal] : nullptr);
          energy += term.energy;
          if (strain)
          {
            derivatives[i].gradient += term.second;
            derivatives[i+k].gradient -= term.first+term.second;
            Interactions::accumulateStrainDerivative(*strain,term.first,d);
            Interactions::accumulateStrainDerivative(*strain,term.second,b);
          }
        }
      if (t.radial.empty()) continue;
      const auto r = box.applyPeriodicBoundaryConditions(site.position-center.position);
      if (double3::dot(r,r)>=t.rmax2) continue;
      for (const auto& g : t.radial)
      {
        const auto term = orient(r, axis, g, parts ? &(*parts)[RunningEnergy::LinkRadial] : nullptr,
                                 parts ? &(*parts)[RunningEnergy::LinkP2] : nullptr);
        energy += term.energy;
        if (strain)
        {
          derivatives[i].gradient -= term.first;
          derivatives[i+1].gradient += term.second;
          derivatives[i+2].gradient -= term.second;
          Interactions::accumulateStrainDerivative(*strain,term.first,r);
          Interactions::accumulateStrainDerivative(*strain,term.second,axis);
        }
      }
    }
  }
  return energy;
}
} // namespace
