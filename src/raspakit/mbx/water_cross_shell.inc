// Optional fixed-loading water calculations. The 10 A core and the HMC guide stay unchanged.
// Evaluate every image in [10,14) A in the target, including a second image of the same site.
// The analytical tail replaces the 10 A tail; the two tails must never be summed.
namespace
{
bool useWaterCrossShell()
{
  const char* value = std::getenv("RASPA_MOF303_CROSS_LJ_CUTOFF");
  if (!value) return false;
  if (std::string_view(value) != "14") throw std::invalid_argument("RASPA_MOF303_CROSS_LJ_CUTOFF must be 14 or unset");
  return true;
}

struct WaterCrossShell
{
  const ForceField& ff;
  const SimulationBox& box;
  std::span<const Atom> host;
  std::array<std::size_t, 3> types{};

  explicit WaterCrossShell(const System& sys)
      : ff(sys.forceField), box(sys.simulationBox), host(sys.spanOfFrameworkAtoms())
  {
    if (!sys.tmmc.doTMMC || sys.tmmc.joint || sys.tmmc.lambdaChain() ||
        sys.tmmc.minMacrostate != sys.tmmc.maxMacrostate || !sys.uffHost || !sys.uffHost->mdSteps || !sys.framework ||
        host.empty() || sys.components.size() != 1 || sys.components[0].name != "h2o" || !sys.components[0].rigid ||
        sys.components[0].hasFractionalMolecule || sys.components[0].atoms.size() != 3)
      throw std::invalid_argument("14 A host-water LJ requires fixed-N water TMMC with framework HMC");

    const auto& c = box.cell;
    const auto widths = box.perpendicularWidths();
    if (ff.cutOffFrameworkVDW != 10. || ff.cutOffFrameworkVDWAutomatic ||
        ff.truncationMethod != ForceField::TruncationMethod::Truncated || !ff.orientationRows.empty() ||
        !(c.ax > 20. && c.by > 20. && c.cz > 20. && widths.x > 20. && widths.y > 20. && widths.z > 20.) ||
        std::abs(c.ay) + std::abs(c.az) + std::abs(c.bz) > 1.e-8)
      throw std::invalid_argument("14 A host-water LJ requires an unshifted 10 A core and reduced triangular cell");

    for (std::size_t i = 0; i < 3; ++i) types[i] = sys.components[0].atoms[i].type;
  }

  // Validate the site model even at N=0. The ordinary 10 A path already handles all core pairs.
  void validatePairs() const
  {
    if (ff.tailCorrections.size() != ff.numberOfPseudoAtoms * ff.numberOfPseudoAtoms)
      throw std::invalid_argument("Missing host-water tail flags");
    for (const auto& h : host)
    {
      if (h.type >= ff.numberOfPseudoAtoms || h.scalingVDW != 1.)
        throw std::invalid_argument("Expected fully coupled framework sites");
      for (std::size_t k = 0; k < types.size(); ++k)
      {
        const auto t = types[k];
        if (t >= ff.numberOfPseudoAtoms || ff.pseudoAtoms[t].atomicNumber != (k ? 1 : 8))
          throw std::invalid_argument("Expected an O,H,H water molecule");
        const auto& p = ff(t, h.type);
        if (p.type == VDWParameters::Type::None) continue;
        if (p.type != VDWParameters::Type::LennardJones || p.shift != 0. || (k && p.parameters.x != 0.))
          throw std::invalid_argument("Only unshifted oxygen LJ and noninteracting water hydrogen sites are supported");
      }
    }
  }

  double tailPerWater() const
  {
    constexpr double inv3 = 1. / (14. * 14. * 14.);
    double sum = 0.;
    for (const auto& h : host)
    {
      if (!ff.tailCorrections[types[0] * ff.numberOfPseudoAtoms + h.type]) continue;
      const auto& p = ff(types[0], h.type);
      if (p.type == VDWParameters::Type::None || p.parameters.x == 0.) continue;
      const double s2 = p.parameters.y * p.parameters.y, s6 = s2 * s2 * s2;
      sum += p.parameters.x * s6 * inv3 * (s6 * inv3 * inv3 / 3. - 1.);
    }
    return (16. * std::numbers::pi / 3.) * sum / box.volume;
  }

  // Both the MC endpoint and the production averages start with the 10 A core.
  // The latter already contain its tail, which must be replaced even for zero occupancy.
  void applyToCore(std::span<const Atom> water, double& vdw, double& tail) const
  {
    validatePairs();
    vdw += energy(water);
    tail = tailPerWater() * double(water.size() / 3);
  }

  double energy(std::span<const Atom> water) const
  {
    if (water.size() % 3 != 0) throw std::invalid_argument("Incomplete water molecule in LJ shell");
    const auto& c = box.cell;
    const double ix = 1. / c.ax, iy = 1. / c.by, iz = 1. / c.cz;
    double sum = 0.;
    for (std::size_t m = 0; m < water.size(); m += 3)
    {
      for (std::size_t k = 0; k < 3; ++k)
        if (water[m + k].type != types[k] || water[m + k].scalingVDW != 1.)
          throw std::invalid_argument("Expected complete, fully coupled O,H,H trial sites");
      for (const auto& h : host)
      {
        const auto& p = ff(types[0], h.type);
        if (p.type == VDWParameters::Type::None || p.parameters.x == 0.) continue;
        const auto d = water[m].position - h.position;
        const double k = std::nearbyint(d.z * iz), z = d.z - k * c.cz;
        // The three diagonal spacings exceed 20 A. Only the closest and next-closest
        // layer in each direction can intersect the 14 A sphere.
        for (int iz2 = 0; iz2 < 2; ++iz2)
        {
          const double dk = iz2 ? (z < 0. ? -1. : 1.) : 0.;
          const double dz = z - dk * c.cz;
          if (dz * dz >= 196.) continue;
          const double yy = d.y - (k + dk) * c.cy, j = std::nearbyint(yy * iy), y = yy - j * c.by;
          for (int iy2 = 0; iy2 < 2; ++iy2)
          {
            const double dj = iy2 ? (y < 0. ? -1. : 1.) : 0.;
            const double dy = y - dj * c.by, yz = dy * dy + dz * dz;
            if (yz >= 196.) continue;
            const double xx = d.x - (k + dk) * c.cx - (j + dj) * c.bx;
            const double x = std::abs(xx - std::nearbyint(xx * ix) * c.ax);
            auto add = [&](double dx)
            {
              const double r2 = dx * dx + yz;
              if (r2 >= 100. && r2 < 196.)
              {
                const double sr2 = p.parameters.y * p.parameters.y / r2, sr6 = sr2 * sr2 * sr2;
                sum += 4. * p.parameters.x * sr6 * (sr6 - 1.);
              }
            };
            add(x);
            add(c.ax - x);
          }
        }
      }
    }
    return sum;
  }
};
}  // namespace
