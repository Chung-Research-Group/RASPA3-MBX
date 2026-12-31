// Build against the updated MBX CUDA companion, or link the water and PME objects directly.
// A uniform external field lets us check the split by differentiating the polarization energy.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "../guest_pme_cuda.h"
extern "C" double* mbx_gpu_water_exchange_field_split(double*) noexcept;

int main()
{
  constexpr int n = 33;
  constexpr double box[]{24, 0, 0, 0, 24, 0, 0, 0, 24}, inv[]{1. / 24, 0, 0, 0, 1. / 24, 0, 0, 0, 1. / 24};
  constexpr int mesh[]{24, 24, 24};
  std::vector<double> xyz, q, pol, factor, phi, field, influence(13 * 24 * 24, 1.e-4);
  influence[0] = 0;
  for (int m = 0; m < n; ++m)
  {
    const double x = 2 + 4.1 * (m % 5), y = 2 + 4.1 * ((m / 5) % 5), z = 2 + 4.1 * (m / 25);
    auto add = [&](double dx, double dy, double charge, double a)
    {
      xyz.insert(xyz.end(), {x + dx, y + dy, z});
      q.push_back(charge);
      pol.push_back(a);
      factor.push_back(0.9);
    };
    add(0, 0, 0, 0.4);
    add(.957, 0, .5, .2);
    add(-.24, .926, .5, .2);
    add(.09, .12, -1., 0);
  }
  auto solve = [&](double lambda, double* parts)
  {
    phi.clear();
    field.clear();
    for (std::size_t i = 0; i < q.size(); ++i)
    {
      phi.push_back(lambda * .001 * xyz[3 * i]);
      field.insert(field.end(), {-.001 * lambda, 0., 0.});
    }
    double perm, ext, ind, res;
    int iterations;
    auto old = mbx_gpu_water_exchange_field_split(parts);
    mbx_full_water_framework(n, xyz.data(), q.data(), pol.data(), factor.data(), box, inv, phi.data(), field.data(),
                             mesh, influence.data(), 6, 9., .23, .4, std::tgamma(.75), 332.06371, 1.e-24, 100, 1, &perm,
                             &ext, &ind, &iterations, &res);
    if (mbx_gpu_water_exchange_field_split(old) != parts) throw std::runtime_error("scope restore");
    return ind;
  };
  double parts[2]{};
  const double base = solve(1, nullptr), traced = solve(1, parts);
  // U_ind = -mu.E/2. For a converged linear response, dU/dlambda = -mu.E_host.
  const double h = .01, expected = (solve(1 + h, nullptr) - solve(1 - h, nullptr)) / (4 * h);
  std::printf("GPU induction %.12g, observer change %.4g, host %.12g, half derivative %.12g, error %.4g\n", base,
              traced - base, parts[0], expected, parts[0] - expected);
  if (!(std::abs(expected) > 1.e-7 && std::abs(base - traced) < 1.e-9 && std::abs(expected - parts[0]) < 1.e-8 &&
        parts[1] == 0.))
    throw std::runtime_error("invalid attribution");
  solve(0, parts);
  if (parts[0] != 0. || parts[1] != 0.) throw std::runtime_error("zero field");
}
