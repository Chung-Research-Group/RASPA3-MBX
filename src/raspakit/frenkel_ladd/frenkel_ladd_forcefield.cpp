module;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#include <cpuid.h>
#include <immintrin.h>
#define RASPA_FL_X86_AVX2_DISPATCH 1
#else
#define RASPA_FL_X86_AVX2_DISPATCH 0
#endif

module frenkel_ladd_forcefield;

import std;

import double3;
import double3x3;
import finite_value;
import frenkel_ladd_analysis;
import int3;
import json;
import simulationbox;

namespace FrenkelLadd
{
namespace
{
std::string stripComment(std::string_view line)
{
  const std::size_t hashPos = line.find('#');
  const std::string_view clean = (hashPos == std::string_view::npos) ? line : line.substr(0, hashPos);
  const std::size_t first = clean.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const std::size_t last = clean.find_last_not_of(" \t\r\n");
  return std::string(clean.substr(first, last - first + 1));
}

std::string trailingComment(std::string_view line)
{
  const std::size_t hashPos = line.find('#');
  if (hashPos == std::string_view::npos) return {};
  const std::string_view comment = line.substr(hashPos + 1);
  const std::size_t first = comment.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const std::size_t last = comment.find_last_not_of(" \t\r\n");
  return std::string(comment.substr(first, last - first + 1));
}

std::vector<std::string> splitWords(const std::string& line)
{
  std::vector<std::string> words;
  std::istringstream iss(line);
  std::string word;
  while (iss >> word)
  {
    words.push_back(std::move(word));
  }
  return words;
}

double parseDoubleChecked(const std::string& token, std::string_view context)
{
  if (token.empty())
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: empty floating-point token in {}", context));
  }
  const char* begin = token.data();
  const char* end = token.data() + token.size();
  if (*begin == '+')
  {
    ++begin;
    if (begin == end || *begin == '+' || *begin == '-')
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: invalid floating-point '{}' in {}", token, context));
    }
  }
  double value = 0.0;
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  const bool underflowToZero =
      (ec == std::errc::result_out_of_range && ptr == end && isFiniteValue(value) && std::abs(value) <= 1.0);
  if (ptr != end || (ec != std::errc{} && !underflowToZero) || !isFiniteValue(value))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: invalid floating-point '{}' in {}", token, context));
  }
  return value;
}

int parseIntChecked(const std::string& token, std::string_view context)
{
  int parsed = 0;
  const char* begin = token.data() + (!token.empty() && token.front() == '+' ? 1 : 0);
  const char* end = token.data() + token.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end)
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: invalid integer '{}' in {}", token, context));
  }
  return parsed;
}

std::size_t parseSizeChecked(const std::string& token, std::string_view context)
{
  if (token.empty() || token.front() == '-')
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: invalid unsigned integer '{}' in {}", token, context));
  }
  std::size_t parsed = 0;
  const char* begin = token.data() + (token.front() == '+' ? 1 : 0);
  const char* end = token.data() + token.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end)
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: invalid unsigned integer '{}' in {}", token, context));
  }
  return parsed;
}

struct CosineDerivatives
{
  double cosAngle{};
  double3 gradU{};
  double3 gradV{};
};

bool cosineWithGradientsNoThrow(const double3& u, const double3& v, CosineDerivatives& out) noexcept
{
  const double lenUSq = u.length_squared();
  const double lenVSq = v.length_squared();
  if (!(lenUSq > 1.0e-20) || !(lenVSq > 1.0e-20)) [[unlikely]]
  {
    return false;
  }
  const double invUV = 1.0 / std::sqrt(lenUSq * lenVSq);
  const double c = std::clamp(double3::dot(u, v) * invUV, -1.0, 1.0);
  const double cOverUSq = c / lenUSq;
  const double cOverVSq = c / lenVSq;
  out = CosineDerivatives{c, invUV * v - cOverUSq * u, invUV * u - cOverVSq * v};
  return true;
}

bool cpuSupportsAvx2AndFma() noexcept
{
#if RASPA_FL_X86_AVX2_DISPATCH
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
  constexpr unsigned int kRequiredLeaf1 = (1u << 27) | (1u << 28) | (1u << 12);  // OSXSAVE | AVX | FMA
  if ((ecx & kRequiredLeaf1) != kRequiredLeaf1) return false;
  unsigned int xcr0Lo = 0;
  unsigned int xcr0Hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr0Lo), "=d"(xcr0Hi) : "c"(0));
  if ((xcr0Lo & 0x6u) != 0x6u) return false;  // XMM + YMM state enabled by OS
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
  return (ebx & (1u << 5)) != 0u;  // AVX2
#else
  return false;
#endif
}

std::uint32_t spreadBits10(std::uint32_t a) noexcept
{
  a &= 0x3FFu;
  a = (a | (a << 16)) & 0x030000FFu;
  a = (a | (a << 8)) & 0x0300F00Fu;
  a = (a | (a << 4)) & 0x030C30C3u;
  a = (a | (a << 2)) & 0x09249249u;
  return a;
}

std::uint32_t mortonCodeUnitCube(double sx, double sy, double sz) noexcept
{
  const auto ix = static_cast<std::uint32_t>(std::clamp(sx * 1024.0, 0.0, 1023.0));
  const auto iy = static_cast<std::uint32_t>(std::clamp(sy * 1024.0, 0.0, 1023.0));
  const auto iz = static_cast<std::uint32_t>(std::clamp(sz * 1024.0, 0.0, 1023.0));
  return spreadBits10(ix) | (spreadBits10(iy) << 1) | (spreadBits10(iz) << 2);
}

struct alignas(32) AlignedDouble4
{
  double v[4]{0.0, 0.0, 0.0, 0.0};
};

alignas(32) constexpr std::uint64_t kAvx2RowMaskBits[16][4] = {
    {0ULL, 0ULL, 0ULL, 0ULL},   {~0ULL, 0ULL, 0ULL, 0ULL},   {0ULL, ~0ULL, 0ULL, 0ULL},   {~0ULL, ~0ULL, 0ULL, 0ULL},
    {0ULL, 0ULL, ~0ULL, 0ULL},  {~0ULL, 0ULL, ~0ULL, 0ULL},  {0ULL, ~0ULL, ~0ULL, 0ULL},  {~0ULL, ~0ULL, ~0ULL, 0ULL},
    {0ULL, 0ULL, 0ULL, ~0ULL},  {~0ULL, 0ULL, 0ULL, ~0ULL},  {0ULL, ~0ULL, 0ULL, ~0ULL},  {~0ULL, ~0ULL, 0ULL, ~0ULL},
    {0ULL, 0ULL, ~0ULL, ~0ULL}, {~0ULL, 0ULL, ~0ULL, ~0ULL}, {0ULL, ~0ULL, ~0ULL, ~0ULL}, {~0ULL, ~0ULL, ~0ULL, ~0ULL}};

std::pair<double, double> chebyshevTnAndDerivativeFast(double c, int n) noexcept
{
  switch (n)
  {
    case 0:
      return {1.0, 0.0};
    case 1:
      return {c, 1.0};
    case 2:
    {
      const double c2 = c * c;
      return {2.0 * c2 - 1.0, 4.0 * c};
    }
    case 3:
    {
      const double c2 = c * c;
      return {c * (4.0 * c2 - 3.0), 12.0 * c2 - 3.0};
    }
    case 4:
    {
      const double c2 = c * c;
      return {8.0 * c2 * (c2 - 1.0) + 1.0, c * (32.0 * c2 - 16.0)};
    }
    default:
      break;
  }
  if (n < 0) return {1.0, 0.0};
  double tPrev2 = 1.0;
  double tPrev1 = c;
  double dPrev2 = 0.0;
  double dPrev1 = 1.0;
  for (int k = 2; k <= n; ++k)
  {
    const double tk = 2.0 * c * tPrev1 - tPrev2;
    const double dk = 2.0 * tPrev1 + 2.0 * c * dPrev1 - dPrev2;
    tPrev2 = tPrev1;
    tPrev1 = tk;
    dPrev2 = dPrev1;
    dPrev1 = dk;
  }
  return {tPrev1, dPrev1};
}

inline void accumulateSoAEdgeForce(double* __restrict fx, double* __restrict fy, double* __restrict fz,
                                   std::size_t slotI, std::size_t slotJ, const double3& forceOnI) noexcept
{
  fx[slotI] += forceOnI.x;
  fy[slotI] += forceOnI.y;
  fz[slotI] += forceOnI.z;
  fx[slotJ] -= forceOnI.x;
  fy[slotJ] -= forceOnI.y;
  fz[slotJ] -= forceOnI.z;
}

inline void accumulateSoAEdgeForceAndVirial(double* __restrict fx, double* __restrict fy, double* __restrict fz,
                                            double3x3& virial, std::size_t slotI, std::size_t slotJ,
                                            const double3& rJMinusI, const double3& forceOnI) noexcept
{
  fx[slotI] += forceOnI.x;
  fy[slotI] += forceOnI.y;
  fz[slotI] += forceOnI.z;
  fx[slotJ] -= forceOnI.x;
  fy[slotJ] -= forceOnI.y;
  fz[slotJ] -= forceOnI.z;
  virial.m11 -= rJMinusI.x * forceOnI.x;
  virial.m12 -= rJMinusI.x * forceOnI.y;
  virial.m13 -= rJMinusI.x * forceOnI.z;
  virial.m21 -= rJMinusI.y * forceOnI.x;
  virial.m22 -= rJMinusI.y * forceOnI.y;
  virial.m23 -= rJMinusI.y * forceOnI.z;
  virial.m31 -= rJMinusI.z * forceOnI.x;
  virial.m32 -= rJMinusI.z * forceOnI.y;
  virial.m33 -= rJMinusI.z * forceOnI.z;
}

bool cellsMatchExactly(const FLCell& a, const FLCell& b)
{
  return a.origin == b.origin && a.lx == b.lx && a.ly == b.ly && a.lz == b.lz && a.xy == b.xy && a.xz == b.xz &&
         a.yz == b.yz;
}
}  // namespace

FLCell::FLCell() = default;

FLCell::FLCell(double3 originVal, double lxVal, double lyVal, double lzVal, double xyVal, double xzVal, double yzVal)
    : origin(originVal), lx(lxVal), ly(lyVal), lz(lzVal), xy(xyVal), xz(xzVal), yz(yzVal)
{
  if (!isFiniteValue(lxVal) || !isFiniteValue(lyVal) || !isFiniteValue(lzVal) || !isFiniteValue(xyVal) ||
      !isFiniteValue(xzVal) || !isFiniteValue(yzVal) || !(lxVal > 0.0) || !(lyVal > 0.0) || !(lzVal > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid restricted triclinic cell dimensions");
  }
}

FLCell::~FLCell() = default;

FLCell FLCell::fromLammpsBounds(double xlo, double xhi, double ylo, double yhi, double zlo, double zhi, double xyVal,
                                double xzVal, double yzVal)
{
  return FLCell(double3(xlo, ylo, zlo), xhi - xlo, yhi - ylo, zhi - zlo, xyVal, xzVal, yzVal);
}

FLCell FLCell::fromLammpsDumpBoundingBox(double xloBound, double xhiBound, double yloBound, double yhiBound,
                                         double zloBound, double zhiBound, double xyVal, double xzVal, double yzVal)
{
  const double xlo = xloBound - std::min({0.0, xyVal, xzVal, xyVal + xzVal});
  const double xhi = xhiBound - std::max({0.0, xyVal, xzVal, xyVal + xzVal});
  const double ylo = yloBound - std::min(0.0, yzVal);
  const double yhi = yhiBound - std::max(0.0, yzVal);
  return fromLammpsBounds(xlo, xhi, ylo, yhi, zloBound, zhiBound, xyVal, xzVal, yzVal);
}

FLCell FLCell::fromSimulationBox(const SimulationBox& box, double3 originVal)
{
  // RASPA3 stores lattice vectors as columns: col 0 = (lx, 0, 0), col 1 = (xy, ly, 0), col 2 = (xz, yz, lz).
  if (std::abs(box.cell.ay) > 1.0e-12 || std::abs(box.cell.az) > 1.0e-12 || std::abs(box.cell.bz) > 1.0e-12)
  {
    throw std::invalid_argument("[FrenkelLadd]: SimulationBox is rotated out of restricted triclinic orientation");
  }
  return FLCell(originVal, box.cell.ax, box.cell.by, box.cell.cz, box.cell.bx, box.cell.cx, box.cell.cy);
}

SimulationBox FLCell::toSimulationBox() const
{
  const double3 colA(this->lx, 0.0, 0.0);
  const double3 colB(this->xy, this->ly, 0.0);
  const double3 colC(this->xz, this->yz, this->lz);
  const bool orthorhombic = (this->xy == 0.0 && this->xz == 0.0 && this->yz == 0.0);
  return SimulationBox(double3x3(colA, colB, colC),
                       orthorhombic ? SimulationBox::Type::Rectangular : SimulationBox::Type::Triclinic);
}

double FLCell::volume() const { return this->lx * this->ly * this->lz; }

double3 FLCell::vectorLengths() const
{
  const double aLen = this->lx;
  const double bLen = std::sqrt(this->xy * this->xy + this->ly * this->ly);
  const double cLen = std::sqrt(this->xz * this->xz + this->yz * this->yz + this->lz * this->lz);
  return double3(aLen, bLen, cLen);
}

double3 FLCell::perpendicularHeights() const
{
  // Columns of H_row^-1:
  // col 0: [1/lx, -xy/(lx*ly), (xy*yz - xz*ly)/(lx*ly*lz)]
  // col 1: [0, 1/ly, -yz/(ly*lz)]
  // col 2: [0, 0, 1/lz]
  const double h00 = 1.0 / this->lx;
  const double h10 = -this->xy / (this->lx * this->ly);
  const double h20 = (this->xy * this->yz - this->xz * this->ly) / (this->lx * this->ly * this->lz);
  const double h11 = 1.0 / this->ly;
  const double h21 = -this->yz / (this->ly * this->lz);
  const double h22 = 1.0 / this->lz;

  const double widthX = 1.0 / std::sqrt(h00 * h00 + h10 * h10 + h20 * h20);
  const double widthY = 1.0 / std::sqrt(h11 * h11 + h21 * h21);
  const double widthZ = 1.0 / std::abs(h22);
  return double3(widthX, widthY, widthZ);
}

double FLCell::minimumPerpendicularHeight() const
{
  const double3 widths = this->perpendicularHeights();
  return std::min({widths.x, widths.y, widths.z});
}

double FLCell::aspectRatio() const
{
  const double3 lengths = this->vectorLengths();
  const double longest = std::max({lengths.x, lengths.y, lengths.z});
  const double shortest = std::min({lengths.x, lengths.y, lengths.z});
  return longest / shortest;
}

double3 FLCell::rowMultiply(const double3& s) const
{
  return double3(s.x * this->lx + s.y * this->xy + s.z * this->xz, s.y * this->ly + s.z * this->yz, s.z * this->lz);
}

double3 FLCell::rowMultiplyInt(const int3& shift) const
{
  return this->rowMultiply(
      double3(static_cast<double>(shift.x), static_cast<double>(shift.y), static_cast<double>(shift.z)));
}

double3 FLCell::toFractional(const double3& cartesian) const
{
  const double dz = cartesian.z - this->origin.z;
  const double sz = dz / this->lz;
  const double dy = (cartesian.y - this->origin.y) - sz * this->yz;
  const double sy = dy / this->ly;
  const double dx = (cartesian.x - this->origin.x) - sy * this->xy - sz * this->xz;
  const double sx = dx / this->lx;
  return double3(sx, sy, sz);
}

double3 FLCell::toCartesian(const double3& fractional) const { return this->origin + this->rowMultiply(fractional); }

double3 FLCell::unwrapPosition(const double3& wrappedPosition, const int3& image) const
{
  return wrappedPosition + this->rowMultiplyInt(image);
}

void FLCell::wrapPositionAndUpdateImage(double3& position, int3& image) const
{
  const double3 s = this->toFractional(position);
  int dx = static_cast<int>(std::floor(s.x));
  int dy = static_cast<int>(std::floor(s.y));
  int dz = static_cast<int>(std::floor(s.z));
  if (dx == 0 && dy == 0 && dz == 0)
  {
    return;
  }
  const int3 delta(dx, dy, dz);
  position -= this->rowMultiplyInt(delta);
  image += delta;
}

FLLammpsDataFile readLammpsDataFile(const std::filesystem::path& dataPath)
{
  std::ifstream file(dataPath);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open LAMMPS data file '{}'", dataPath.string()));
  }

  FLLammpsDataFile out{};
  if (!std::getline(file, out.headerComment))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: empty LAMMPS data file '{}'", dataPath.string()));
  }
  if (!out.headerComment.empty() && out.headerComment.back() == '\r')
  {
    out.headerComment.pop_back();
  }

  std::size_t expectedAtoms = 0;
  std::size_t expectedBonds = 0;
  std::size_t expectedAngles = 0;
  std::size_t expectedDihedrals = 0;
  std::size_t expectedImpropers = 0;

  bool haveX = false;
  bool haveY = false;
  bool haveZ = false;
  double xlo = 0.0;
  double xhi = 0.0;
  double ylo = 0.0;
  double yhi = 0.0;
  double zlo = 0.0;
  double zhi = 0.0;
  double xy = 0.0;
  double xz = 0.0;
  double yz = 0.0;

  static const std::set<std::string> knownSections = {
      "Masses",      "Atoms",         "Velocities",  "Bonds",        "Angles",          "Dihedrals",      "Impropers",
      "Pair Coeffs", "PairIJ Coeffs", "Bond Coeffs", "Angle Coeffs", "Dihedral Coeffs", "Improper Coeffs"};

  std::string currentSection{};
  std::string rawLine;
  std::size_t lineNumber = 1;
  while (std::getline(file, rawLine))
  {
    ++lineNumber;
    const std::string clean = stripComment(rawLine);
    if (clean.empty()) continue;

    if (knownSections.contains(clean))
    {
      currentSection = clean;
      if (clean == "Atoms")
      {
        const std::string styleTag = trailingComment(rawLine);
        if (!styleTag.empty() && styleTag != "full")
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd]: unsupported LAMMPS atom_style '{}' in '{}'", styleTag, dataPath.string()));
        }
      }
      continue;
    }

    const std::vector<std::string> words = splitWords(clean);
    if (currentSection.empty())
    {
      const std::string ctx = std::format("{}:{}", dataPath.string(), lineNumber);
      if (words.size() == 2)
      {
        if (words[1] == "atoms")
          expectedAtoms = parseSizeChecked(words[0], ctx);
        else if (words[1] == "bonds")
          expectedBonds = parseSizeChecked(words[0], ctx);
        else if (words[1] == "angles")
          expectedAngles = parseSizeChecked(words[0], ctx);
        else if (words[1] == "dihedrals")
          expectedDihedrals = parseSizeChecked(words[0], ctx);
        else if (words[1] == "impropers")
          expectedImpropers = parseSizeChecked(words[0], ctx);
        continue;
      }
      if (words.size() == 3 && words[2] == "types")
      {
        if (words[1] == "atom")
          out.atomTypes = parseSizeChecked(words[0], ctx);
        else if (words[1] == "bond")
          out.bondTypes = parseSizeChecked(words[0], ctx);
        else if (words[1] == "angle")
          out.angleTypes = parseSizeChecked(words[0], ctx);
        else if (words[1] == "dihedral")
          out.dihedralTypes = parseSizeChecked(words[0], ctx);
        else if (words[1] == "improper")
          out.improperTypes = parseSizeChecked(words[0], ctx);
        continue;
      }
      if (words.size() == 4 && words[2] == "xlo" && words[3] == "xhi")
      {
        xlo = parseDoubleChecked(words[0], ctx);
        xhi = parseDoubleChecked(words[1], ctx);
        haveX = true;
        continue;
      }
      if (words.size() == 4 && words[2] == "ylo" && words[3] == "yhi")
      {
        ylo = parseDoubleChecked(words[0], ctx);
        yhi = parseDoubleChecked(words[1], ctx);
        haveY = true;
        continue;
      }
      if (words.size() == 4 && words[2] == "zlo" && words[3] == "zhi")
      {
        zlo = parseDoubleChecked(words[0], ctx);
        zhi = parseDoubleChecked(words[1], ctx);
        haveZ = true;
        continue;
      }
      if (words.size() == 6 && words[3] == "xy" && words[4] == "xz" && words[5] == "yz")
      {
        xy = parseDoubleChecked(words[0], ctx);
        xz = parseDoubleChecked(words[1], ctx);
        yz = parseDoubleChecked(words[2], ctx);
        continue;
      }
      throw std::invalid_argument(std::format("[FrenkelLadd]: unrecognized header line '{}' at {}", clean, ctx));
    }

    const std::string ctx = std::format("{}:{} ({})", dataPath.string(), lineNumber, currentSection);
    if (currentSection == "Masses")
    {
      if (words.size() != 2)
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: invalid Masses line at {}", ctx));
      }
      const std::size_t typeId = parseSizeChecked(words[0], ctx);
      const double mass = parseDoubleChecked(words[1], ctx);
      if (typeId < 1 || !(mass > 0.0))
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: invalid mass or type at {}", ctx));
      }
      out.masses[typeId] = mass;
      const std::string label = trailingComment(rawLine);
      if (!label.empty())
      {
        out.typeLabels[typeId] = label;
      }
    }
    else if (currentSection == "Atoms")
    {
      if (words.size() != 7 && words.size() != 10)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd]: expected 7 or 10 columns in full-style Atoms at {}", ctx));
      }
      FLAtomRecord atom{};
      atom.id = parseSizeChecked(words[0], ctx);
      atom.molecule = parseSizeChecked(words[1], ctx);
      atom.type = parseSizeChecked(words[2], ctx);
      atom.charge = parseDoubleChecked(words[3], ctx);
      atom.position = double3(parseDoubleChecked(words[4], ctx), parseDoubleChecked(words[5], ctx),
                              parseDoubleChecked(words[6], ctx));
      if (words.size() == 10)
      {
        atom.image =
            int3(parseIntChecked(words[7], ctx), parseIntChecked(words[8], ctx), parseIntChecked(words[9], ctx));
      }
      out.atoms.push_back(atom);
    }
    else if (currentSection == "Velocities")
    {
      // Kept apart and loaded by immutable atom ID after Atoms is read.
      if (words.size() != 4)
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: invalid Velocities line at {}", ctx));
      }
      out.hasVelocities = true;
    }
    else if (currentSection == "Bonds" || currentSection == "Angles" || currentSection == "Dihedrals" ||
             currentSection == "Impropers")
    {
      const std::size_t arity = (currentSection == "Bonds") ? 2 : (currentSection == "Angles" ? 3 : 4);
      if (words.size() != 2 + arity)
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: invalid {} line at {}", currentSection, ctx));
      }
      FLBondedRecord rec{};
      rec.id = parseSizeChecked(words[0], ctx);
      rec.type = parseSizeChecked(words[1], ctx);
      rec.atomIds.reserve(arity);
      for (std::size_t k = 0; k < arity; ++k)
      {
        rec.atomIds.push_back(parseSizeChecked(words[2 + k], ctx));
      }
      if (currentSection == "Bonds")
        out.bonds.push_back(std::move(rec));
      else if (currentSection == "Angles")
        out.angles.push_back(std::move(rec));
      else if (currentSection == "Dihedrals")
        out.dihedrals.push_back(std::move(rec));
      else
        out.impropers.push_back(std::move(rec));
    }
    // Embedded `* Coeffs` sections written by `write_data` are intentionally ignored (`nocoeff` semantics,
    // Sec. 3.1/14).
  }

  if (!haveX || !haveY || !haveZ)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: missing box bounds in LAMMPS data file '{}'", dataPath.string()));
  }
  out.cell = FLCell::fromLammpsBounds(xlo, xhi, ylo, yhi, zlo, zhi, xy, xz, yz);

  if (out.atoms.size() != expectedAtoms || out.atoms.empty())
  {
    throw std::invalid_argument(std::format("[FrenkelLadd]: expected {} atoms, parsed {} in '{}'", expectedAtoms,
                                            out.atoms.size(), dataPath.string()));
  }
  if (out.bonds.size() != expectedBonds || out.angles.size() != expectedAngles ||
      out.dihedrals.size() != expectedDihedrals || out.impropers.size() != expectedImpropers)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: bonded record counts do not match header in '{}'", dataPath.string()));
  }

  // Verify complete bijection of immutable atom IDs onto 1..N without reordering `out.atoms`.
  std::vector<bool> seen(out.atoms.size() + 1, false);
  for (const FLAtomRecord& atom : out.atoms)
  {
    if (atom.id < 1 || atom.id > out.atoms.size() || seen[atom.id])
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: atom IDs must form a complete bijection 1..N in '{}'", dataPath.string()));
    }
    seen[atom.id] = true;
  }

  return out;
}

FLForceFieldParameters readLammpsForceFieldFiles(const std::filesystem::path& stylesPath,
                                                 const std::filesystem::path& coefficientsPath)
{
  FLForceFieldParameters ff{};
  std::string defaultBondStyle{"harmonic"};
  std::string defaultAngleStyle{};
  std::string defaultDihedralStyle{"harmonic"};
  std::string defaultImproperStyle{"fourier"};

  auto isKnownBondStyle = [](std::string_view s)
  { return s == "harmonic" || s == "morse" || s == "class2" || s == "quartic"; };
  auto isKnownAngleStyle = [](std::string_view s)
  { return s == "cosine/periodic" || s == "fourier" || s == "harmonic" || s == "cosine/squared"; };
  auto isKnownDihedralStyle = [](std::string_view s) { return s == "harmonic" || s == "opls"; };
  auto isKnownImproperStyle = [](std::string_view s)
  { return s == "fourier" || s == "oop/harmonic" || s == "umbrella"; };

  {
    std::ifstream sfile(stylesPath);
    if (!sfile)
    {
      throw std::runtime_error(std::format("[FrenkelLadd]: cannot open styles file '{}'", stylesPath.string()));
    }
    std::string rawLine;
    std::size_t lineNumber = 0;
    while (std::getline(sfile, rawLine))
    {
      ++lineNumber;
      const std::string clean = stripComment(rawLine);
      if (clean.empty()) continue;
      const std::vector<std::string> words = splitWords(clean);
      const std::string ctx = std::format("{}:{}", stylesPath.string(), lineNumber);
      const std::string& cmd = words[0];
      if (cmd == "units")
      {
        if (words.size() != 2 || words[1] != "real")
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: expected 'units real' at {}", ctx));
        }
      }
      else if (cmd == "atom_style")
      {
        if (words.size() != 2 || words[1] != "full")
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: expected 'atom_style full' at {}", ctx));
        }
      }
      else if (cmd == "boundary")
      {
        if (words.size() != 4 || words[1] != "p" || words[2] != "p" || words[3] != "p")
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: expected 'boundary p p p' at {}", ctx));
        }
      }
      else if (cmd == "pair_style")
      {
        if (words.size() < 3)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid pair_style at {}", ctx));
        }
        const std::string& ps = words[1];
        if (ps == "lj/cut")
        {
          if (words.size() != 3)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: expected 'pair_style lj/cut <rc>' at {}", ctx));
          }
          ff.coulombStyle = FLCoulombStyle::None;
          ff.cutoffA = parseDoubleChecked(words[2], ctx);
          ff.coulombCutoffA = 0.0;
        }
        else if (ps == "lj/cut/coul/cut")
        {
          if (words.size() != 3 && words.size() != 4)
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: expected 'pair_style lj/cut/coul/cut <rc_lj> [rc_coul]' at {}", ctx));
          }
          ff.coulombStyle = FLCoulombStyle::Cut;
          ff.cutoffA = parseDoubleChecked(words[2], ctx);
          ff.coulombCutoffA = (words.size() == 4) ? parseDoubleChecked(words[3], ctx) : ff.cutoffA;
        }
        else if (ps == "lj/cut/coul/dsf" || ps == "lj/cut/coul/wolf")
        {
          if (words.size() != 4 && words.size() != 5)
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: expected 'pair_style {} <alpha> <rc_lj> [rc_coul]' at {}", ps, ctx));
          }
          ff.coulombStyle = (ps == "lj/cut/coul/dsf") ? FLCoulombStyle::Dsf : FLCoulombStyle::Wolf;
          ff.coulombAlpha = parseDoubleChecked(words[2], ctx);
          ff.cutoffA = parseDoubleChecked(words[3], ctx);
          ff.coulombCutoffA = (words.size() == 5) ? parseDoubleChecked(words[4], ctx) : ff.cutoffA;
          if (!(ff.coulombAlpha > 0.0))
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: coulomb alpha must be positive at {}", ctx));
          }
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unsupported pair_style '{}' at {}", ps, ctx));
        }
        if (!(ff.cutoffA > 0.0) || (ff.coulombStyle != FLCoulombStyle::None && !(ff.coulombCutoffA > 0.0)))
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: cutoff must be positive at {}", ctx));
        }
      }
      else if (cmd == "dielectric")
      {
        if (words.size() != 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: expected 'dielectric <val>' at {}", ctx));
        }
        ff.dielectric = parseDoubleChecked(words[1], ctx);
        if (!(ff.dielectric > 0.0))
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: dielectric must be positive at {}", ctx));
        }
      }
      else if (cmd == "bond_style")
      {
        if (words.size() < 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid bond_style at {}", ctx));
        }
        if (words[1] == "none")
        {
          defaultBondStyle.clear();
        }
        else if (words[1] == "hybrid")
        {
          for (std::size_t k = 2; k < words.size(); ++k)
          {
            if (!isKnownBondStyle(words[k]))
            {
              throw std::invalid_argument(
                  std::format("[FrenkelLadd]: unsupported hybrid bond style '{}' at {}", words[k], ctx));
            }
          }
          defaultBondStyle.clear();
        }
        else if (isKnownBondStyle(words[1]))
        {
          defaultBondStyle = words[1];
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unsupported bond_style '{}' at {}", words[1], ctx));
        }
      }
      else if (cmd == "angle_style")
      {
        if (words.size() < 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid angle_style at {}", ctx));
        }
        if (words[1] == "none")
        {
          defaultAngleStyle.clear();
        }
        else if (words[1] == "hybrid")
        {
          for (std::size_t k = 2; k < words.size(); ++k)
          {
            if (!isKnownAngleStyle(words[k]))
            {
              throw std::invalid_argument(
                  std::format("[FrenkelLadd]: unsupported hybrid angle style '{}' at {}", words[k], ctx));
            }
          }
          defaultAngleStyle.clear();
        }
        else if (isKnownAngleStyle(words[1]))
        {
          defaultAngleStyle = words[1];
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unsupported angle_style '{}' at {}", words[1], ctx));
        }
      }
      else if (cmd == "dihedral_style")
      {
        if (words.size() < 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid dihedral_style at {}", ctx));
        }
        if (words[1] == "none")
        {
          defaultDihedralStyle.clear();
        }
        else if (words[1] == "hybrid")
        {
          for (std::size_t k = 2; k < words.size(); ++k)
          {
            if (!isKnownDihedralStyle(words[k]))
            {
              throw std::invalid_argument(
                  std::format("[FrenkelLadd]: unsupported hybrid dihedral style '{}' at {}", words[k], ctx));
            }
          }
          defaultDihedralStyle.clear();
        }
        else if (isKnownDihedralStyle(words[1]))
        {
          defaultDihedralStyle = words[1];
        }
        else
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd]: unsupported dihedral_style '{}' at {}", words[1], ctx));
        }
      }
      else if (cmd == "improper_style")
      {
        if (words.size() < 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid improper_style at {}", ctx));
        }
        if (words[1] == "none")
        {
          defaultImproperStyle.clear();
        }
        else if (words[1] == "hybrid")
        {
          for (std::size_t k = 2; k < words.size(); ++k)
          {
            if (!isKnownImproperStyle(words[k]))
            {
              throw std::invalid_argument(
                  std::format("[FrenkelLadd]: unsupported hybrid improper style '{}' at {}", words[k], ctx));
            }
          }
          defaultImproperStyle.clear();
        }
        else if (isKnownImproperStyle(words[1]))
        {
          defaultImproperStyle = words[1];
        }
        else
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd]: unsupported improper_style '{}' at {}", words[1], ctx));
        }
      }
      else if (cmd == "special_bonds")
      {
        if (words.size() < 2)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid special_bonds syntax at {}", ctx));
        }
        std::size_t k = 1;
        while (k < words.size())
        {
          const std::string& kw = words[k];
          if (kw == "lj/coul" && k + 3 < words.size())
          {
            for (std::size_t m = 0; m < 3; ++m)
            {
              const double val = parseDoubleChecked(words[k + 1 + m], ctx);
              ff.specialLJ[m] = val;
              ff.specialCoulomb[m] = val;
            }
            k += 4;
          }
          else if (kw == "lj" && k + 3 < words.size())
          {
            for (std::size_t m = 0; m < 3; ++m)
            {
              ff.specialLJ[m] = parseDoubleChecked(words[k + 1 + m], ctx);
            }
            k += 4;
          }
          else if (kw == "coul" && k + 3 < words.size())
          {
            for (std::size_t m = 0; m < 3; ++m)
            {
              ff.specialCoulomb[m] = parseDoubleChecked(words[k + 1 + m], ctx);
            }
            k += 4;
          }
          else if (kw == "amber")
          {
            ff.specialLJ = {0.0, 0.0, 0.5};
            ff.specialCoulomb = {0.0, 0.0, 5.0 / 6.0};
            ++k;
          }
          else if (kw == "opls")
          {
            ff.specialLJ = {0.0, 0.0, 0.5};
            ff.specialCoulomb = {0.0, 0.0, 0.5};
            ++k;
          }
          else if (kw == "dreiding")
          {
            ff.specialLJ = {0.0, 0.0, 1.0};
            ff.specialCoulomb = {0.0, 0.0, 1.0};
            ++k;
          }
          else if (kw == "charmm")
          {
            ff.specialLJ = {0.0, 0.0, 0.0};
            ff.specialCoulomb = {0.0, 0.0, 0.0};
            ++k;
          }
          else
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: unsupported special_bonds token '{}' at {}", kw, ctx));
          }
        }
        for (std::size_t m = 0; m < 3; ++m)
        {
          if (!(ff.specialLJ[m] >= 0.0 && ff.specialLJ[m] <= 1.0) ||
              !(ff.specialCoulomb[m] >= 0.0 && ff.specialCoulomb[m] <= 1.0))
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: special_bonds weights must lie in [0, 1] at {}", ctx));
          }
        }
      }
      else if (cmd == "pair_modify")
      {
        for (std::size_t k = 1; k + 1 < words.size(); k += 2)
        {
          if (words[k] == "mix")
          {
            if (words[k + 1] == "geometric")
            {
              ff.geometricMixing = true;
            }
            else if (words[k + 1] == "arithmetic")
            {
              ff.geometricMixing = false;
            }
            else
            {
              throw std::invalid_argument(
                  std::format("[FrenkelLadd]: expected 'mix geometric' or 'mix arithmetic' at {}", ctx));
            }
          }
          else if (words[k] == "shift")
          {
            ff.shiftPotential = (words[k + 1] == "yes");
          }
          else if (words[k] == "tail")
          {
            ff.tailCorrection = (words[k + 1] == "yes");
            if (ff.tailCorrection)
            {
              throw std::invalid_argument(std::format("[FrenkelLadd]: tail yes is disallowed for R2-P FL at {}", ctx));
            }
          }
        }
      }
    }
  }

  constexpr double kDegToRad = std::numbers::pi / 180.0;

  {
    std::ifstream cfile(coefficientsPath);
    if (!cfile)
    {
      throw std::runtime_error(
          std::format("[FrenkelLadd]: cannot open coefficients file '{}'", coefficientsPath.string()));
    }
    std::string rawLine;
    std::size_t lineNumber = 0;
    while (std::getline(cfile, rawLine))
    {
      ++lineNumber;
      const std::string clean = stripComment(rawLine);
      if (clean.empty()) continue;
      const std::vector<std::string> words = splitWords(clean);
      const std::string ctx = std::format("{}:{}", coefficientsPath.string(), lineNumber);
      const std::string& cmd = words[0];
      if (cmd == "mass")
      {
        if (words.size() != 3) throw std::invalid_argument(std::format("[FrenkelLadd]: invalid mass at {}", ctx));
        const std::size_t typeId = parseSizeChecked(words[1], ctx);
        const double mass = parseDoubleChecked(words[2], ctx);
        if (typeId < 1 || !(mass > 0.0))
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid mass value at {}", ctx));
        }
        ff.masses[typeId] = mass;
      }
      else if (cmd == "bond_coeff")
      {
        if (words.size() < 4) throw std::invalid_argument(std::format("[FrenkelLadd]: invalid bond_coeff at {}", ctx));
        const std::size_t typeId = parseSizeChecked(words[1], ctx);
        std::string style = defaultBondStyle;
        std::size_t firstParam = 2;
        if (isKnownBondStyle(words[2]))
        {
          style = words[2];
          firstParam = 3;
        }
        if (style == "harmonic")
        {
          if (words.size() != firstParam + 2)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid harmonic bond_coeff at {}", ctx));
          }
          ff.bonds[typeId] =
              FLBondCoeff{parseDoubleChecked(words[firstParam], ctx), parseDoubleChecked(words[firstParam + 1], ctx)};
        }
        else if (style == "morse")
        {
          if (words.size() != firstParam + 3)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid morse bond_coeff at {}", ctx));
          }
          const double d0 = parseDoubleChecked(words[firstParam], ctx);
          const double alpha = parseDoubleChecked(words[firstParam + 1], ctx);
          const double r0 = parseDoubleChecked(words[firstParam + 2], ctx);
          ff.bonds[typeId] = FLBondCoeff{d0, r0, FLBondStyle::Morse, alpha, 0.0};
        }
        else if (style == "class2" || style == "quartic")
        {
          if (words.size() != firstParam + 4)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid class2/quartic bond_coeff at {}", ctx));
          }
          const double r0 = parseDoubleChecked(words[firstParam], ctx);
          const double k2 = parseDoubleChecked(words[firstParam + 1], ctx);
          const double k3 = parseDoubleChecked(words[firstParam + 2], ctx);
          const double k4 = parseDoubleChecked(words[firstParam + 3], ctx);
          ff.bonds[typeId] = FLBondCoeff{k2, r0, FLBondStyle::Quartic, k3, k4};
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unknown bond style '{}' at {}", style, ctx));
        }
      }
      else if (cmd == "angle_coeff")
      {
        if (words.size() < 4) throw std::invalid_argument(std::format("[FrenkelLadd]: invalid angle_coeff at {}", ctx));
        const std::size_t typeId = parseSizeChecked(words[1], ctx);
        std::string style = defaultAngleStyle;
        std::size_t firstParam = 2;
        if (isKnownAngleStyle(words[2]))
        {
          style = words[2];
          firstParam = 3;
        }
        if (style == "cosine/periodic")
        {
          if (words.size() != firstParam + 3)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid cosine/periodic angle_coeff at {}", ctx));
          }
          FLAngleCoeff ac{};
          ac.style = FLAngleStyle::CosinePeriodic;
          ac.kOrC = parseDoubleChecked(words[firstParam], ctx);
          ac.c0OrB = parseDoubleChecked(words[firstParam + 1], ctx);
          ac.periodicityN = parseIntChecked(words[firstParam + 2], ctx);
          if (ac.periodicityN < 1)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: cosine/periodic n < 1 at {}", ctx));
          }
          ff.angles[typeId] = ac;
        }
        else if (style == "fourier")
        {
          if (words.size() != firstParam + 4)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid fourier angle_coeff at {}", ctx));
          }
          FLAngleCoeff ac{};
          ac.style = FLAngleStyle::Fourier;
          ac.kOrC = parseDoubleChecked(words[firstParam], ctx);
          ac.c0OrB = parseDoubleChecked(words[firstParam + 1], ctx);
          ac.c1 = parseDoubleChecked(words[firstParam + 2], ctx);
          ac.c2 = parseDoubleChecked(words[firstParam + 3], ctx);
          ff.angles[typeId] = ac;
        }
        else if (style == "harmonic")
        {
          if (words.size() != firstParam + 2)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid harmonic angle_coeff at {}", ctx));
          }
          const double kRad2 = parseDoubleChecked(words[firstParam], ctx);
          const double theta0Deg = parseDoubleChecked(words[firstParam + 1], ctx);
          ff.angles[typeId] = FLAngleCoeff::makeHarmonicTheta(kRad2, theta0Deg * kDegToRad);
        }
        else if (style == "cosine/squared")
        {
          if (words.size() != firstParam + 2)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid cosine/squared angle_coeff at {}", ctx));
          }
          const double kVal = parseDoubleChecked(words[firstParam], ctx);
          const double theta0Deg = parseDoubleChecked(words[firstParam + 1], ctx);
          ff.angles[typeId] = FLAngleCoeff::makeCosineSquared(kVal, std::cos(theta0Deg * kDegToRad));
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unknown angle style '{}' at {}", style, ctx));
        }
      }
      else if (cmd == "dihedral_coeff")
      {
        if (words.size() < 5)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid dihedral_coeff at {}", ctx));
        }
        const std::size_t typeId = parseSizeChecked(words[1], ctx);
        std::string style = defaultDihedralStyle;
        std::size_t firstParam = 2;
        if (isKnownDihedralStyle(words[2]))
        {
          style = words[2];
          firstParam = 3;
        }
        if (style == "harmonic")
        {
          if (words.size() != firstParam + 3)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid harmonic dihedral_coeff at {}", ctx));
          }
          const double k = parseDoubleChecked(words[firstParam], ctx);
          const int signD = parseIntChecked(words[firstParam + 1], ctx);
          const int multN = parseIntChecked(words[firstParam + 2], ctx);
          if ((signD != -1 && signD != 1) || multN < 0)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid dihedral harmonic d or n at {}", ctx));
          }
          ff.dihedrals[typeId] = FLDihedralCoeff{k, signD, multN};
        }
        else if (style == "opls")
        {
          if (words.size() != firstParam + 4)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid opls dihedral_coeff at {}", ctx));
          }
          ff.dihedrals[typeId] = FLDihedralCoeff::makeOpls(
              parseDoubleChecked(words[firstParam], ctx), parseDoubleChecked(words[firstParam + 1], ctx),
              parseDoubleChecked(words[firstParam + 2], ctx), parseDoubleChecked(words[firstParam + 3], ctx));
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unknown dihedral style '{}' at {}", style, ctx));
        }
      }
      else if (cmd == "improper_coeff")
      {
        if (words.size() < 4)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid improper_coeff at {}", ctx));
        }
        const std::size_t typeId = parseSizeChecked(words[1], ctx);
        std::string style = defaultImproperStyle;
        std::size_t firstParam = 2;
        if (isKnownImproperStyle(words[2]))
        {
          style = words[2];
          firstParam = 3;
        }
        if (style == "fourier")
        {
          if (words.size() != firstParam + 5)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid fourier improper_coeff at {}", ctx));
          }
          FLImproperCoeff ic{};
          ic.style = FLImproperStyle::Fourier;
          ic.kKcalMol = parseDoubleChecked(words[firstParam], ctx);
          ic.c0 = parseDoubleChecked(words[firstParam + 1], ctx);
          ic.c1 = parseDoubleChecked(words[firstParam + 2], ctx);
          ic.c2 = parseDoubleChecked(words[firstParam + 3], ctx);
          ic.allFlag = parseIntChecked(words[firstParam + 4], ctx);
          if (ic.allFlag != 0)
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: improper_style fourier all={} (expected all=0) at {}", ic.allFlag, ctx));
          }
          ff.impropers[typeId] = ic;
        }
        else if (style == "oop/harmonic")
        {
          if (words.size() != firstParam + 2)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid oop/harmonic improper_coeff at {}", ctx));
          }
          const double kRad2 = parseDoubleChecked(words[firstParam], ctx);
          const double chi0Deg = parseDoubleChecked(words[firstParam + 1], ctx);
          ff.impropers[typeId] = FLImproperCoeff::makeHarmonicAngle(kRad2, chi0Deg * kDegToRad);
        }
        else if (style == "umbrella")
        {
          if (words.size() != firstParam + 2)
          {
            throw std::invalid_argument(std::format("[FrenkelLadd]: invalid umbrella improper_coeff at {}", ctx));
          }
          const double kVal = parseDoubleChecked(words[firstParam], ctx);
          const double omega0Deg = parseDoubleChecked(words[firstParam + 1], ctx);
          if (std::abs(omega0Deg) < 1.0e-12)
          {
            // LAMMPS improper_umbrella (omega0 = 0): E = K * (1 - cos(omega)) = K * (1 - s)
            ff.impropers[typeId] = FLImproperCoeff{kVal, 1.0, -1.0, 0.0, 0, FLImproperStyle::Fourier};
          }
          else
          {
            // LAMMPS improper_umbrella (omega0 != 0): E = 0.5 * K * ((s - cos(omega0)) / sin(omega0))^2
            const double omega0Rad = omega0Deg * kDegToRad;
            const double sinW0 = std::sin(omega0Rad);
            if (!(std::abs(sinW0) > 1.0e-12))
            {
              throw std::invalid_argument(std::format("[FrenkelLadd]: singular umbrella omega0 at {}", ctx));
            }
            ff.impropers[typeId] =
                FLImproperCoeff::makeUmbrellaSin((0.5 * kVal) / (sinW0 * sinW0), std::cos(omega0Rad));
          }
        }
        else
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: unknown improper style '{}' at {}", style, ctx));
        }
      }
      else if (cmd == "pair_coeff")
      {
        if (words.size() != 5)
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid pair_coeff at {}", ctx));
        }
        const std::size_t typeA = parseSizeChecked(words[1], ctx);
        const std::size_t typeB = parseSizeChecked(words[2], ctx);
        const double eps = parseDoubleChecked(words[3], ctx);
        const double sig = parseDoubleChecked(words[4], ctx);
        if (eps < 0.0 || !(sig > 0.0))
        {
          throw std::invalid_argument(std::format("[FrenkelLadd]: invalid LJ epsilon/sigma at {}", ctx));
        }
        if (typeA == typeB)
        {
          ff.pairSelf[typeA] = FLPairSelfCoeff{eps, sig};
        }
        else
        {
          ff.pairCross[{std::min(typeA, typeB), std::max(typeA, typeB)}] = FLPairSelfCoeff{eps, sig};
        }
      }
    }
  }
  return ff;
}

void writeLammpsForceFieldFiles(const std::filesystem::path& stylesPath, const std::filesystem::path& coefficientsPath,
                                const FLForceFieldParameters& ff)
{
  if (ff.tailCorrection)
  {
    throw std::invalid_argument("[FrenkelLadd]: tailCorrection=true is disallowed when writing FL force-field files");
  }

  std::set<std::string> bondStyles;
  for (const auto& [_, b] : ff.bonds)
  {
    if (b.style == FLBondStyle::Harmonic)
      bondStyles.insert("harmonic");
    else if (b.style == FLBondStyle::Morse)
      bondStyles.insert("morse");
    else
      bondStyles.insert("class2");
  }
  if (bondStyles.empty()) bondStyles.insert("harmonic");

  std::set<std::string> angleStyles;
  for (const auto& [_, a] : ff.angles)
  {
    if (a.style == FLAngleStyle::CosinePeriodic)
      angleStyles.insert("cosine/periodic");
    else if (a.style == FLAngleStyle::Fourier)
      angleStyles.insert("fourier");
    else
      angleStyles.insert("harmonic");
  }
  if (angleStyles.empty()) angleStyles.insert("cosine/periodic");

  std::set<std::string> dihedralStyles;
  for (const auto& [_, d] : ff.dihedrals)
  {
    dihedralStyles.insert(d.style == FLDihedralStyle::Opls ? "opls" : "harmonic");
  }
  if (dihedralStyles.empty()) dihedralStyles.insert("harmonic");

  std::set<std::string> improperStyles;
  for (const auto& [_, im] : ff.impropers)
  {
    improperStyles.insert(im.style == FLImproperStyle::HarmonicAngle ? "oop/harmonic" : "fourier");
  }
  if (improperStyles.empty()) improperStyles.insert("fourier");

  const bool hybridBonds = (bondStyles.size() > 1uz);
  const bool hybridAngles = (angleStyles.size() > 1uz);
  const bool hybridDihedrals = (dihedralStyles.size() > 1uz);
  const bool hybridImpropers = (improperStyles.size() > 1uz);

  auto formatStyleLine = [](std::string_view cmd, const std::set<std::string>& styles) -> std::string
  {
    if (styles.size() == 1uz)
    {
      return std::format("{} {}", cmd, *styles.begin());
    }
    std::string line = std::format("{} hybrid", cmd);
    for (const std::string& st : styles)
    {
      line += ' ';
      line += st;
    }
    return line;
  };

  {
    std::ofstream sout(stylesPath);
    if (!sout)
    {
      throw std::runtime_error(std::format("[FrenkelLadd]: cannot write styles file '{}'", stylesPath.string()));
    }
    std::print(sout, "units real\natom_style full\nboundary p p p\n");
    if (ff.dielectric != 1.0)
    {
      std::print(sout, "dielectric {:.17g}\n", ff.dielectric);
    }
    const double rcCoul = (ff.coulombCutoffA > 0.0) ? ff.coulombCutoffA : ff.cutoffA;
    if (ff.coulombStyle == FLCoulombStyle::None)
    {
      std::print(sout, "pair_style lj/cut {:.17g}\n", ff.cutoffA);
    }
    else if (ff.coulombStyle == FLCoulombStyle::Cut)
    {
      if (std::abs(rcCoul - ff.cutoffA) < 1.0e-14)
        std::print(sout, "pair_style lj/cut/coul/cut {:.17g}\n", ff.cutoffA);
      else
        std::print(sout, "pair_style lj/cut/coul/cut {:.17g} {:.17g}\n", ff.cutoffA, rcCoul);
    }
    else
    {
      const std::string_view ps = (ff.coulombStyle == FLCoulombStyle::Dsf) ? "lj/cut/coul/dsf" : "lj/cut/coul/wolf";
      if (std::abs(rcCoul - ff.cutoffA) < 1.0e-14)
        std::print(sout, "pair_style {} {:.17g} {:.17g}\n", ps, ff.coulombAlpha, ff.cutoffA);
      else
        std::print(sout, "pair_style {} {:.17g} {:.17g} {:.17g}\n", ps, ff.coulombAlpha, ff.cutoffA, rcCoul);
    }
    std::print(sout, "{}\n", formatStyleLine("bond_style", bondStyles));
    std::print(sout, "{}\n", formatStyleLine("angle_style", angleStyles));
    std::print(sout, "{}\n", formatStyleLine("dihedral_style", dihedralStyles));
    std::print(sout, "{}\n", formatStyleLine("improper_style", improperStyles));
    if (ff.specialLJ == ff.specialCoulomb)
    {
      std::print(sout, "special_bonds lj/coul {:.17g} {:.17g} {:.17g}\n", ff.specialLJ[0], ff.specialLJ[1],
                 ff.specialLJ[2]);
    }
    else
    {
      std::print(sout, "special_bonds lj {:.17g} {:.17g} {:.17g} coul {:.17g} {:.17g} {:.17g}\n", ff.specialLJ[0],
                 ff.specialLJ[1], ff.specialLJ[2], ff.specialCoulomb[0], ff.specialCoulomb[1], ff.specialCoulomb[2]);
    }
    std::print(sout, "pair_modify mix {} shift {} tail no\n", ff.geometricMixing ? "geometric" : "arithmetic",
               ff.shiftPotential ? "yes" : "no");
  }

  constexpr double kRadToDeg = 180.0 / std::numbers::pi;
  {
    std::ofstream cout(coefficientsPath);
    if (!cout)
    {
      throw std::runtime_error(
          std::format("[FrenkelLadd]: cannot write coefficients file '{}'", coefficientsPath.string()));
    }
    for (const auto& [typeId, m] : ff.masses)
    {
      std::print(cout, "mass {} {:.17g}\n", typeId, m);
    }
    for (const auto& [typeId, b] : ff.bonds)
    {
      if (b.style == FLBondStyle::Harmonic)
      {
        if (hybridBonds)
          std::print(cout, "bond_coeff {} harmonic {:.17g} {:.17g}\n", typeId, b.kKcalMolA2, b.r0A);
        else
          std::print(cout, "bond_coeff {} {:.17g} {:.17g}\n", typeId, b.kKcalMolA2, b.r0A);
      }
      else if (b.style == FLBondStyle::Morse)
      {
        if (hybridBonds)
          std::print(cout, "bond_coeff {} morse {:.17g} {:.17g} {:.17g}\n", typeId, b.kKcalMolA2, b.param3, b.r0A);
        else
          std::print(cout, "bond_coeff {} {:.17g} {:.17g} {:.17g}\n", typeId, b.kKcalMolA2, b.param3, b.r0A);
      }
      else
      {
        if (hybridBonds)
          std::print(cout, "bond_coeff {} class2 {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, b.r0A, b.kKcalMolA2,
                     b.param3, b.param4);
        else
          std::print(cout, "bond_coeff {} {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, b.r0A, b.kKcalMolA2, b.param3,
                     b.param4);
      }
    }
    for (const auto& [typeId, a] : ff.angles)
    {
      if (a.style == FLAngleStyle::CosinePeriodic)
      {
        if (hybridAngles)
          std::print(cout, "angle_coeff {} cosine/periodic {:.17g} {:.17g} {}\n", typeId, a.kOrC, a.c0OrB,
                     a.periodicityN);
        else
          std::print(cout, "angle_coeff {} {:.17g} {:.17g} {}\n", typeId, a.kOrC, a.c0OrB, a.periodicityN);
      }
      else if (a.style == FLAngleStyle::Fourier)
      {
        if (hybridAngles)
          std::print(cout, "angle_coeff {} fourier {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, a.kOrC, a.c0OrB, a.c1,
                     a.c2);
        else
          std::print(cout, "angle_coeff {} {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, a.kOrC, a.c0OrB, a.c1, a.c2);
      }
      else
      {
        if (hybridAngles)
          std::print(cout, "angle_coeff {} harmonic {:.17g} {:.17g}\n", typeId, a.kOrC, a.c0OrB * kRadToDeg);
        else
          std::print(cout, "angle_coeff {} {:.17g} {:.17g}\n", typeId, a.kOrC, a.c0OrB * kRadToDeg);
      }
    }
    for (const auto& [typeId, d] : ff.dihedrals)
    {
      if (d.style == FLDihedralStyle::Harmonic)
      {
        if (hybridDihedrals)
          std::print(cout, "dihedral_coeff {} harmonic {:.17g} {} {}\n", typeId, d.kKcalMol, d.signD, d.periodicityN);
        else
          std::print(cout, "dihedral_coeff {} {:.17g} {} {}\n", typeId, d.kKcalMol, d.signD, d.periodicityN);
      }
      else
      {
        if (hybridDihedrals)
          std::print(cout, "dihedral_coeff {} opls {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, d.kKcalMol, d.k2KcalMol,
                     d.k3KcalMol, d.k4KcalMol);
        else
          std::print(cout, "dihedral_coeff {} {:.17g} {:.17g} {:.17g} {:.17g}\n", typeId, d.kKcalMol, d.k2KcalMol,
                     d.k3KcalMol, d.k4KcalMol);
      }
    }
    for (const auto& [typeId, im] : ff.impropers)
    {
      if (im.style == FLImproperStyle::Fourier)
      {
        if (hybridImpropers)
          std::print(cout, "improper_coeff {} fourier {:.17g} {:.17g} {:.17g} {:.17g} {}\n", typeId, im.kKcalMol, im.c0,
                     im.c1, im.c2, im.allFlag);
        else
          std::print(cout, "improper_coeff {} {:.17g} {:.17g} {:.17g} {:.17g} {}\n", typeId, im.kKcalMol, im.c0, im.c1,
                     im.c2, im.allFlag);
      }
      else
      {
        if (hybridImpropers)
          std::print(cout, "improper_coeff {} oop/harmonic {:.17g} {:.17g}\n", typeId, im.kKcalMol, im.c0 * kRadToDeg);
        else
          std::print(cout, "improper_coeff {} {:.17g} {:.17g}\n", typeId, im.kKcalMol, im.c0 * kRadToDeg);
      }
    }
    for (const auto& [typeId, p] : ff.pairSelf)
    {
      std::print(cout, "pair_coeff {} {} {:.17g} {:.17g}\n", typeId, typeId, p.epsilonKcalMol, p.sigmaA);
    }
    for (const auto& [pairKey, p] : ff.pairCross)
    {
      std::print(cout, "pair_coeff {} {} {:.17g} {:.17g}\n", pairKey.first, pairKey.second, p.epsilonKcalMol, p.sigmaA);
    }
  }
}

FLDumpFrame readLammpsDumpFrame(const std::filesystem::path& dumpPath)
{
  std::ifstream file(dumpPath);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot open LAMMPS dump '{}'", dumpPath.string()));
  }

  FLDumpFrame frame{};
  std::string line;
  auto nextLine = [&](std::string_view expectedPrefix)
  {
    if (!std::getline(file, line))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: unexpected EOF expecting '{}' in '{}'", expectedPrefix, dumpPath.string()));
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!expectedPrefix.empty() && !line.starts_with(expectedPrefix))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: expected '{}' but got '{}' in '{}'", expectedPrefix, line, dumpPath.string()));
    }
  };

  nextLine("ITEM: TIMESTEP");
  nextLine("");
  frame.timestep = parseSizeChecked(stripComment(line), dumpPath.string());

  nextLine("ITEM: NUMBER OF ATOMS");
  nextLine("");
  const std::size_t nAtoms = parseSizeChecked(stripComment(line), dumpPath.string());

  nextLine("ITEM: BOX BOUNDS");
  const bool triclinicBounds = (line.find("xy xz yz") != std::string::npos);
  std::array<std::array<double, 3>, 3> bounds{};
  for (std::size_t axis = 0; axis < 3; ++axis)
  {
    nextLine("");
    const std::vector<std::string> words = splitWords(line);
    if ((triclinicBounds && words.size() != 3) || (!triclinicBounds && words.size() != 2))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: malformed BOX BOUNDS row in '{}'", dumpPath.string()));
    }
    bounds[axis][0] = parseDoubleChecked(words[0], dumpPath.string());
    bounds[axis][1] = parseDoubleChecked(words[1], dumpPath.string());
    bounds[axis][2] = triclinicBounds ? parseDoubleChecked(words[2], dumpPath.string()) : 0.0;
  }
  frame.cell = triclinicBounds ? FLCell::fromLammpsDumpBoundingBox(bounds[0][0], bounds[0][1], bounds[1][0],
                                                                   bounds[1][1], bounds[2][0], bounds[2][1],
                                                                   bounds[0][2], bounds[1][2], bounds[2][2])
                               : FLCell::fromLammpsBounds(bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1],
                                                          bounds[2][0], bounds[2][1]);

  nextLine("ITEM: ATOMS");
  const std::vector<std::string> columns = splitWords(line.substr(std::string_view("ITEM: ATOMS").size()));
  auto colIndex = [&](std::string_view name) -> std::optional<std::size_t>
  {
    for (std::size_t i = 0; i < columns.size(); ++i)
    {
      if (columns[i] == name) return i;
    }
    return std::nullopt;
  };

  const auto idCol = colIndex("id");
  const auto typeCol = colIndex("type");
  if (!idCol.has_value() || !typeCol.has_value())
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd]: dump '{}' must include 'id' and 'type' columns", dumpPath.string()));
  }
  const auto xCol = colIndex("x");
  const auto yCol = colIndex("y");
  const auto zCol = colIndex("z");
  const auto ixCol = colIndex("ix");
  const auto iyCol = colIndex("iy");
  const auto izCol = colIndex("iz");
  const auto fxCol = colIndex("fx");
  const auto fyCol = colIndex("fy");
  const auto fzCol = colIndex("fz");

  frame.hasCoordinates = (xCol.has_value() && yCol.has_value() && zCol.has_value());
  frame.hasImages = (ixCol.has_value() && iyCol.has_value() && izCol.has_value());
  frame.hasForces = (fxCol.has_value() && fyCol.has_value() && fzCol.has_value());

  frame.ids.reserve(nAtoms);
  frame.types.reserve(nAtoms);
  if (frame.hasCoordinates) frame.positions.reserve(nAtoms);
  if (frame.hasImages) frame.images.reserve(nAtoms);
  if (frame.hasForces) frame.forces.reserve(nAtoms);

  std::vector<bool> seen(nAtoms + 1, false);
  for (std::size_t row = 0; row < nAtoms; ++row)
  {
    nextLine("");
    const std::vector<std::string> words = splitWords(line);
    if (words.size() != columns.size())
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: column mismatch at atom row {} in '{}'", row + 1, dumpPath.string()));
    }
    const std::size_t id = parseSizeChecked(words[*idCol], dumpPath.string());
    const std::size_t type = parseSizeChecked(words[*typeCol], dumpPath.string());
    if (id < 1 || id > nAtoms || seen[id])
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: duplicate or out-of-range atom ID {} in '{}'", id, dumpPath.string()));
    }
    seen[id] = true;
    frame.ids.push_back(id);
    frame.types.push_back(type);
    if (frame.hasCoordinates)
    {
      frame.positions.emplace_back(parseDoubleChecked(words[*xCol], dumpPath.string()),
                                   parseDoubleChecked(words[*yCol], dumpPath.string()),
                                   parseDoubleChecked(words[*zCol], dumpPath.string()));
    }
    if (frame.hasImages)
    {
      frame.images.emplace_back(parseIntChecked(words[*ixCol], dumpPath.string()),
                                parseIntChecked(words[*iyCol], dumpPath.string()),
                                parseIntChecked(words[*izCol], dumpPath.string()));
    }
    if (frame.hasForces)
    {
      frame.forces.emplace_back(parseDoubleChecked(words[*fxCol], dumpPath.string()),
                                parseDoubleChecked(words[*fyCol], dumpPath.string()),
                                parseDoubleChecked(words[*fzCol], dumpPath.string()));
    }
  }
  return frame;
}

void applyDumpCoordinatesAndImages(FLLammpsDataFile& data, const FLDumpFrame& dump)
{
  if (!dump.hasCoordinates || !dump.hasImages || dump.ids.size() != data.atoms.size())
  {
    throw std::invalid_argument("[FrenkelLadd]: dump frame must provide complete coordinates and image flags");
  }
  data.cell = dump.cell;
  std::vector<std::size_t> idToSlot(data.atoms.size() + 1, std::numeric_limits<std::size_t>::max());
  for (std::size_t slot = 0; slot < data.atoms.size(); ++slot)
  {
    idToSlot[data.atoms[slot].id] = slot;
  }
  for (std::size_t k = 0; k < dump.ids.size(); ++k)
  {
    const std::size_t id = dump.ids[k];
    const std::size_t slot = idToSlot[id];
    if (data.atoms[slot].type != dump.types[k])
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: atom ID {} type mismatch between data ({}) and dump ({})",
                                              id, data.atoms[slot].type, dump.types[k]));
    }
    data.atoms[slot].position = dump.positions[k];
    data.atoms[slot].image = dump.images[k];
  }
}

void writeLammpsDataFile(const std::filesystem::path& path, const FLLammpsDataFile& data,
                         std::string_view commentOverride)
{
  std::ofstream out(path);
  if (!out)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot write LAMMPS data file '{}'", path.string()));
  }

  const std::string_view header = commentOverride.empty() ? std::string_view(data.headerComment) : commentOverride;
  std::print(out, "{}\n\n", header);
  std::print(out, "{} atoms\n{} bonds\n{} angles\n{} dihedrals\n{} impropers\n\n", data.atoms.size(), data.bonds.size(),
             data.angles.size(), data.dihedrals.size(), data.impropers.size());
  std::print(out, "{} atom types\n{} bond types\n{} angle types\n{} dihedral types\n{} improper types\n\n",
             data.atomTypes, data.bondTypes, data.angleTypes, data.dihedralTypes, data.improperTypes);

  std::print(out, "{:.17g} {:.17g} xlo xhi\n", data.cell.origin.x, data.cell.origin.x + data.cell.lx);
  std::print(out, "{:.17g} {:.17g} ylo yhi\n", data.cell.origin.y, data.cell.origin.y + data.cell.ly);
  std::print(out, "{:.17g} {:.17g} zlo zhi\n", data.cell.origin.z, data.cell.origin.z + data.cell.lz);
  std::print(out, "{:.17g} {:.17g} {:.17g} xy xz yz\n\n", data.cell.xy, data.cell.xz, data.cell.yz);

  std::print(out, "Masses\n\n");
  for (const auto& [typeId, mass] : data.masses)
  {
    const auto it = data.typeLabels.find(typeId);
    if (it != data.typeLabels.end() && !it->second.empty())
    {
      std::print(out, "{} {:.17g} # {}\n", typeId, mass, it->second);
    }
    else
    {
      std::print(out, "{} {:.17g}\n", typeId, mass);
    }
  }

  std::vector<const FLAtomRecord*> sortedAtoms;
  sortedAtoms.reserve(data.atoms.size());
  for (const FLAtomRecord& atom : data.atoms) sortedAtoms.push_back(&atom);
  std::ranges::sort(sortedAtoms, [](const FLAtomRecord* a, const FLAtomRecord* b) { return a->id < b->id; });

  std::print(out, "\nAtoms # full\n\n");
  for (const FLAtomRecord* atom : sortedAtoms)
  {
    std::print(out, "{} {} {} {:.17g} {:.17g} {:.17g} {:.17g} {} {} {}\n", atom->id, atom->molecule, atom->type,
               atom->charge, atom->position.x, atom->position.y, atom->position.z, atom->image.x, atom->image.y,
               atom->image.z);
  }

  auto writeSection = [&](std::string_view title, const std::vector<FLBondedRecord>& records)
  {
    if (records.empty()) return;
    std::print(out, "\n{}\n\n", title);
    for (std::size_t idx = 0; idx < records.size(); ++idx)
    {
      const FLBondedRecord& rec = records[idx];
      std::print(out, "{} {}", rec.id == 0 ? (idx + 1) : rec.id, rec.type);
      for (std::size_t atomId : rec.atomIds)
      {
        std::print(out, " {}", atomId);
      }
      std::print(out, "\n");
    }
  };
  writeSection("Bonds", data.bonds);
  writeSection("Angles", data.angles);
  writeSection("Dihedrals", data.dihedrals);
  writeSection("Impropers", data.impropers);
}

namespace
{
void writeDumpHeader(std::ostream& out, std::size_t timestep, std::size_t atomCount, const FLCell& cell,
                     std::string_view atomColumns)
{
  const double xlo = cell.origin.x;
  const double xhi = cell.origin.x + cell.lx;
  const double ylo = cell.origin.y;
  const double yhi = cell.origin.y + cell.ly;
  const double zlo = cell.origin.z;
  const double zhi = cell.origin.z + cell.lz;

  const double xloBound = xlo + std::min({0.0, cell.xy, cell.xz, cell.xy + cell.xz});
  const double xhiBound = xhi + std::max({0.0, cell.xy, cell.xz, cell.xy + cell.xz});
  const double yloBound = ylo + std::min(0.0, cell.yz);
  const double yhiBound = yhi + std::max(0.0, cell.yz);

  std::print(out, "ITEM: TIMESTEP\n{}\nITEM: NUMBER OF ATOMS\n{}\n", timestep, atomCount);
  std::print(out, "ITEM: BOX BOUNDS xy xz yz pp pp pp\n");
  std::print(out, "{:.17g} {:.17g} {:.17g}\n", xloBound, xhiBound, cell.xy);
  std::print(out, "{:.17g} {:.17g} {:.17g}\n", yloBound, yhiBound, cell.xz);
  std::print(out, "{:.17g} {:.17g} {:.17g}\n", zlo, zhi, cell.yz);
  std::print(out, "ITEM: ATOMS {}\n", atomColumns);
}
}  // namespace

void writeLammpsPositionDump(const std::filesystem::path& path, std::size_t timestep, const FLCell& cell,
                             std::span<const FLAtomRecord> atoms)
{
  std::ofstream out(path);
  if (!out)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot write dump '{}'", path.string()));
  }
  writeDumpHeader(out, timestep, atoms.size(), cell, "id type x y z ix iy iz");
  std::vector<std::size_t> order(atoms.size());
  std::iota(order.begin(), order.end(), 0uz);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return atoms[a].id < atoms[b].id; });
  for (std::size_t slot : order)
  {
    const FLAtomRecord& atom = atoms[slot];
    std::print(out, "{} {} {:.17g} {:.17g} {:.17g} {} {} {}\n", atom.id, atom.type, atom.position.x, atom.position.y,
               atom.position.z, atom.image.x, atom.image.y, atom.image.z);
  }
}

void writeLammpsForceDump(const std::filesystem::path& path, std::size_t timestep, const FLCell& cell,
                          std::span<const FLAtomRecord> atoms, std::span<const double3> forcesBySlot)
{
  if (atoms.size() != forcesBySlot.size())
  {
    throw std::invalid_argument("[FrenkelLadd]: atoms and forcesBySlot size mismatch in writeLammpsForceDump");
  }
  std::ofstream out(path);
  if (!out)
  {
    throw std::runtime_error(std::format("[FrenkelLadd]: cannot write force dump '{}'", path.string()));
  }
  writeDumpHeader(out, timestep, atoms.size(), cell, "id type fx fy fz");
  std::vector<std::size_t> order(atoms.size());
  std::iota(order.begin(), order.end(), 0uz);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return atoms[a].id < atoms[b].id; });
  for (std::size_t slot : order)
  {
    const FLAtomRecord& atom = atoms[slot];
    const double3& f = forcesBySlot[slot];
    std::print(out, "{} {} {:.17g} {:.17g} {:.17g}\n", atom.id, atom.type, f.x, f.y, f.z);
  }
}

nlohmann::json FLEnergyComponents::toJson() const
{
  return {{"ebond", this->ebond}, {"eangle", this->eangle}, {"edihed", this->edihed}, {"eimp", this->eimp},
          {"evdwl", this->evdwl}, {"ecoul", this->ecoul},   {"etail", this->etail},   {"pe", this->pe}};
}

std::size_t FLState::slotForAtomId(std::size_t atomId) const
{
  if (atomId < 1 || atomId >= this->idToSlot.size())
  {
    throw std::out_of_range(std::format("[FrenkelLadd]: atom ID {} out of range", atomId));
  }
  return this->idToSlot[atomId];
}

double3 FLState::unwrappedPositionBySlot(std::size_t slot) const
{
  return this->cell.unwrapPosition(this->atoms[slot].position, this->atoms[slot].image);
}

double3 FLState::unwrappedPositionById(std::size_t atomId) const
{
  return this->unwrappedPositionBySlot(this->slotForAtomId(atomId));
}

double3 FLState::computeUnwrappedCOM() const
{
  ExactAccumulator cx{};
  ExactAccumulator cy{};
  ExactAccumulator cz{};
  for (std::size_t slot = 0; slot < this->atoms.size(); ++slot)
  {
    const double3 ru = this->unwrappedPositionBySlot(slot);
    const double m = this->massesBySlot[slot];
    cx.add(m * ru.x);
    cy.add(m * ru.y);
    cz.add(m * ru.z);
  }
  return double3(cx.total() / this->totalMassU, cy.total() / this->totalMassU, cz.total() / this->totalMassU);
}

void FLState::wrapAllPositions()
{
  for (FLAtomRecord& atom : this->atoms)
  {
    this->cell.wrapPositionAndUpdateImage(atom.position, atom.image);
  }
}

struct FastSpinBarrier
{
  std::size_t total{1};
  alignas(64) std::atomic<std::size_t> arrived{0};
  alignas(64) std::atomic<std::uint64_t> generation{0};
  alignas(64) std::atomic<std::size_t> sleepers{0};

  explicit FastSpinBarrier(std::size_t count) noexcept : total(count) {}

  void arrive_and_wait() noexcept
  {
    if (this->total <= 1) return;
    const std::uint64_t gen = this->generation.load(std::memory_order_acquire);
    const std::size_t n = this->arrived.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (n == this->total)
    {
      this->arrived.store(0, std::memory_order_relaxed);
      this->generation.store(gen + 1, std::memory_order_seq_cst);
      if (this->sleepers.load(std::memory_order_seq_cst) > 0)
      {
        this->generation.notify_all();
      }
      return;
    }

    constexpr std::uint32_t kSpinIters = 32768u;
    for (std::uint32_t spin = 0; spin < kSpinIters; ++spin)
    {
      if (this->generation.load(std::memory_order_acquire) != gen)
      {
        return;
      }
#if RASPA_FL_X86_AVX2_DISPATCH
      _mm_pause();
#endif
    }

    this->sleepers.fetch_add(1, std::memory_order_seq_cst);
    while (this->generation.load(std::memory_order_seq_cst) == gen)
    {
      this->generation.wait(gen, std::memory_order_relaxed);
    }
    this->sleepers.fetch_sub(1, std::memory_order_relaxed);
  }
};

struct FLForceFieldEvaluator::WorkerPool
{
  enum class TaskKind : std::uint8_t
  {
    Idle = 0,
    Evaluate = 1,
    ParallelFor = 2,
    Stop = 3
  };

  std::size_t numThreads{1};
  FLForceFieldEvaluator* parent{nullptr};
  TaskKind task{TaskKind::Idle};

  // Evaluate task parameters
  const FLState* evalStatePtr{nullptr};
  bool needUnwrapFlag{false};
  bool needSkinCheckFlag{false};
  bool strictZeroSkinFlag{false};
  double maxAllowedDispSq{0.0};
  bool computeVirialFlag{true};
  bool computeEnergyFlag{true};

  // ParallelFor task parameters
  std::size_t pforCount{0};
  std::size_t pforGrain{1};
  FLForceFieldEvaluator::ParallelRangeFn pforFn{nullptr};
  void* pforCtx{nullptr};

  // Cache-line-isolated dynamic work-stealing counters & flags
  alignas(64) std::atomic<std::size_t> nextPrepChunk{0};
  alignas(64) std::atomic<std::size_t> nextLocalChunk{0};
  alignas(64) std::atomic<std::size_t> nextPruneSnapChunk{0};
  alignas(64) std::atomic<std::size_t> nextClusterTile{0};
  alignas(64) std::atomic<std::size_t> nextBondedTask{0};
  alignas(64) std::atomic<std::size_t> nextReduceJChunk{0};
  alignas(64) std::atomic<std::size_t> nextGatherChunk{0};
  alignas(64) std::atomic<std::size_t> nextPforChunk{0};
  alignas(64) std::atomic<std::uint32_t> anyRebuildNeeded{0};
  alignas(64) std::atomic<std::uint32_t> anyPruneNeeded{0};

  FastSpinBarrier startBarrier;
  FastSpinBarrier barrier1;
  FastSpinBarrier barrier2;
  FastSpinBarrier midBarrier;
  FastSpinBarrier reduceBarrier;
  FastSpinBarrier finishBarrier;
  std::vector<std::jthread> workers{};

  WorkerPool(std::size_t nThreads, FLForceFieldEvaluator* ownerPtr)
      : numThreads(nThreads),
        parent(ownerPtr),
        startBarrier(nThreads),
        barrier1(nThreads),
        barrier2(nThreads),
        midBarrier(nThreads),
        reduceBarrier(nThreads),
        finishBarrier(nThreads)
  {
    workers.reserve(nThreads - 1);
    for (std::size_t tid = 1; tid < nThreads; ++tid)
    {
      workers.emplace_back([this, tid]() { this->workerMain(tid); });
    }
  }

  ~WorkerPool()
  {
    this->task = TaskKind::Stop;
    this->startBarrier.arrive_and_wait();
    for (std::jthread& w : this->workers)
    {
      if (w.joinable()) w.join();
    }
  }

  void runParallelForWorker(std::size_t tid)
  {
    const std::size_t count = this->pforCount;
    const std::size_t grain = this->pforGrain;
    const std::size_t numChunks = (count + grain - 1uz) / grain;
    for (;;)
    {
      const std::size_t c = this->nextPforChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (c >= numChunks) break;
      const std::size_t beg = c * grain;
      const std::size_t end = std::min(count, beg + grain);
      this->pforFn(beg, end, tid, this->pforCtx);
    }
  }

  void workerMain(std::size_t tid)
  {
    for (;;)
    {
      this->startBarrier.arrive_and_wait();
      const TaskKind k = this->task;
      if (k == TaskKind::Stop)
      {
        return;
      }
      if (k == TaskKind::Evaluate)
      {
        this->parent->executeWorkerEvaluate(tid);
      }
      else if (k == TaskKind::ParallelFor)
      {
        this->runParallelForWorker(tid);
        this->finishBarrier.arrive_and_wait();
      }
    }
  }
};

struct FLForceFieldEvaluator::ClusterWorkspace
{
  struct FastBondTerm
  {
    std::uint32_t coeffType{};
    std::uint32_t s0{};
    std::uint32_t s1{};
    std::uint32_t shift1From0{};
  };

  struct FastAngleCoeff
  {
    std::uint8_t style{0};  // 0 = CosinePeriodic, 1 = Fourier, 2 = HarmonicTheta
    int periodicityN{1};
    double c0{0.0};
    double c1{0.0};
    double c2{0.0};
    double d2{0.0};
  };

  struct FastAngleTerm
  {
    std::uint32_t coeffType{};
    std::uint32_t s0{};
    std::uint32_t s1{};
    std::uint32_t s2{};
    std::uint32_t shift0From1{};
    std::uint32_t shift2From1{};
  };

  struct FastDihedralCoeff
  {
    std::uint8_t style{0};  // 0 = Harmonic, 1 = Opls
    int periodicityN{1};
    double p0{0.0};
    double p1{0.0};
    double p2{0.0};
    double p3{0.0};
    double p4{0.0};
  };

  struct FastDihedralTerm
  {
    std::uint32_t coeffType{};
    std::uint32_t s0{};
    std::uint32_t s1{};
    std::uint32_t s2{};
    std::uint32_t s3{};
    std::uint32_t shift1From0{};
    std::uint32_t shift2From1{};
    std::uint32_t shift3From2{};
  };

  struct FastImproperGroup
  {
    std::uint32_t sCenter{};
    std::uint32_t sNb[3]{};
    std::uint32_t shiftNb[3]{};
    std::uint32_t coeffType[3]{};
    std::uint8_t p1[3]{};
    std::uint8_t p2[3]{};
    std::uint8_t p3[3]{};
  };

  struct FastFallbackImproper
  {
    std::uint32_t coeffType{};
    std::uint32_t s0{};
    std::uint32_t s1{};
    std::uint32_t s2{};
    std::uint32_t s3{};
    std::uint32_t shift1{};
    std::uint32_t shift2{};
    std::uint32_t shift3{};
  };

  struct FastSpecialPairTerm
  {
    std::uint32_t s0{};
    std::uint32_t s1{};
    std::uint32_t shift1From0{};
    double scaleLJ{0.0};
    double scaleCoul{0.0};
  };

  struct BondedTaskDesc
  {
    std::uint8_t kind{};
    std::uint32_t begin{};
    std::uint32_t end{};
  };

  struct ClusterTile
  {
    std::size_t icBegin{0};
    std::size_t icEnd{0};
    std::vector<std::uint32_t> outerStart{};
    std::vector<std::uint32_t> outerJC{};
    std::vector<std::uint32_t> outerMask{};
    std::vector<std::uint32_t> prunedStart{};
    std::vector<std::uint32_t> prunedJC{};
    std::vector<std::uint32_t> prunedMask{};
  };

  struct RawCentralPair
  {
    std::uint32_t lo{};
    std::uint32_t hi{};
  };

  struct RawShiftedPair
  {
    std::uint32_t ownerOrIA{};
    std::uint32_t targetSlot{};
    std::uint32_t auxIdx{};
    int3 shift{};
  };

  struct RawGhost
  {
    std::uint32_t slot{};
    std::uint32_t shiftIdx{};
    std::size_t flatKey{0};
    double3 pos{};
  };

  struct PerThreadClusterData
  {
    std::vector<double> bondedFx{};
    std::vector<double> bondedFy{};
    std::vector<double> bondedFz{};

    std::vector<AlignedDouble4> clusterJFx{};
    std::vector<AlignedDouble4> clusterJFy{};
    std::vector<AlignedDouble4> clusterJFz{};

    // Persistent zero-allocation neighbor-list rebuild buffers
    std::vector<RawCentralPair> rawCentral{};
    std::vector<RawShiftedPair> rawShifted{};
    std::vector<std::uint32_t> iDegLocal{};
    std::vector<std::uint32_t> iWriteLocal{};
    std::vector<std::uint32_t> stampOfJC{};
    std::vector<std::uint32_t> entryOfJC{};
    std::uint32_t currentStamp{1};
  };

  bool hasAvx2{false};
  bool clusterActive{false};

  // Precomputed L1d-resident pair parameter tables (stride * stride)
  std::vector<double> lj1Table{};
  std::vector<double> lj2Table{};
  std::vector<double> lj3Table{};
  std::vector<double> lj4Table{};
  std::vector<double> ljOffsetTable{};

  // Precomputed bonded shift table (index 0 == (0, 0, 0))
  std::vector<int3> uniqueBondedShifts{};
  std::vector<double> bondedShiftX{};
  std::vector<double> bondedShiftY{};
  std::vector<double> bondedShiftZ{};

  // Spatially-sorted bonded terms, precomputed coefficients, and fine-grained dynamic task descriptors
  std::vector<FastAngleCoeff> fastAngleCoeffs{};
  std::vector<FastDihedralCoeff> fastDihedralCoeffs{};
  std::vector<FastBondTerm> fastBonds{};
  std::vector<FastAngleTerm> fastAngles{};
  std::vector<FastDihedralTerm> fastDihedrals{};
  std::vector<FastImproperGroup> fastImproperGroups{};
  std::vector<FastFallbackImproper> fastFallbackImpropers{};
  std::vector<FastSpecialPairTerm> fastSpecialPairs{};
  std::vector<BondedTaskDesc> bondedTasks{};

  FLCoulombStyle coulStyle{FLCoulombStyle::None};
  double ljRcSq{0.0};
  double coulRcSq{0.0};
  double qqrd2eEff{332.06371};
  double coulAlpha{0.20};
  double twoAlphaInvSqrtPi{0.0};
  double coulShiftA{0.0};
  double coulShiftB{0.0};

  // 4x4 Morton cluster nonbonded layout
  std::size_t iClusters{0};
  std::size_t iPadded{0};
  std::size_t nGhosts{0};
  std::size_t jClusters{0};
  std::size_t jPadded{0};

  std::vector<std::uint32_t> slotToILocal{};
  std::vector<std::uint32_t> iLocalToSlot{};
  std::vector<std::uint32_t> ghostSlot{};
  std::vector<std::uint32_t> ghostShiftIdx{};
  std::vector<std::uint32_t> ghostsOfSlotOffsets{};
  std::vector<std::uint32_t> ghostsOfSlotJLoc{};

  std::vector<AlignedDouble4> localX{};
  std::vector<AlignedDouble4> localY{};
  std::vector<AlignedDouble4> localZ{};
  std::vector<AlignedDouble4> localCharge{};
  std::vector<std::uint16_t> localType{};
  std::vector<std::size_t> iRowOffset{};

  std::vector<AlignedDouble4> clusterIFx{};
  std::vector<AlignedDouble4> clusterIFy{};
  std::vector<AlignedDouble4> clusterIFz{};

  std::vector<ClusterTile> clusterTiles{};
  std::vector<PerThreadClusterData> threadData{};

  // Dual-list pruning state (local primary + ghost coordinates at the last prune)
  double pruneSkinA{0.0};
  double innerCutoffSq{0.0};
  bool prunedValid{false};
  std::vector<AlignedDouble4> pruneLocalX{};
  std::vector<AlignedDouble4> pruneLocalY{};
  std::vector<AlignedDouble4> pruneLocalZ{};

  // Persistent zero-allocation rebuild scratch buffers
  std::vector<double3> sWrappedScratch{};
  std::vector<int3> wrapIntScratch{};
  std::vector<double3> posWrappedScratch{};
  std::vector<int> binHeadScratch{};
  std::vector<int> binNextScratch{};
  std::vector<std::pair<std::uint32_t, std::uint32_t>> mortonPrimaryScratch{};
  std::vector<std::pair<std::uint32_t, std::uint32_t>> mortonGhostScratch{};
  std::vector<RawGhost> rawGhostsScratch{};
  std::vector<std::uint32_t> rawGhostToSortedScratch{};
  std::vector<double3> shiftVecsScratch{};
  std::vector<int> ghostIdScratch{};
  std::vector<std::uint32_t> iStartScratch{};
  std::vector<std::uint32_t> iTargetsScratch{};
  std::vector<std::uint32_t> ghostDegScratch{};
  std::vector<std::uint32_t> ghostWriteScratch{};
  std::vector<std::uint32_t> centralDegScratch{};
  std::vector<std::uint32_t> shiftedDegScratch{};
  std::vector<std::uint32_t> cWriteScratch{};
  std::vector<std::uint32_t> sWriteScratch{};
};

namespace
{
#if RASPA_FL_X86_AVX2_DISPATCH
__attribute__((target("avx2,fma"))) bool skinExceededRangeAvx2(const double* __restrict rx, const double* __restrict ry,
                                                               const double* __restrict rz, const double* __restrict bx,
                                                               const double* __restrict by, const double* __restrict bz,
                                                               std::size_t begin, std::size_t end, double maxDispSq,
                                                               bool strictZero) noexcept
{
  const __m256d vThresh = _mm256_set1_pd(strictZero ? 0.0 : maxDispSq);
  std::size_t i = begin;
  for (; i + 4uz <= end; i += 4uz)
  {
    const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(rx + i), _mm256_loadu_pd(bx + i));
    const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(ry + i), _mm256_loadu_pd(by + i));
    const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(rz + i), _mm256_loadu_pd(bz + i));
    const __m256d dSq = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
    // _CMP_LE_OQ is false when dSq > thresh OR dSq is NaN.
    if (_mm256_movemask_pd(_mm256_cmp_pd(dSq, vThresh, _CMP_LE_OQ)) != 0xF)
    {
      return true;
    }
  }
  const double thresh = strictZero ? 0.0 : maxDispSq;
  for (; i < end; ++i)
  {
    const double dx = rx[i] - bx[i];
    const double dy = ry[i] - by[i];
    const double dz = rz[i] - bz[i];
    if (!(dx * dx + dy * dy + dz * dz <= thresh)) return true;
  }
  return false;
}

__attribute__((target("avx2,fma"))) bool checkPruneDispClustersAvx2(
    const AlignedDouble4* __restrict lx, const AlignedDouble4* __restrict ly, const AlignedDouble4* __restrict lz,
    const AlignedDouble4* __restrict px, const AlignedDouble4* __restrict py, const AlignedDouble4* __restrict pz,
    std::size_t cBegin, std::size_t cEnd, double maxDispSq) noexcept
{
  const __m256d vThresh = _mm256_set1_pd(maxDispSq);
  for (std::size_t c = cBegin; c < cEnd; ++c)
  {
    const __m256d dx = _mm256_sub_pd(_mm256_load_pd(lx[c].v), _mm256_load_pd(px[c].v));
    const __m256d dy = _mm256_sub_pd(_mm256_load_pd(ly[c].v), _mm256_load_pd(py[c].v));
    const __m256d dz = _mm256_sub_pd(_mm256_load_pd(lz[c].v), _mm256_load_pd(pz[c].v));
    const __m256d dSq = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
    if (_mm256_movemask_pd(_mm256_cmp_pd(dSq, vThresh, _CMP_LE_OQ)) != 0xF)
    {
      return true;
    }
  }
  return false;
}

__attribute__((target("avx2,fma"))) void addAlignedDouble4RangeAvx2(AlignedDouble4* __restrict dst,
                                                                    const AlignedDouble4* __restrict src,
                                                                    std::size_t count) noexcept
{
  for (std::size_t k = 0; k < count; ++k)
  {
    _mm256_store_pd(dst[k].v, _mm256_add_pd(_mm256_load_pd(dst[k].v), _mm256_load_pd(src[k].v)));
  }
}

__attribute__((target("avx2,fma"))) void pruneClusterTileAvx2(
    FLForceFieldEvaluator::ClusterWorkspace& cw, FLForceFieldEvaluator::ClusterWorkspace::ClusterTile& tile) noexcept
{
  const std::size_t icCount = tile.icEnd - tile.icBegin;
  tile.prunedStart.resize(icCount + 1uz);
  tile.prunedJC.clear();
  tile.prunedMask.clear();

  const AlignedDouble4* __restrict lx = cw.localX.data();
  const AlignedDouble4* __restrict ly = cw.localY.data();
  const AlignedDouble4* __restrict lz = cw.localZ.data();
  const std::uint32_t* __restrict oStart = tile.outerStart.data();
  const std::uint32_t* __restrict oJC = tile.outerJC.data();
  const std::uint32_t* __restrict oMask = tile.outerMask.data();
  const __m256d vCutSq = _mm256_set1_pd(cw.innerCutoffSq);

  for (std::size_t localIC = 0; localIC < icCount; ++localIC)
  {
    const std::size_t ic = tile.icBegin + localIC;
    tile.prunedStart[localIC] = static_cast<std::uint32_t>(tile.prunedJC.size());
    const double* __restrict xi = lx[ic].v;
    const double* __restrict yi = ly[ic].v;
    const double* __restrict zi = lz[ic].v;

    for (std::uint32_t e = oStart[localIC]; e < oStart[localIC + 1uz]; ++e)
    {
      const std::uint32_t jc = oJC[e];
      const std::uint32_t mask16 = oMask[e];
      const __m256d xj = _mm256_load_pd(lx[jc].v);
      const __m256d yj = _mm256_load_pd(ly[jc].v);
      const __m256d zj = _mm256_load_pd(lz[jc].v);
      std::uint32_t kept = 0u;
      for (std::uint32_t a = 0; a < 4u; ++a)
      {
        const std::uint32_t bits = (mask16 >> (4u * a)) & 0xFu;
        if (bits == 0u) continue;
        const __m256d dx = _mm256_sub_pd(xj, _mm256_set1_pd(xi[a]));
        const __m256d dy = _mm256_sub_pd(yj, _mm256_set1_pd(yi[a]));
        const __m256d dz = _mm256_sub_pd(zj, _mm256_set1_pd(zi[a]));
        const __m256d rSq = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        const auto within = static_cast<std::uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(rSq, vCutSq, _CMP_LT_OQ)));
        kept |= (bits & within) << (4u * a);
      }
      if (kept != 0u)
      {
        tile.prunedJC.push_back(jc);
        tile.prunedMask.push_back(kept);
      }
    }
  }
  tile.prunedStart[icCount] = static_cast<std::uint32_t>(tile.prunedJC.size());
}

__attribute__((target("avx2,fma"))) inline __m256d hsum4VectorsAvx2(__m256d v0, __m256d v1, __m256d v2,
                                                                    __m256d v3) noexcept
{
  const __m256d h01 = _mm256_hadd_pd(v0, v1);
  const __m256d h23 = _mm256_hadd_pd(v2, v3);
  const __m256d lo = _mm256_permute2f128_pd(h01, h23, 0x20);
  const __m256d hi = _mm256_permute2f128_pd(h01, h23, 0x31);
  return _mm256_add_pd(lo, hi);
}

template <bool ComputeEnergy>
__attribute__((target("avx2,fma"))) double evalClusterTileAvx2(
    FLForceFieldEvaluator::ClusterWorkspace& cw, const FLForceFieldEvaluator::ClusterWorkspace::ClusterTile& tile,
    FLForceFieldEvaluator::ClusterWorkspace::PerThreadClusterData& td, bool usePruned, double rcSq,
    std::atomic<int>& errCode) noexcept
{
  const std::size_t icCount = tile.icEnd - tile.icBegin;
  const AlignedDouble4* __restrict lx = cw.localX.data();
  const AlignedDouble4* __restrict ly = cw.localY.data();
  const AlignedDouble4* __restrict lz = cw.localZ.data();
  const std::uint16_t* __restrict lType = cw.localType.data();
  const std::size_t* __restrict rowOff = cw.iRowOffset.data();
  const double* __restrict tLj1 = cw.lj1Table.data();
  const double* __restrict tLj2 = cw.lj2Table.data();
  const double* __restrict tLj3 = cw.lj3Table.data();
  const double* __restrict tLj4 = cw.lj4Table.data();
  const double* __restrict tOff = cw.ljOffsetTable.data();

  AlignedDouble4* __restrict outIFx = cw.clusterIFx.data();
  AlignedDouble4* __restrict outIFy = cw.clusterIFy.data();
  AlignedDouble4* __restrict outIFz = cw.clusterIFz.data();
  AlignedDouble4* __restrict outJFx = td.clusterJFx.data();
  AlignedDouble4* __restrict outJFy = td.clusterJFy.data();
  AlignedDouble4* __restrict outJFz = td.clusterJFz.data();

  const std::uint32_t* __restrict bStart = usePruned ? tile.prunedStart.data() : tile.outerStart.data();
  const std::uint32_t* __restrict bJC = usePruned ? tile.prunedJC.data() : tile.outerJC.data();
  const std::uint32_t* __restrict bMask = usePruned ? tile.prunedMask.data() : tile.outerMask.data();

  const __m256d vRcSq = _mm256_set1_pd(rcSq);
  const __m256d vMinOverlapSq = _mm256_set1_pd(1.0e-16);
  const __m256d vOne = _mm256_set1_pd(1.0);
  const __m256d vTwelve = _mm256_set1_pd(12.0);
  const __m256d vSix = _mm256_set1_pd(6.0);

  ExactAccumulator eVdwAcc{};
  for (std::size_t localIC = 0; localIC < icCount; ++localIC)
  {
    const std::size_t ic = tile.icBegin + localIC;
    const std::size_t i0 = ic * 4uz;
    const double* __restrict xi = lx[ic].v;
    const double* __restrict yi = ly[ic].v;
    const double* __restrict zi = lz[ic].v;
    const std::size_t rows[4] = {rowOff[i0 + 0], rowOff[i0 + 1], rowOff[i0 + 2], rowOff[i0 + 3]};

    __m256d fix[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    __m256d fiy[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    __m256d fiz[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    [[maybe_unused]] __m256d vEClust = _mm256_setzero_pd();

    const std::uint32_t eBegin = bStart[localIC];
    const std::uint32_t eEnd = bStart[localIC + 1uz];

    for (std::uint32_t e = eBegin; e < eEnd; ++e)
    {
      const std::uint32_t jc = bJC[e];
      const std::uint32_t mask16 = bMask[e];
      const std::size_t j0 = static_cast<std::size_t>(jc) * 4uz;

      const __m256d xj = _mm256_load_pd(lx[jc].v);
      const __m256d yj = _mm256_load_pd(ly[jc].v);
      const __m256d zj = _mm256_load_pd(lz[jc].v);
      const std::uint16_t tj0 = lType[j0 + 0];
      const std::uint16_t tj1 = lType[j0 + 1];
      const std::uint16_t tj2 = lType[j0 + 2];
      const std::uint16_t tj3 = lType[j0 + 3];
      const bool uniformJType = (tj0 == tj1) && (tj2 == tj3) && (tj0 == tj2);

      __m256d fjx = _mm256_setzero_pd();
      __m256d fjy = _mm256_setzero_pd();
      __m256d fjz = _mm256_setzero_pd();

      for (std::uint32_t a = 0; a < 4u; ++a)
      {
        const std::uint32_t bits = (mask16 >> (4u * a)) & 0xFu;
        if (bits == 0u) continue;

        const __m256d dx = _mm256_sub_pd(xj, _mm256_set1_pd(xi[a]));
        const __m256d dy = _mm256_sub_pd(yj, _mm256_set1_pd(yi[a]));
        const __m256d dz = _mm256_sub_pd(zj, _mm256_set1_pd(zi[a]));
        const __m256d rSq = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        const __m256d inList = _mm256_load_pd(reinterpret_cast<const double*>(kAvx2RowMaskBits[bits]));
        // _CMP_NGE_UQ is true when rSq < rcSq OR rSq is NaN, so NaNs on listed pairs are never masked out silently.
        const __m256d active = _mm256_and_pd(_mm256_cmp_pd(rSq, vRcSq, _CMP_NGE_UQ), inList);
        if (_mm256_movemask_pd(active) == 0) continue;

        // _CMP_NGT_UQ is true when rSq <= 1e-16 OR rSq is NaN.
        if (_mm256_movemask_pd(_mm256_and_pd(active, _mm256_cmp_pd(rSq, vMinOverlapSq, _CMP_NGT_UQ))) != 0) [[unlikely]]
        {
          errCode.store(3, std::memory_order_relaxed);
          return 0.0;
        }

        const __m256d rSqSafe = _mm256_blendv_pd(vOne, rSq, active);
        const __m256d r2inv = _mm256_and_pd(active, _mm256_div_pd(vOne, rSqSafe));
        const __m256d r4inv = _mm256_mul_pd(r2inv, r2inv);
        const __m256d r6inv = _mm256_mul_pd(r4inv, r2inv);

        const std::size_t row = rows[a];
        __m256d fpair;
        if constexpr (ComputeEnergy)
        {
          __m256d vLj3;
          __m256d vLj4;
          __m256d vOff;
          if (uniformJType)
          {
            const std::size_t idx = row + tj0;
            vLj3 = _mm256_set1_pd(tLj3[idx]);
            vLj4 = _mm256_set1_pd(tLj4[idx]);
            vOff = _mm256_set1_pd(tOff[idx]);
          }
          else
          {
            vLj3 = _mm256_set_pd(tLj3[row + tj3], tLj3[row + tj2], tLj3[row + tj1], tLj3[row + tj0]);
            vLj4 = _mm256_set_pd(tLj4[row + tj3], tLj4[row + tj2], tLj4[row + tj1], tLj4[row + tj0]);
            vOff = _mm256_set_pd(tOff[row + tj3], tOff[row + tj2], tOff[row + tj1], tOff[row + tj0]);
          }
          const __m256d uPair = _mm256_fmsub_pd(r6inv, _mm256_fmsub_pd(vLj3, r6inv, vLj4), _mm256_and_pd(active, vOff));
          vEClust = _mm256_add_pd(vEClust, uPair);
          fpair = _mm256_mul_pd(_mm256_mul_pd(r2inv, r6inv),
                                _mm256_fmsub_pd(vTwelve, _mm256_mul_pd(vLj3, r6inv), _mm256_mul_pd(vSix, vLj4)));
        }
        else
        {
          __m256d vLj1;
          __m256d vLj2;
          if (uniformJType)
          {
            const std::size_t idx = row + tj0;
            vLj1 = _mm256_set1_pd(tLj1[idx]);
            vLj2 = _mm256_set1_pd(tLj2[idx]);
          }
          else
          {
            vLj1 = _mm256_set_pd(tLj1[row + tj3], tLj1[row + tj2], tLj1[row + tj1], tLj1[row + tj0]);
            vLj2 = _mm256_set_pd(tLj2[row + tj3], tLj2[row + tj2], tLj2[row + tj1], tLj2[row + tj0]);
          }
          fpair = _mm256_mul_pd(_mm256_mul_pd(r2inv, r6inv), _mm256_fmsub_pd(vLj1, r6inv, vLj2));
        }

        const __m256d gx = _mm256_mul_pd(fpair, dx);
        const __m256d gy = _mm256_mul_pd(fpair, dy);
        const __m256d gz = _mm256_mul_pd(fpair, dz);

        fix[a] = _mm256_sub_pd(fix[a], gx);
        fiy[a] = _mm256_sub_pd(fiy[a], gy);
        fiz[a] = _mm256_sub_pd(fiz[a], gz);
        fjx = _mm256_add_pd(fjx, gx);
        fjy = _mm256_add_pd(fjy, gy);
        fjz = _mm256_add_pd(fjz, gz);
      }

      _mm256_store_pd(outJFx[jc].v, _mm256_add_pd(_mm256_load_pd(outJFx[jc].v), fjx));
      _mm256_store_pd(outJFy[jc].v, _mm256_add_pd(_mm256_load_pd(outJFy[jc].v), fjy));
      _mm256_store_pd(outJFz[jc].v, _mm256_add_pd(_mm256_load_pd(outJFz[jc].v), fjz));
    }

    _mm256_store_pd(outIFx[ic].v, hsum4VectorsAvx2(fix[0], fix[1], fix[2], fix[3]));
    _mm256_store_pd(outIFy[ic].v, hsum4VectorsAvx2(fiy[0], fiy[1], fiy[2], fiy[3]));
    _mm256_store_pd(outIFz[ic].v, hsum4VectorsAvx2(fiz[0], fiz[1], fiz[2], fiz[3]));

    if constexpr (ComputeEnergy)
    {
      const __m128d eLo = _mm256_castpd256_pd128(vEClust);
      const __m128d eHi = _mm256_extractf128_pd(vEClust, 1);
      const __m128d eSum2 = _mm_add_pd(eLo, eHi);
      const double eCluster = _mm_cvtsd_f64(_mm_add_sd(eSum2, _mm_unpackhi_pd(eSum2, eSum2)));
      if (eCluster != 0.0) eVdwAcc.add(eCluster);
    }
  }
  if constexpr (ComputeEnergy)
  {
    (void)tLj1;
    (void)tLj2;
    return eVdwAcc.total();
  }
  else
  {
    (void)tLj3;
    (void)tLj4;
    (void)tOff;
    (void)vTwelve;
    (void)vSix;
    (void)eVdwAcc;
    return 0.0;
  }
}
#endif

void pruneClusterTilePortable(FLForceFieldEvaluator::ClusterWorkspace& cw,
                              FLForceFieldEvaluator::ClusterWorkspace::ClusterTile& tile) noexcept
{
  const std::size_t icCount = tile.icEnd - tile.icBegin;
  tile.prunedStart.resize(icCount + 1uz);
  tile.prunedJC.clear();
  tile.prunedMask.clear();

  const double cutSq = cw.innerCutoffSq;
  for (std::size_t localIC = 0; localIC < icCount; ++localIC)
  {
    const std::size_t ic = tile.icBegin + localIC;
    tile.prunedStart[localIC] = static_cast<std::uint32_t>(tile.prunedJC.size());
    const double* xi = cw.localX[ic].v;
    const double* yi = cw.localY[ic].v;
    const double* zi = cw.localZ[ic].v;
    for (std::uint32_t e = tile.outerStart[localIC]; e < tile.outerStart[localIC + 1uz]; ++e)
    {
      const std::uint32_t jc = tile.outerJC[e];
      const std::uint32_t mask16 = tile.outerMask[e];
      const double* xj = cw.localX[jc].v;
      const double* yj = cw.localY[jc].v;
      const double* zj = cw.localZ[jc].v;
      std::uint32_t kept = 0u;
      for (std::uint32_t a = 0; a < 4u; ++a)
      {
        const std::uint32_t bits = (mask16 >> (4u * a)) & 0xFu;
        if (bits == 0u) continue;
        std::uint32_t within = 0u;
        for (std::uint32_t l = 0; l < 4u; ++l)
        {
          const double dx = xj[l] - xi[a];
          const double dy = yj[l] - yi[a];
          const double dz = zj[l] - zi[a];
          if (dx * dx + dy * dy + dz * dz < cutSq) within |= (1u << l);
        }
        kept |= (bits & within) << (4u * a);
      }
      if (kept != 0u)
      {
        tile.prunedJC.push_back(jc);
        tile.prunedMask.push_back(kept);
      }
    }
  }
  tile.prunedStart[icCount] = static_cast<std::uint32_t>(tile.prunedJC.size());
}

template <bool ComputeEnergy>
double evalClusterTilePortable(FLForceFieldEvaluator::ClusterWorkspace& cw,
                               const FLForceFieldEvaluator::ClusterWorkspace::ClusterTile& tile,
                               FLForceFieldEvaluator::ClusterWorkspace::PerThreadClusterData& td, bool usePruned,
                               double rcSq, std::atomic<int>& errCode) noexcept
{
  const std::size_t icCount = tile.icEnd - tile.icBegin;
  const std::uint32_t* bStart = usePruned ? tile.prunedStart.data() : tile.outerStart.data();
  const std::uint32_t* bJC = usePruned ? tile.prunedJC.data() : tile.outerJC.data();
  const std::uint32_t* bMask = usePruned ? tile.prunedMask.data() : tile.outerMask.data();

  ExactAccumulator eVdwAcc{};
  for (std::size_t localIC = 0; localIC < icCount; ++localIC)
  {
    const std::size_t ic = tile.icBegin + localIC;
    const std::size_t i0 = ic * 4uz;
    const double* xi = cw.localX[ic].v;
    const double* yi = cw.localY[ic].v;
    const double* zi = cw.localZ[ic].v;
    double fix[4] = {0.0, 0.0, 0.0, 0.0};
    double fiy[4] = {0.0, 0.0, 0.0, 0.0};
    double fiz[4] = {0.0, 0.0, 0.0, 0.0};
    double eCluster = 0.0;

    for (std::uint32_t e = bStart[localIC]; e < bStart[localIC + 1uz]; ++e)
    {
      const std::uint32_t jc = bJC[e];
      const std::uint32_t mask16 = bMask[e];
      const std::size_t j0 = static_cast<std::size_t>(jc) * 4uz;
      const double* xj = cw.localX[jc].v;
      const double* yj = cw.localY[jc].v;
      const double* zj = cw.localZ[jc].v;
      double* fjx = td.clusterJFx[jc].v;
      double* fjy = td.clusterJFy[jc].v;
      double* fjz = td.clusterJFz[jc].v;

      for (std::uint32_t a = 0; a < 4u; ++a)
      {
        const std::uint32_t bits = (mask16 >> (4u * a)) & 0xFu;
        if (bits == 0u) continue;
        const std::size_t row = cw.iRowOffset[i0 + a];
        for (std::uint32_t l = 0; l < 4u; ++l)
        {
          if (((bits >> l) & 1u) == 0u) continue;
          const double dx = xj[l] - xi[a];
          const double dy = yj[l] - yi[a];
          const double dz = zj[l] - zi[a];
          const double rSq = dx * dx + dy * dy + dz * dz;
          if (rSq < rcSq)
          {
            if (!(rSq > 1.0e-16)) [[unlikely]]
            {
              errCode.store(3, std::memory_order_relaxed);
              return 0.0;
            }
            const std::size_t idx = row + cw.localType[j0 + l];
            const double lj3 = cw.lj3Table[idx];
            if (lj3 == 0.0) continue;
            const double r2inv = 1.0 / rSq;
            const double r6inv = r2inv * r2inv * r2inv;
            if constexpr (ComputeEnergy)
            {
              const double lj4 = cw.lj4Table[idx];
              const double off = cw.ljOffsetTable[idx];
              eCluster += r6inv * (lj3 * r6inv - lj4) - off;
            }
            const double fpair = r2inv * r6inv * (cw.lj1Table[idx] * r6inv - cw.lj2Table[idx]);
            const double gx = fpair * dx;
            const double gy = fpair * dy;
            const double gz = fpair * dz;
            fix[a] -= gx;
            fiy[a] -= gy;
            fiz[a] -= gz;
            fjx[l] += gx;
            fjy[l] += gy;
            fjz[l] += gz;
          }
        }
      }
    }
    for (std::size_t a = 0; a < 4; ++a)
    {
      cw.clusterIFx[ic].v[a] = fix[a];
      cw.clusterIFy[ic].v[a] = fiy[a];
      cw.clusterIFz[ic].v[a] = fiz[a];
    }
    if constexpr (ComputeEnergy)
    {
      if (eCluster != 0.0) eVdwAcc.add(eCluster);
    }
  }
  if constexpr (ComputeEnergy)
  {
    return eVdwAcc.total();
  }
  else
  {
    (void)eVdwAcc;
    return 0.0;
  }
}

template <bool ComputeEnergy>
std::pair<double, double> evalClusterTileLjCoulombPortable(
    FLForceFieldEvaluator::ClusterWorkspace& cw, const FLForceFieldEvaluator::ClusterWorkspace::ClusterTile& tile,
    FLForceFieldEvaluator::ClusterWorkspace::PerThreadClusterData& td, bool usePruned,
    std::atomic<int>& errCode) noexcept
{
  const std::size_t icCount = tile.icEnd - tile.icBegin;
  const std::uint32_t* bStart = usePruned ? tile.prunedStart.data() : tile.outerStart.data();
  const std::uint32_t* bJC = usePruned ? tile.prunedJC.data() : tile.outerJC.data();
  const std::uint32_t* bMask = usePruned ? tile.prunedMask.data() : tile.outerMask.data();
  const double ljRcSq = cw.ljRcSq;
  const double coulRcSq = cw.coulRcSq;
  const double maxPairRcSq = std::max(ljRcSq, coulRcSq);
  const bool isCutCoul = (cw.coulStyle == FLCoulombStyle::Cut);

  ExactAccumulator eVdwAcc{};
  ExactAccumulator eCoulAcc{};
  for (std::size_t localIC = 0; localIC < icCount; ++localIC)
  {
    const std::size_t ic = tile.icBegin + localIC;
    const std::size_t i0 = ic * 4uz;
    const double* xi = cw.localX[ic].v;
    const double* yi = cw.localY[ic].v;
    const double* zi = cw.localZ[ic].v;
    const double* qi = cw.localCharge[ic].v;
    double fix[4] = {0.0, 0.0, 0.0, 0.0};
    double fiy[4] = {0.0, 0.0, 0.0, 0.0};
    double fiz[4] = {0.0, 0.0, 0.0, 0.0};
    double eVdwCluster = 0.0;
    double eCoulCluster = 0.0;

    for (std::uint32_t e = bStart[localIC]; e < bStart[localIC + 1uz]; ++e)
    {
      const std::uint32_t jc = bJC[e];
      const std::uint32_t mask16 = bMask[e];
      const std::size_t j0 = static_cast<std::size_t>(jc) * 4uz;
      const double* xj = cw.localX[jc].v;
      const double* yj = cw.localY[jc].v;
      const double* zj = cw.localZ[jc].v;
      const double* qj = cw.localCharge[jc].v;
      double* fjx = td.clusterJFx[jc].v;
      double* fjy = td.clusterJFy[jc].v;
      double* fjz = td.clusterJFz[jc].v;

      for (std::uint32_t a = 0; a < 4u; ++a)
      {
        const std::uint32_t bits = (mask16 >> (4u * a)) & 0xFu;
        if (bits == 0u) continue;
        const std::size_t row = cw.iRowOffset[i0 + a];
        const double qia = qi[a];
        for (std::uint32_t l = 0; l < 4u; ++l)
        {
          if (((bits >> l) & 1u) == 0u) continue;
          const double dx = xj[l] - xi[a];
          const double dy = yj[l] - yi[a];
          const double dz = zj[l] - zi[a];
          const double rSq = dx * dx + dy * dy + dz * dz;
          if (rSq >= maxPairRcSq) continue;
          if (!(rSq > 1.0e-16)) [[unlikely]]
          {
            errCode.store(3, std::memory_order_relaxed);
            return {0.0, 0.0};
          }
          const double r2inv = 1.0 / rSq;
          double fpair = 0.0;
          if (rSq < ljRcSq)
          {
            const std::size_t idx = row + cw.localType[j0 + l];
            const double lj3 = cw.lj3Table[idx];
            if (lj3 != 0.0)
            {
              const double r6inv = r2inv * r2inv * r2inv;
              if constexpr (ComputeEnergy)
              {
                eVdwCluster += r6inv * (lj3 * r6inv - cw.lj4Table[idx]) - cw.ljOffsetTable[idx];
              }
              fpair += r2inv * r6inv * (cw.lj1Table[idx] * r6inv - cw.lj2Table[idx]);
            }
          }
          const double qq = qia * qj[l];
          if (rSq < coulRcSq && qq != 0.0)
          {
            const double r = std::sqrt(rSq);
            const double rinv = 1.0 / r;
            const double cqq = cw.qqrd2eEff * qq;
            if (isCutCoul)
            {
              if constexpr (ComputeEnergy)
              {
                eCoulCluster += cqq * (rinv - cw.coulShiftB);
              }
              fpair += cqq * rinv * r2inv;
            }
            else
            {
              const double ar = cw.coulAlpha * r;
              const double erfcVal = std::erfc(ar);
              const double expVal = std::exp(-ar * ar);
              if constexpr (ComputeEnergy)
              {
                eCoulCluster += cqq * (erfcVal * rinv - cw.coulShiftB + cw.coulShiftA * r);
              }
              const double fScalar = cqq * (erfcVal * r2inv + cw.twoAlphaInvSqrtPi * expVal * rinv - cw.coulShiftA);
              fpair += fScalar * rinv;
            }
          }
          if (fpair != 0.0)
          {
            const double gx = fpair * dx;
            const double gy = fpair * dy;
            const double gz = fpair * dz;
            fix[a] -= gx;
            fiy[a] -= gy;
            fiz[a] -= gz;
            fjx[l] += gx;
            fjy[l] += gy;
            fjz[l] += gz;
          }
        }
      }
    }
    for (std::size_t a = 0; a < 4; ++a)
    {
      cw.clusterIFx[ic].v[a] = fix[a];
      cw.clusterIFy[ic].v[a] = fiy[a];
      cw.clusterIFz[ic].v[a] = fiz[a];
    }
    if constexpr (ComputeEnergy)
    {
      if (eVdwCluster != 0.0) eVdwAcc.add(eVdwCluster);
      if (eCoulCluster != 0.0) eCoulAcc.add(eCoulCluster);
    }
  }
  if constexpr (ComputeEnergy)
  {
    return {eVdwAcc.total(), eCoulAcc.total()};
  }
  else
  {
    (void)eVdwAcc;
    (void)eCoulAcc;
    return {0.0, 0.0};
  }
}
}  // namespace

FLForceFieldEvaluator::FLForceFieldEvaluator() = default;
FLForceFieldEvaluator::~FLForceFieldEvaluator() = default;

FLState FLForceFieldEvaluator::makeInitialState(const FLLammpsDataFile& data, const FLForceFieldParameters& parameters)
{
  FLState state{};
  state.cell = data.cell;
  state.atoms = data.atoms;
  state.massesBySlot.resize(data.atoms.size());
  state.idToSlot.assign(data.atoms.size() + 1, std::numeric_limits<std::size_t>::max());

  ExactAccumulator massSum{};
  for (std::size_t slot = 0; slot < state.atoms.size(); ++slot)
  {
    const FLAtomRecord& atom = state.atoms[slot];
    if (!isFiniteValue(atom.charge))
    {
      throw std::invalid_argument("[FrenkelLadd]: non-finite atomic charge in input structure");
    }
    state.idToSlot[atom.id] = slot;
    double mass = 0.0;
    const auto itFF = parameters.masses.find(atom.type);
    if (itFF != parameters.masses.end())
    {
      mass = itFF->second;
      const auto itData = data.masses.find(atom.type);
      if (itData != data.masses.end() && std::abs(itData->second - mass) > 1.0e-8)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd]: mass mismatch for atom type {} between data and coefficients", atom.type));
      }
    }
    else
    {
      const auto itData = data.masses.find(atom.type);
      if (itData == data.masses.end())
      {
        throw std::invalid_argument(std::format("[FrenkelLadd]: missing mass for atom type {}", atom.type));
      }
      mass = itData->second;
    }
    state.massesBySlot[slot] = mass;
    massSum.add(mass);
  }
  state.totalMassU = massSum.total();
  return state;
}

FLForceFieldEvaluator::FLForceFieldEvaluator(const FLLammpsDataFile& data, const FLForceFieldParameters& parameters,
                                             double skinA, std::size_t numThreads)
    : params(parameters),
      atomCount(data.atoms.size()),
      neighborSkinA(skinA),
      threadCount(numThreads == 0 ? std::max<std::size_t>(1, std::thread::hardware_concurrency()) : numThreads)
{
  if (this->atomCount == 0 || !(this->neighborSkinA >= 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: invalid atom count or neighbor skin");
  }

  const FLState initial = makeInitialState(data, parameters);

  this->maxAtomType = data.atomTypes;
  for (const FLAtomRecord& atom : data.atoms)
  {
    this->maxAtomType = std::max(this->maxAtomType, atom.type);
  }
  for (const auto& [typeId, _] : parameters.pairSelf)
  {
    this->maxAtomType = std::max(this->maxAtomType, typeId);
  }
  for (const auto& [pairKey, _] : parameters.pairCross)
  {
    this->maxAtomType = std::max({this->maxAtomType, pairKey.first, pairKey.second});
  }

  this->typeBySlot.resize(this->atomCount);
  this->chargeBySlot.resize(this->atomCount);
  double sumChargeSq = 0.0;
  bool anyNonzeroCharge = false;
  for (std::size_t slot = 0; slot < this->atomCount; ++slot)
  {
    this->typeBySlot[slot] = static_cast<std::uint16_t>(initial.atoms[slot].type);
    const double q = initial.atoms[slot].charge;
    if (!isFiniteValue(q))
    {
      throw std::invalid_argument("[FrenkelLadd]: non-finite partial charge in input atoms");
    }
    this->chargeBySlot[slot] = q;
    if (q != 0.0) anyNonzeroCharge = true;
    sumChargeSq += q * q;
  }

  if (!(parameters.cutoffA > 0.0) || !(parameters.dielectric > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: cutoffA and dielectric must be positive");
  }
  for (std::size_t m = 0; m < 3; ++m)
  {
    if (!isFiniteValue(parameters.specialLJ[m]) || parameters.specialLJ[m] < 0.0 || parameters.specialLJ[m] > 1.0 ||
        !isFiniteValue(parameters.specialCoulomb[m]) || parameters.specialCoulomb[m] < 0.0 ||
        parameters.specialCoulomb[m] > 1.0)
    {
      throw std::invalid_argument("[FrenkelLadd]: specialLJ and specialCoulomb weights must lie in [0, 1]");
    }
  }

  this->ljCutoffA = parameters.cutoffA;
  this->coulCutoffA = (parameters.coulombStyle != FLCoulombStyle::None)
                          ? ((parameters.coulombCutoffA > 0.0) ? parameters.coulombCutoffA : parameters.cutoffA)
                          : 0.0;
  if (parameters.coulombStyle != FLCoulombStyle::None && !(this->coulCutoffA > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: coulombCutoffA must be positive");
  }
  if ((parameters.coulombStyle == FLCoulombStyle::Dsf || parameters.coulombStyle == FLCoulombStyle::Wolf) &&
      !(parameters.coulombAlpha > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd]: coulombAlpha must be positive for Dsf/Wolf electrostatics");
  }

  this->hasActiveCoulomb = (parameters.coulombStyle != FLCoulombStyle::None) && anyNonzeroCharge;
  this->maxCutoffA = this->hasActiveCoulomb ? std::max(this->ljCutoffA, this->coulCutoffA) : this->ljCutoffA;
  constexpr double kLammpsQqrd2eReal = 332.06371;
  this->qqrd2eEff = kLammpsQqrd2eReal / parameters.dielectric;
  this->coulAlpha = parameters.coulombAlpha;
  this->coulShiftA = 0.0;
  this->coulShiftB = 0.0;
  this->selfCoulombEnergyKcalMol = 0.0;

  if (this->hasActiveCoulomb)
  {
    const double rc = this->coulCutoffA;
    if (parameters.coulombStyle == FLCoulombStyle::Cut)
    {
      this->coulShiftA = 0.0;
      this->coulShiftB = parameters.shiftPotential ? (1.0 / rc) : 0.0;
      this->selfCoulombEnergyKcalMol = 0.0;
    }
    else
    {
      const double twoBySqrtPi = 2.0 / std::sqrt(std::numbers::pi);
      const double arc = this->coulAlpha * rc;
      const double erfcC = std::erfc(arc);
      const double expC = std::exp(-arc * arc);
      if (parameters.coulombStyle == FLCoulombStyle::Dsf)
      {
        this->coulShiftA = (erfcC / (rc * rc)) + (twoBySqrtPi * this->coulAlpha * expC / rc);
        this->coulShiftB = (erfcC / rc) + this->coulShiftA * rc;
      }
      else
      {
        this->coulShiftA = 0.0;
        this->coulShiftB = erfcC / rc;
      }
      this->selfCoulombEnergyKcalMol =
          -this->qqrd2eEff * (0.5 * this->coulShiftB + (this->coulAlpha / std::sqrt(std::numbers::pi))) * sumChargeSq;
    }
  }

  const std::size_t stride = this->maxAtomType + 1;
  this->mixedEpsilon.assign(stride * stride, 0.0);
  this->mixedSigma.assign(stride * stride, 1.0);
  this->ljPrecompTable.assign(stride * stride, FLLJPairPrecomp{});
  const double invRc2 = 1.0 / (parameters.cutoffA * parameters.cutoffA);
  const double invRc6 = invRc2 * invRc2 * invRc2;
  for (std::size_t a = 1; a <= this->maxAtomType; ++a)
  {
    for (std::size_t b = 1; b <= this->maxAtomType; ++b)
    {
      double eps = 0.0;
      double sig = 1.0;
      bool havePair = false;
      if (a != b)
      {
        const auto itCross = parameters.pairCross.find({std::min(a, b), std::max(a, b)});
        if (itCross != parameters.pairCross.end())
        {
          eps = itCross->second.epsilonKcalMol;
          sig = itCross->second.sigmaA;
          havePair = true;
        }
      }
      if (!havePair)
      {
        const auto itA = parameters.pairSelf.find(a);
        const auto itB = parameters.pairSelf.find(b);
        if (itA == parameters.pairSelf.end() || itB == parameters.pairSelf.end()) continue;
        eps = std::sqrt(itA->second.epsilonKcalMol * itB->second.epsilonKcalMol);
        sig = parameters.geometricMixing ? std::sqrt(itA->second.sigmaA * itB->second.sigmaA)
                                         : (0.5 * (itA->second.sigmaA + itB->second.sigmaA));
      }
      this->mixedEpsilon[a * stride + b] = eps;
      this->mixedSigma[a * stride + b] = sig;

      const double sig2 = sig * sig;
      const double sig6 = sig2 * sig2 * sig2;
      const double sig12 = sig6 * sig6;
      FLLJPairPrecomp pre{};
      pre.lj1 = 48.0 * eps * sig12;
      pre.lj2 = 24.0 * eps * sig6;
      pre.lj3 = 4.0 * eps * sig12;
      pre.lj4 = 4.0 * eps * sig6;
      if (parameters.shiftPotential && eps != 0.0)
      {
        pre.offset = invRc6 * (pre.lj3 * invRc6 - pre.lj4);
      }
      this->ljPrecompTable[a * stride + b] = pre;
    }
  }

  auto buildFlatMap = [](const auto& mapObj, auto& flatVec)
  {
    std::size_t maxId = 0;
    for (const auto& [k, _] : mapObj) maxId = std::max(maxId, k);
    flatVec.assign(maxId + 1, typename std::remove_reference_t<decltype(flatVec)>::value_type{});
    for (const auto& [k, v] : mapObj) flatVec[k] = v;
  };
  for (const auto& [typeId, a] : parameters.angles)
  {
    if (a.style == FLAngleStyle::CosinePeriodic && a.periodicityN < 1)
    {
      throw std::invalid_argument(std::format(
          "[FrenkelLadd]: cosine/periodic angle type {} has invalid periodicity n={}", typeId, a.periodicityN));
    }
  }
  for (const auto& [typeId, d] : parameters.dihedrals)
  {
    if (d.style == FLDihedralStyle::Harmonic && ((d.signD != -1 && d.signD != 1) || d.periodicityN < 0))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: harmonic dihedral type {} has invalid d={} or n={}",
                                              typeId, d.signD, d.periodicityN));
    }
  }

  buildFlatMap(parameters.bonds, this->bondCoeffsFlat);
  buildFlatMap(parameters.angles, this->angleCoeffsFlat);
  buildFlatMap(parameters.dihedrals, this->dihedralCoeffsFlat);
  buildFlatMap(parameters.impropers, this->improperCoeffsFlat);

  // Build initial unwrapped fractional coordinates so bond offsets are invariant to initial image flags (Sec. 4.3).
  std::vector<double3> su(this->atomCount);
  for (std::size_t slot = 0; slot < this->atomCount; ++slot)
  {
    su[slot] = initial.cell.toFractional(initial.unwrappedPositionBySlot(slot));
  }

  // Adjacency map on slots storing exact minimum-image unwrapped integer offset b_ij (27-image search).
  std::vector<std::map<std::size_t, int3>> adjacency(this->atomCount);
  this->bonds.reserve(data.bonds.size());
  for (const FLBondedRecord& rec : data.bonds)
  {
    if (!parameters.bonds.contains(rec.type))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: undefined bond type {}", rec.type));
    }
    const std::size_t slotI = initial.slotForAtomId(rec.atomIds[0]);
    const std::size_t slotJ = initial.slotForAtomId(rec.atomIds[1]);
    if (slotI == slotJ)
    {
      throw std::invalid_argument("[FrenkelLadd]: self-bond is not allowed");
    }
    const double3 deltaS = su[slotJ] - su[slotI];
    const int baseX = -static_cast<int>(std::llround(deltaS.x));
    const int baseY = -static_cast<int>(std::llround(deltaS.y));
    const int baseZ = -static_cast<int>(std::llround(deltaS.z));

    double bestDistSq = std::numeric_limits<double>::max();
    int3 bestOffset{};
    for (int ex = -1; ex <= 1; ++ex)
    {
      for (int ey = -1; ey <= 1; ++ey)
      {
        for (int ez = -1; ez <= 1; ++ez)
        {
          const int3 cand(baseX + ex, baseY + ey, baseZ + ez);
          const double3 vec = initial.cell.rowMultiply(
              deltaS + double3(static_cast<double>(cand.x), static_cast<double>(cand.y), static_cast<double>(cand.z)));
          const double distSq = vec.length_squared();
          if (distSq < bestDistSq)
          {
            bestDistSq = distSq;
            bestOffset = cand;
          }
        }
      }
    }
    if (!(std::sqrt(bestDistSq) < 3.5))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: bond ({}, {}) minimum-image length {:.6g} A exceeds covalent sanity bound",
                      rec.atomIds[0], rec.atomIds[1], std::sqrt(bestDistSq)));
    }
    const auto existing = adjacency[slotI].find(slotJ);
    if (existing != adjacency[slotI].end() && existing->second != bestOffset)
    {
      throw std::invalid_argument("[FrenkelLadd]: inconsistent duplicate bond periodic offset");
    }
    adjacency[slotI][slotJ] = bestOffset;
    adjacency[slotJ][slotI] = -bestOffset;
    this->bonds.push_back(FLResolvedBondTerm{rec.type, {slotI, slotJ}, bestOffset});
  }

  // Propagate unwrapped offsets across the induced local bond subgraph of any k-atom term (Sec. 4.3).
  auto resolveLocalOffsets = [&](std::span<const std::size_t> slots, std::string_view termLabel) -> std::vector<int3>
  {
    std::map<std::size_t, int3> visited;
    std::vector<std::size_t> queue;
    visited[slots[0]] = int3(0, 0, 0);
    queue.push_back(slots[0]);
    while (!queue.empty())
    {
      const std::size_t uSlot = queue.back();
      queue.pop_back();
      const int3 uOff = visited[uSlot];
      for (std::size_t vSlot : slots)
      {
        const auto it = adjacency[uSlot].find(vSlot);
        if (it == adjacency[uSlot].end()) continue;
        const int3 vOff = uOff + it->second;
        const auto seenIt = visited.find(vSlot);
        if (seenIt != visited.end())
        {
          if (seenIt->second != vOff)
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd]: inconsistent periodic winding inside {}", termLabel));
          }
        }
        else
        {
          visited[vSlot] = vOff;
          queue.push_back(vSlot);
        }
      }
    }
    std::set<std::size_t> uniqueSlots(slots.begin(), slots.end());
    if (uniqueSlots.size() != slots.size() || visited.size() != uniqueSlots.size())
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: disconnected or duplicate-atom {} hyperedge", termLabel));
    }
    std::vector<int3> result;
    result.reserve(slots.size());
    for (std::size_t s : slots) result.push_back(visited[s]);
    return result;
  };

  this->angles.reserve(data.angles.size());
  for (const FLBondedRecord& rec : data.angles)
  {
    if (!parameters.angles.contains(rec.type))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: undefined angle type {}", rec.type));
    }
    const std::array<std::size_t, 3> slots = {initial.slotForAtomId(rec.atomIds[0]),
                                              initial.slotForAtomId(rec.atomIds[1]),
                                              initial.slotForAtomId(rec.atomIds[2])};
    const std::vector<int3> offs = resolveLocalOffsets(slots, "angle");
    this->angles.push_back(FLResolvedAngleTerm{rec.type, slots, {offs[0], offs[1], offs[2]}});
  }

  this->dihedrals.reserve(data.dihedrals.size());
  for (const FLBondedRecord& rec : data.dihedrals)
  {
    if (!parameters.dihedrals.contains(rec.type))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: undefined dihedral type {}", rec.type));
    }
    const std::array<std::size_t, 4> slots = {
        initial.slotForAtomId(rec.atomIds[0]), initial.slotForAtomId(rec.atomIds[1]),
        initial.slotForAtomId(rec.atomIds[2]), initial.slotForAtomId(rec.atomIds[3])};
    const std::vector<int3> offs = resolveLocalOffsets(slots, "dihedral");
    this->dihedrals.push_back(FLResolvedQuadTerm{rec.type, slots, {offs[0], offs[1], offs[2], offs[3]}});
  }

  // Validate improper central atom & 3-axis permutation contract (Sec. 3.4):
  // For every improper center I, there must be exactly 3 improper rows (I, J, K, L), (I, K, L, J), (I, L, J, K)
  // with each of the 3 bonded neighbors appearing as axis L exactly once.
  struct ImproperGroupCheck
  {
    std::vector<std::size_t> posJ{};
    std::vector<std::size_t> posK{};
    std::vector<std::size_t> posL{};
  };
  std::map<std::size_t, ImproperGroupCheck> improperCenters;

  this->impropers.reserve(data.impropers.size());
  for (const FLBondedRecord& rec : data.impropers)
  {
    if (!parameters.impropers.contains(rec.type))
    {
      throw std::invalid_argument(std::format("[FrenkelLadd]: undefined improper type {}", rec.type));
    }
    const std::array<std::size_t, 4> slots = {
        initial.slotForAtomId(rec.atomIds[0]), initial.slotForAtomId(rec.atomIds[1]),
        initial.slotForAtomId(rec.atomIds[2]), initial.slotForAtomId(rec.atomIds[3])};
    const std::vector<int3> offs = resolveLocalOffsets(slots, "improper");
    this->impropers.push_back(FLResolvedQuadTerm{rec.type, slots, {offs[0], offs[1], offs[2], offs[3]}});

    ImproperGroupCheck& grp = improperCenters[slots[0]];
    grp.posJ.push_back(slots[1]);
    grp.posK.push_back(slots[2]);
    grp.posL.push_back(slots[3]);
  }

  for (const auto& [centerSlot, grp] : improperCenters)
  {
    const std::set<std::size_t> setJ(grp.posJ.begin(), grp.posJ.end());
    const std::set<std::size_t> setK(grp.posK.begin(), grp.posK.end());
    const std::set<std::size_t> setL(grp.posL.begin(), grp.posL.end());
    if (grp.posL.size() != 3 || setL.size() != 3 || setJ != setL || setK != setL)
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd]: improper center (atom ID {}) violates 3-axis permutation contract",
                      initial.atoms[centerSlot].id));
    }
  }

  // Build exact shortest-path 1-2, 1-3, and (when scaled) 1-4 topological pairs keyed by unwrapped periodic offset.
  auto makeCanonicalPairKey = [](std::size_t a, std::size_t b,
                                 const int3& offsetBFromA) -> std::optional<ExcludedPairKey>
  {
    if (a == b && offsetBFromA == int3(0, 0, 0)) return std::nullopt;
    if (a < b)
    {
      return ExcludedPairKey{a, b, offsetBFromA.x, offsetBFromA.y, offsetBFromA.z};
    }
    if (b < a)
    {
      return ExcludedPairKey{b, a, -offsetBFromA.x, -offsetBFromA.y, -offsetBFromA.z};
    }
    // Periodic self-image (a == b, offset != 0): canonicalize to lexicographically positive offset
    if (std::tie(offsetBFromA.x, offsetBFromA.y, offsetBFromA.z) > std::make_tuple(0, 0, 0))
    {
      return ExcludedPairKey{a, a, offsetBFromA.x, offsetBFromA.y, offsetBFromA.z};
    }
    return ExcludedPairKey{a, a, -offsetBFromA.x, -offsetBFromA.y, -offsetBFromA.z};
  };

  std::vector<ExcludedPairKey> dist1Pairs;
  std::vector<ExcludedPairKey> dist2Pairs;
  for (std::size_t u = 0; u < this->atomCount; ++u)
  {
    for (const auto& [v, offVFromU] : adjacency[u])
    {
      if (u <= v)
      {
        if (const auto k1 = makeCanonicalPairKey(u, v, offVFromU); k1.has_value()) dist1Pairs.push_back(*k1);
      }
      for (const auto& [w, offWFromV] : adjacency[v])
      {
        if (const auto k2 = makeCanonicalPairKey(u, w, offVFromU + offWFromV); k2.has_value())
          dist2Pairs.push_back(*k2);
      }
    }
  }
  auto sortAndUnique = [](std::vector<ExcludedPairKey>& vec)
  {
    std::ranges::sort(vec);
    const auto uEnd = std::ranges::unique(vec);
    vec.erase(uEnd.begin(), uEnd.end());
  };
  sortAndUnique(dist1Pairs);
  sortAndUnique(dist2Pairs);
  {
    std::vector<ExcludedPairKey> filtered2;
    filtered2.reserve(dist2Pairs.size());
    std::ranges::set_difference(dist2Pairs, dist1Pairs, std::back_inserter(filtered2));
    dist2Pairs = std::move(filtered2);
  }

  const bool needExclude14 =
      (parameters.specialLJ[2] != 1.0) || (this->hasActiveCoulomb && parameters.specialCoulomb[2] != 1.0);
  std::vector<ExcludedPairKey> dist3Pairs;
  if (needExclude14)
  {
    for (const ExcludedPairKey& p2 : dist2Pairs)
    {
      const int3 offBFromA(p2.ox, p2.oy, p2.oz);
      for (const auto& [z, offZFromB] : adjacency[p2.slotB])
      {
        if (const auto k3 = makeCanonicalPairKey(p2.slotA, z, offBFromA + offZFromB); k3.has_value())
        {
          dist3Pairs.push_back(*k3);
        }
      }
      if (p2.slotA != p2.slotB)
      {
        const int3 offAFromB(-p2.ox, -p2.oy, -p2.oz);
        for (const auto& [z, offZFromA] : adjacency[p2.slotA])
        {
          if (const auto k3 = makeCanonicalPairKey(p2.slotB, z, offAFromB + offZFromA); k3.has_value())
          {
            dist3Pairs.push_back(*k3);
          }
        }
      }
    }
    sortAndUnique(dist3Pairs);
    std::vector<ExcludedPairKey> tmp3;
    tmp3.reserve(dist3Pairs.size());
    std::ranges::set_difference(dist3Pairs, dist1Pairs, std::back_inserter(tmp3));
    std::vector<ExcludedPairKey> filtered3;
    filtered3.reserve(tmp3.size());
    std::ranges::set_difference(tmp3, dist2Pairs, std::back_inserter(filtered3));
    dist3Pairs = std::move(filtered3);
  }

  auto pushToVerletExclusion = [&](const ExcludedPairKey& k)
  {
    this->excluded12And13.push_back(k);
    if (k.slotA == k.slotB)
    {
      this->excluded12And13.push_back(ExcludedPairKey{k.slotA, k.slotB, -k.ox, -k.oy, -k.oz});
    }
  };
  for (const ExcludedPairKey& k : dist1Pairs) pushToVerletExclusion(k);
  for (const ExcludedPairKey& k : dist2Pairs) pushToVerletExclusion(k);
  if (needExclude14)
  {
    for (const ExcludedPairKey& k : dist3Pairs) pushToVerletExclusion(k);
  }
  sortAndUnique(this->excluded12And13);

  this->excludedByMinSlot.assign(this->atomCount, {});
  for (const ExcludedPairKey& key : this->excluded12And13)
  {
    this->excludedByMinSlot[key.slotA].push_back(
        ExcludedTarget{static_cast<std::uint32_t>(key.slotB), key.ox, key.oy, key.oz});
  }

  auto emitSpecialPairsForBand = [&](const std::vector<ExcludedPairKey>& band, double wLJ, double wCoul)
  {
    for (const ExcludedPairKey& k : band)
    {
      const std::size_t tA = this->typeBySlot[k.slotA];
      const std::size_t tB = this->typeBySlot[k.slotB];
      const bool activeLJ = (wLJ != 0.0) && (this->ljPrecompTable[tA * stride + tB].lj3 != 0.0);
      const bool activeCoul = this->hasActiveCoulomb &&
                              (this->chargeBySlot[k.slotA] * this->chargeBySlot[k.slotB] != 0.0) &&
                              ((parameters.coulombStyle == FLCoulombStyle::Cut) ? (wCoul != 0.0) : true);
      if (activeLJ || activeCoul)
      {
        this->specialPairs.push_back(FLSpecialPairTerm{k.slotA, k.slotB, int3(k.ox, k.oy, k.oz), wLJ, wCoul});
      }
    }
  };
  emitSpecialPairsForBand(dist1Pairs, parameters.specialLJ[0], parameters.specialCoulomb[0]);
  emitSpecialPairsForBand(dist2Pairs, parameters.specialLJ[1], parameters.specialCoulomb[1]);
  if (needExclude14)
  {
    emitSpecialPairsForBand(dist3Pairs, parameters.specialLJ[2], parameters.specialCoulomb[2]);
  }

  this->buildRx.resize(this->atomCount, 0.0);
  this->buildRy.resize(this->atomCount, 0.0);
  this->buildRz.resize(this->atomCount, 0.0);
  this->evalRx.resize(this->atomCount, 0.0);
  this->evalRy.resize(this->atomCount, 0.0);
  this->evalRz.resize(this->atomCount, 0.0);
  this->centralRowOffsets.assign(this->atomCount + 1, 0);
  this->shiftedRowOffsets.assign(this->atomCount + 1, 0);

  this->threadScratch.resize(this->threadCount);
  for (ThreadScratch& ts : this->threadScratch)
  {
    ts.fx.assign(this->atomCount, 0.0);
    ts.fy.assign(this->atomCount, 0.0);
    ts.fz.assign(this->atomCount, 0.0);
  }

  // Initialize ClusterWorkspace: precomputed LJ force/energy tables, spatially-sorted compact bonded terms,
  // 3-axis improper groups, fine-grained dynamic bonded tasks, and per-worker L2-local force buffers.
  this->clusterWorkspace = std::make_unique<ClusterWorkspace>();
  ClusterWorkspace& cw = *this->clusterWorkspace;
  cw.hasAvx2 = cpuSupportsAvx2AndFma();
  cw.pruneSkinA = (this->neighborSkinA >= 1.0) ? (0.35 * this->neighborSkinA) : 0.0;
  const double innerCut = this->maxCutoffA + cw.pruneSkinA + 1.0e-4;
  cw.innerCutoffSq = innerCut * innerCut;
  cw.coulStyle = this->hasActiveCoulomb ? parameters.coulombStyle : FLCoulombStyle::None;
  cw.ljRcSq = this->ljCutoffA * this->ljCutoffA;
  cw.coulRcSq = this->coulCutoffA * this->coulCutoffA;
  cw.qqrd2eEff = this->qqrd2eEff;
  cw.coulAlpha = this->coulAlpha;
  cw.twoAlphaInvSqrtPi = (2.0 * this->coulAlpha) / std::sqrt(std::numbers::pi);
  cw.coulShiftA = this->coulShiftA;
  cw.coulShiftB = this->coulShiftB;

  cw.lj1Table.resize(this->ljPrecompTable.size());
  cw.lj2Table.resize(this->ljPrecompTable.size());
  cw.lj3Table.resize(this->ljPrecompTable.size());
  cw.lj4Table.resize(this->ljPrecompTable.size());
  cw.ljOffsetTable.resize(this->ljPrecompTable.size());
  for (std::size_t k = 0; k < this->ljPrecompTable.size(); ++k)
  {
    cw.lj1Table[k] = 12.0 * this->ljPrecompTable[k].lj3;
    cw.lj2Table[k] = 6.0 * this->ljPrecompTable[k].lj4;
    cw.lj3Table[k] = this->ljPrecompTable[k].lj3;
    cw.lj4Table[k] = this->ljPrecompTable[k].lj4;
    cw.ljOffsetTable[k] = this->ljPrecompTable[k].offset;
  }

  cw.uniqueBondedShifts.push_back(int3(0, 0, 0));
  auto registerBondedShift = [&](const int3& s) -> std::uint32_t
  {
    for (std::size_t k = 0; k < cw.uniqueBondedShifts.size(); ++k)
    {
      if (cw.uniqueBondedShifts[k] == s) return static_cast<std::uint32_t>(k);
    }
    const auto idx = static_cast<std::uint32_t>(cw.uniqueBondedShifts.size());
    cw.uniqueBondedShifts.push_back(s);
    return idx;
  };

  // Spatial Morton key of initial fractional coordinates for cache-local sorting of bonded terms
  std::vector<std::uint32_t> initMorton(this->atomCount);
  for (std::size_t slot = 0; slot < this->atomCount; ++slot)
  {
    const double sx = su[slot].x - std::floor(su[slot].x);
    const double sy = su[slot].y - std::floor(su[slot].y);
    const double sz = su[slot].z - std::floor(su[slot].z);
    initMorton[slot] = mortonCodeUnitCube(sx, sy, sz);
  }

  cw.fastAngleCoeffs.resize(this->angleCoeffsFlat.size());
  for (std::size_t k = 0; k < this->angleCoeffsFlat.size(); ++k)
  {
    const FLAngleCoeff& src = this->angleCoeffsFlat[k];
    ClusterWorkspace::FastAngleCoeff dst{};
    dst.periodicityN = src.periodicityN;
    if (src.style == FLAngleStyle::Fourier)
    {
      dst.style = 1u;
      dst.c0 = src.kOrC * (src.c0OrB - src.c2);
      dst.c1 = src.kOrC * src.c1;
      dst.c2 = 2.0 * src.kOrC * src.c2;
      dst.d2 = 4.0 * src.kOrC * src.c2;
    }
    else if (src.style == FLAngleStyle::HarmonicTheta)
    {
      dst.style = 2u;
      dst.c0 = src.kOrC;
      dst.c1 = src.c0OrB;
    }
    else
    {
      dst.style = 0u;
      const double nReal = static_cast<double>(std::max(1, src.periodicityN));
      const double invN2 = 1.0 / (nReal * nReal);
      const double parity = (src.periodicityN % 2 == 0) ? 1.0 : -1.0;
      dst.c0 = 2.0 * src.kOrC * invN2;
      dst.c1 = -2.0 * src.kOrC * invN2 * src.c0OrB * parity;
    }
    cw.fastAngleCoeffs[k] = dst;
  }

  cw.fastDihedralCoeffs.resize(this->dihedralCoeffsFlat.size());
  for (std::size_t k = 0; k < this->dihedralCoeffsFlat.size(); ++k)
  {
    const FLDihedralCoeff& src = this->dihedralCoeffsFlat[k];
    if (src.style == FLDihedralStyle::Opls)
    {
      const double k1 = src.kKcalMol;
      const double k2 = src.k2KcalMol;
      const double k3 = src.k3KcalMol;
      const double k4 = src.k4KcalMol;
      cw.fastDihedralCoeffs[k] = ClusterWorkspace::FastDihedralCoeff{
          1u, 1, 0.5 * k1 + k2 + 0.5 * k3, 0.5 * k1 - 1.5 * k3, -k2 + 4.0 * k4, 2.0 * k3, -4.0 * k4};
    }
    else
    {
      cw.fastDihedralCoeffs[k] = ClusterWorkspace::FastDihedralCoeff{
          0u, src.periodicityN, src.kKcalMol, src.kKcalMol * static_cast<double>(src.signD), 0.0, 0.0, 0.0};
    }
  }

  cw.fastBonds.reserve(this->bonds.size());
  for (const FLResolvedBondTerm& t : this->bonds)
  {
    cw.fastBonds.push_back(ClusterWorkspace::FastBondTerm{
        static_cast<std::uint32_t>(t.coeffType), static_cast<std::uint32_t>(t.slots[0]),
        static_cast<std::uint32_t>(t.slots[1]), registerBondedShift(t.unwrappedOffsetJFromI)});
  }
  std::ranges::sort(cw.fastBonds, [&](const auto& a, const auto& b) { return initMorton[a.s0] < initMorton[b.s0]; });

  cw.fastAngles.reserve(this->angles.size());
  for (const FLResolvedAngleTerm& t : this->angles)
  {
    cw.fastAngles.push_back(
        ClusterWorkspace::FastAngleTerm{static_cast<std::uint32_t>(t.coeffType), static_cast<std::uint32_t>(t.slots[0]),
                                        static_cast<std::uint32_t>(t.slots[1]), static_cast<std::uint32_t>(t.slots[2]),
                                        registerBondedShift(t.unwrappedOffsets[0] - t.unwrappedOffsets[1]),
                                        registerBondedShift(t.unwrappedOffsets[2] - t.unwrappedOffsets[1])});
  }
  std::ranges::sort(cw.fastAngles, [&](const auto& a, const auto& b) { return initMorton[a.s1] < initMorton[b.s1]; });

  cw.fastDihedrals.reserve(this->dihedrals.size());
  for (const FLResolvedQuadTerm& t : this->dihedrals)
  {
    cw.fastDihedrals.push_back(ClusterWorkspace::FastDihedralTerm{
        static_cast<std::uint32_t>(t.coeffType), static_cast<std::uint32_t>(t.slots[0]),
        static_cast<std::uint32_t>(t.slots[1]), static_cast<std::uint32_t>(t.slots[2]),
        static_cast<std::uint32_t>(t.slots[3]), registerBondedShift(t.unwrappedOffsets[1] - t.unwrappedOffsets[0]),
        registerBondedShift(t.unwrappedOffsets[2] - t.unwrappedOffsets[1]),
        registerBondedShift(t.unwrappedOffsets[3] - t.unwrappedOffsets[2])});
  }
  std::ranges::sort(cw.fastDihedrals,
                    [&](const auto& a, const auto& b) { return initMorton[a.s1] < initMorton[b.s1]; });

  // Group 3-axis improper rows by central atom slot
  std::map<std::size_t, std::vector<const FLResolvedQuadTerm*>> impRowsByCenter;
  for (const FLResolvedQuadTerm& t : this->impropers)
  {
    impRowsByCenter[t.slots[0]].push_back(&t);
  }
  for (const auto& [centerSlot, rows] : impRowsByCenter)
  {
    bool grouped = false;
    if (rows.size() == 3)
    {
      const FLResolvedQuadTerm& r0 = *rows[0];
      const std::array<std::size_t, 3> nbSlots = {r0.slots[1], r0.slots[2], r0.slots[3]};
      const std::array<int3, 3> nbRelOffs = {r0.unwrappedOffsets[1] - r0.unwrappedOffsets[0],
                                             r0.unwrappedOffsets[2] - r0.unwrappedOffsets[0],
                                             r0.unwrappedOffsets[3] - r0.unwrappedOffsets[0]};
      ClusterWorkspace::FastImproperGroup grp{};
      grp.sCenter = static_cast<std::uint32_t>(centerSlot);
      for (std::size_t m = 0; m < 3; ++m)
      {
        grp.sNb[m] = static_cast<std::uint32_t>(nbSlots[m]);
        grp.shiftNb[m] = registerBondedShift(nbRelOffs[m]);
      }
      bool allMatched = true;
      for (std::size_t rIdx = 0; rIdx < 3; ++rIdx)
      {
        const FLResolvedQuadTerm& rm = *rows[rIdx];
        grp.coeffType[rIdx] = static_cast<std::uint32_t>(rm.coeffType);
        std::uint8_t perm[3] = {255u, 255u, 255u};
        for (std::size_t pos = 0; pos < 3; ++pos)
        {
          const std::size_t candSlot = rm.slots[pos + 1];
          const int3 candOff = rm.unwrappedOffsets[pos + 1] - rm.unwrappedOffsets[0];
          for (std::uint8_t m = 0; m < 3u; ++m)
          {
            if (nbSlots[m] == candSlot && nbRelOffs[m] == candOff)
            {
              perm[pos] = m;
              break;
            }
          }
          if (perm[pos] == 255u) allMatched = false;
        }
        grp.p1[rIdx] = perm[0];
        grp.p2[rIdx] = perm[1];
        grp.p3[rIdx] = perm[2];
      }
      if (allMatched)
      {
        cw.fastImproperGroups.push_back(grp);
        grouped = true;
      }
    }
    if (!grouped)
    {
      for (const FLResolvedQuadTerm* rmPtr : rows)
      {
        const FLResolvedQuadTerm& rm = *rmPtr;
        cw.fastFallbackImpropers.push_back(ClusterWorkspace::FastFallbackImproper{
            static_cast<std::uint32_t>(rm.coeffType), static_cast<std::uint32_t>(rm.slots[0]),
            static_cast<std::uint32_t>(rm.slots[1]), static_cast<std::uint32_t>(rm.slots[2]),
            static_cast<std::uint32_t>(rm.slots[3]),
            registerBondedShift(rm.unwrappedOffsets[1] - rm.unwrappedOffsets[0]),
            registerBondedShift(rm.unwrappedOffsets[2] - rm.unwrappedOffsets[0]),
            registerBondedShift(rm.unwrappedOffsets[3] - rm.unwrappedOffsets[0])});
      }
    }
  }
  std::ranges::sort(cw.fastImproperGroups,
                    [&](const auto& a, const auto& b) { return initMorton[a.sCenter] < initMorton[b.sCenter]; });

  auto appendBondedTasks = [&](std::uint8_t kind, std::size_t count, std::size_t multiThreadGrain)
  {
    if (count == 0uz) return;
    const std::size_t grain = (this->threadCount <= 1uz) ? count : multiThreadGrain;
    for (std::size_t beg = 0uz; beg < count; beg += grain)
    {
      const std::size_t end = std::min(count, beg + grain);
      cw.bondedTasks.push_back(
          ClusterWorkspace::BondedTaskDesc{kind, static_cast<std::uint32_t>(beg), static_cast<std::uint32_t>(end)});
    }
  };
  cw.fastSpecialPairs.reserve(this->specialPairs.size());
  for (const FLSpecialPairTerm& sp : this->specialPairs)
  {
    cw.fastSpecialPairs.push_back(ClusterWorkspace::FastSpecialPairTerm{
        static_cast<std::uint32_t>(sp.slotA), static_cast<std::uint32_t>(sp.slotB),
        registerBondedShift(sp.unwrappedOffsetBFromA), sp.scaleLJ, sp.scaleCoul});
  }
  std::ranges::sort(cw.fastSpecialPairs,
                    [&](const auto& a, const auto& b) { return initMorton[a.s0] < initMorton[b.s0]; });

  appendBondedTasks(0u, cw.fastBonds.size(), 256uz);
  appendBondedTasks(1u, cw.fastAngles.size(), 256uz);
  appendBondedTasks(2u, cw.fastDihedrals.size(), 192uz);
  appendBondedTasks(3u, cw.fastImproperGroups.size(), 64uz);
  appendBondedTasks(4u, cw.fastFallbackImpropers.size(), 64uz);
  appendBondedTasks(5u, cw.fastSpecialPairs.size(), 256uz);

  cw.threadData.resize(this->threadCount);
  for (std::size_t t = 0; t < this->threadCount; ++t)
  {
    cw.threadData[t].bondedFx.assign(this->atomCount, 0.0);
    cw.threadData[t].bondedFy.assign(this->atomCount, 0.0);
    cw.threadData[t].bondedFz.assign(this->atomCount, 0.0);
  }

  if (this->threadCount > 1)
  {
    this->workerPool = std::make_unique<WorkerPool>(this->threadCount, this);
  }
}

bool FLForceFieldEvaluator::hasAvx2Support() const noexcept
{
  return this->clusterWorkspace != nullptr && this->clusterWorkspace->hasAvx2;
}

void FLForceFieldEvaluator::parallelFor(std::size_t count, std::size_t grainSize, ParallelRangeFn fn, void* ctx)
{
  if (count == 0uz) return;
  const std::size_t grain = std::max<std::size_t>(1uz, grainSize);
  if (this->workerPool == nullptr || count <= grain)
  {
    fn(0uz, count, 0uz, ctx);
    return;
  }
  WorkerPool& pool = *this->workerPool;
  pool.pforCount = count;
  pool.pforGrain = grain;
  pool.pforFn = fn;
  pool.pforCtx = ctx;
  pool.nextPforChunk.store(0uz, std::memory_order_relaxed);
  pool.task = WorkerPool::TaskKind::ParallelFor;
  pool.startBarrier.arrive_and_wait();
  pool.runParallelForWorker(0uz);
  pool.finishBarrier.arrive_and_wait();
}

void FLForceFieldEvaluator::invalidateNeighborList()
{
  this->neighborListValid = false;
  if (this->clusterWorkspace != nullptr) this->clusterWorkspace->prunedValid = false;
  if (this->deviceBackend != nullptr) this->deviceBackend->invalidateNeighborList();
}

bool FLForceFieldEvaluator::checkCanReuseNeighborList(const FLCell& cell, double& outMaxAllowedDispSq) const noexcept
{
  outMaxAllowedDispSq = 0.0;
  if (!this->neighborListValid || this->buildRx.size() != this->atomCount)
  {
    return false;
  }
  if (this->neighborSkinA <= 0.0)
  {
    return cellsMatchExactly(cell, this->buildCell);
  }
  const double da = std::abs(cell.lx - this->buildCell.lx);
  const double db = double3(cell.xy - this->buildCell.xy, cell.ly - this->buildCell.ly, 0.0).length();
  const double dc =
      double3(cell.xz - this->buildCell.xz, cell.yz - this->buildCell.yz, cell.lz - this->buildCell.lz).length();
  const double minBuildHeight = this->buildCell.minimumPerpendicularHeight();
  const double cellShiftBound = static_cast<double>(this->buildMaxAbsUnwrappedShift.x) * da +
                                static_cast<double>(this->buildMaxAbsUnwrappedShift.y) * db +
                                static_cast<double>(this->buildMaxAbsUnwrappedShift.z) * dc;
  const double skinBudget = 0.95 * this->neighborSkinA;
  if ((da + db + dc) <= 0.05 * minBuildHeight && cellShiftBound < skinBudget)
  {
    const double maxAllowedAtomDisp = 0.5 * (skinBudget - cellShiftBound);
    outMaxAllowedDispSq = maxAllowedAtomDisp * maxAllowedAtomDisp;
    return true;
  }
  return false;
}

void FLForceFieldEvaluator::unwrapStateIntoEvalR(const FLState& state)
{
  struct UnwrapCtx
  {
    const FLState* st{};
    double* rx{};
    double* ry{};
    double* rz{};
  } ctx{&state, this->evalRx.data(), this->evalRy.data(), this->evalRz.data()};

  this->parallelFor(
      this->atomCount, 256uz,
      [](std::size_t beg, std::size_t end, std::size_t, void* p)
      {
        auto& c = *static_cast<UnwrapCtx*>(p);
        const FLCell cell = c.st->cell;
        const FLAtomRecord* __restrict atoms = c.st->atoms.data();
        for (std::size_t s = beg; s < end; ++s)
        {
          const double3 ru = cell.unwrapPosition(atoms[s].position, atoms[s].image);
          c.rx[s] = ru.x;
          c.ry[s] = ru.y;
          c.rz[s] = ru.z;
        }
      },
      &ctx);
}

void FLForceFieldEvaluator::ensureNeighborList(const FLState& state)
{
  if (state.atoms.size() != this->atomCount)
  {
    throw std::invalid_argument("[FrenkelLadd]: state atom count mismatch in ensureNeighborList");
  }

  this->unwrapStateIntoEvalR(state);

  double maxAllowedDispSq = 0.0;
  if (this->checkCanReuseNeighborList(state.cell, maxAllowedDispSq))
  {
    const bool strictZero = (this->neighborSkinA <= 0.0);
    std::atomic<std::uint32_t> exceeded{0u};
    struct SkinCtx
    {
      const FLForceFieldEvaluator* self{};
      double maxSq{};
      bool strictZero{};
      std::atomic<std::uint32_t>* flag{};
    } sctx{this, maxAllowedDispSq, strictZero, &exceeded};

    this->parallelFor(
        this->atomCount, 256uz,
        [](std::size_t beg, std::size_t end, std::size_t, void* p)
        {
          auto& c = *static_cast<SkinCtx*>(p);
          if (c.flag->load(std::memory_order_relaxed) != 0u) return;
          const double* __restrict rx = c.self->evalRx.data();
          const double* __restrict ry = c.self->evalRy.data();
          const double* __restrict rz = c.self->evalRz.data();
          const double* __restrict bx = c.self->buildRx.data();
          const double* __restrict by = c.self->buildRy.data();
          const double* __restrict bz = c.self->buildRz.data();
          bool hit = false;
#if RASPA_FL_X86_AVX2_DISPATCH
          if (c.self->clusterWorkspace->hasAvx2)
          {
            hit = skinExceededRangeAvx2(rx, ry, rz, bx, by, bz, beg, end, c.maxSq, c.strictZero);
          }
          else
#endif
          {
            const double thresh = c.strictZero ? 0.0 : c.maxSq;
            for (std::size_t s = beg; s < end; ++s)
            {
              const double dx = rx[s] - bx[s];
              const double dy = ry[s] - by[s];
              const double dz = rz[s] - bz[s];
              if (!(dx * dx + dy * dy + dz * dz <= thresh))
              {
                hit = true;
                break;
              }
            }
          }
          if (hit) c.flag->store(1u, std::memory_order_relaxed);
        },
        &sctx);

    if (exceeded.load(std::memory_order_relaxed) == 0u)
    {
      return;
    }
  }

  this->rebuildNeighborListFromEvalR(state.cell);
}

void FLForceFieldEvaluator::rebuildNeighborListFromEvalR(const FLCell& cell)
{
  ClusterWorkspace& cw = *this->clusterWorkspace;
  const double buildRadius = this->maxCutoffA + this->neighborSkinA;
  const double buildRadiusSq = buildRadius * buildRadius;
  const double3 widths = cell.perpendicularHeights();
  const bool wantCluster = (cell.minimumPerpendicularHeight() > buildRadius);

  cw.sWrappedScratch.resize(this->atomCount);
  cw.wrapIntScratch.resize(this->atomCount);
  cw.posWrappedScratch.resize(this->atomCount);
  if (wantCluster)
  {
    cw.mortonPrimaryScratch.resize(this->atomCount);
  }

  struct WrapBuildCtx
  {
    FLCell cell{};
    const double* rx{};
    const double* ry{};
    const double* rz{};
    double3* sWrapped{};
    int3* wrapInt{};
    double3* posWrapped{};
    std::pair<std::uint32_t, std::uint32_t>* mortonPrimary{};
    bool computeMorton{false};
  } wctx{cell,
         this->evalRx.data(),
         this->evalRy.data(),
         this->evalRz.data(),
         cw.sWrappedScratch.data(),
         cw.wrapIntScratch.data(),
         cw.posWrappedScratch.data(),
         wantCluster ? cw.mortonPrimaryScratch.data() : nullptr,
         wantCluster};

  this->parallelFor(
      this->atomCount, 256uz,
      [](std::size_t beg, std::size_t end, std::size_t, void* p)
      {
        auto& c = *static_cast<WrapBuildCtx*>(p);
        for (std::size_t slot = beg; slot < end; ++slot)
        {
          const double3 ru(c.rx[slot], c.ry[slot], c.rz[slot]);
          const double3 sFull = c.cell.toFractional(ru);
          int wx = static_cast<int>(std::floor(sFull.x));
          int wy = static_cast<int>(std::floor(sFull.y));
          int wz = static_cast<int>(std::floor(sFull.z));
          double sx = sFull.x - static_cast<double>(wx);
          double sy = sFull.y - static_cast<double>(wy);
          double sz = sFull.z - static_cast<double>(wz);
          if (sx >= 1.0)
          {
            sx -= 1.0;
            ++wx;
          }
          if (sy >= 1.0)
          {
            sy -= 1.0;
            ++wy;
          }
          if (sz >= 1.0)
          {
            sz -= 1.0;
            ++wz;
          }
          c.wrapInt[slot] = int3(wx, wy, wz);
          c.sWrapped[slot] = double3(sx, sy, sz);
          c.posWrapped[slot] = c.cell.toCartesian(double3(sx, sy, sz));
          if (c.computeMorton)
          {
            c.mortonPrimary[slot] = {mortonCodeUnitCube(sx, sy, sz), static_cast<std::uint32_t>(slot)};
          }
        }
      },
      &wctx);

  int maxWrapX = 0;
  int maxWrapY = 0;
  int maxWrapZ = 0;
  for (const int3& w : cw.wrapIntScratch)
  {
    maxWrapX = std::max(maxWrapX, std::abs(w.x));
    maxWrapY = std::max(maxWrapY, std::abs(w.y));
    maxWrapZ = std::max(maxWrapZ, std::abs(w.z));
  }
  const int sxShellBound = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.x)));
  const int syShellBound = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.y)));
  const int szShellBound = std::max(1, static_cast<int>(std::ceil(buildRadius / widths.z)));
  this->buildMaxAbsUnwrappedShift =
      int3(sxShellBound + 2 * maxWrapX + 1, syShellBound + 2 * maxWrapY + 1, szShellBound + 2 * maxWrapZ + 1);

  int kStencil = 0;
  int nxBins = 0;
  int nyBins = 0;
  int nzBins = 0;
  const int nx2 = static_cast<int>(std::floor((2.0 * widths.x) / buildRadius));
  const int ny2 = static_cast<int>(std::floor((2.0 * widths.y) / buildRadius));
  const int nz2 = static_cast<int>(std::floor((2.0 * widths.z) / buildRadius));
  if (nx2 >= 5 && ny2 >= 5 && nz2 >= 5)
  {
    kStencil = 2;
    nxBins = nx2;
    nyBins = ny2;
    nzBins = nz2;
  }
  else
  {
    const int nx1 = static_cast<int>(std::floor(widths.x / buildRadius));
    const int ny1 = static_cast<int>(std::floor(widths.y / buildRadius));
    const int nz1 = static_cast<int>(std::floor(widths.z / buildRadius));
    if (nx1 >= 3 && ny1 >= 3 && nz1 >= 3)
    {
      kStencil = 1;
      nxBins = nx1;
      nyBins = ny1;
      nzBins = nz1;
    }
  }

  this->uniqueShifts.clear();
  std::array<int, 27> smallShiftIdx{};
  smallShiftIdx.fill(-1);
  auto resolveShiftIndex = [&](const int3& s) -> std::uint32_t
  {
    if (s.x >= -1 && s.x <= 1 && s.y >= -1 && s.y <= 1 && s.z >= -1 && s.z <= 1)
    {
      const auto key27 = static_cast<std::size_t>((s.x + 1) * 9 + (s.y + 1) * 3 + (s.z + 1));
      if (smallShiftIdx[key27] < 0)
      {
        smallShiftIdx[key27] = static_cast<int>(this->uniqueShifts.size());
        this->uniqueShifts.push_back(s);
      }
      return static_cast<std::uint32_t>(smallShiftIdx[key27]);
    }
    for (std::size_t k = 0; k < this->uniqueShifts.size(); ++k)
    {
      if (this->uniqueShifts[k] == s) return static_cast<std::uint32_t>(k);
    }
    const auto idx = static_cast<std::uint32_t>(this->uniqueShifts.size());
    this->uniqueShifts.push_back(s);
    return idx;
  };

  auto isExcludedFast = [&](std::size_t slotI, std::size_t slotJ, const int3& unwrappedShiftJ) noexcept -> bool
  {
    const bool iLeJ = (slotI <= slotJ);
    const std::size_t sMin = iLeJ ? slotI : slotJ;
    const auto sMax = static_cast<std::uint32_t>(iLeJ ? slotJ : slotI);
    const int ox = iLeJ ? unwrappedShiftJ.x : -unwrappedShiftJ.x;
    const int oy = iLeJ ? unwrappedShiftJ.y : -unwrappedShiftJ.y;
    const int oz = iLeJ ? unwrappedShiftJ.z : -unwrappedShiftJ.z;
    for (const ExcludedTarget& entry : this->excludedByMinSlot[sMin])
    {
      if (entry.slotB > sMax) break;
      if (entry.slotB == sMax && entry.ox == ox && entry.oy == oy && entry.oz == oz) return true;
    }
    return false;
  };

  if (kStencil >= 1)
  {
    const std::size_t totalBins =
        static_cast<std::size_t>(nxBins) * static_cast<std::size_t>(nyBins) * static_cast<std::size_t>(nzBins);
    cw.binHeadScratch.assign(totalBins, -1);
    cw.binNextScratch.resize(this->atomCount);
    const auto nyB = static_cast<std::size_t>(nyBins);
    const auto nzB = static_cast<std::size_t>(nzBins);
    for (std::size_t slot = 0; slot < this->atomCount; ++slot)
    {
      const int bx =
          std::clamp(static_cast<int>(cw.sWrappedScratch[slot].x * static_cast<double>(nxBins)), 0, nxBins - 1);
      const int by =
          std::clamp(static_cast<int>(cw.sWrappedScratch[slot].y * static_cast<double>(nyBins)), 0, nyBins - 1);
      const int bz =
          std::clamp(static_cast<int>(cw.sWrappedScratch[slot].z * static_cast<double>(nzBins)), 0, nzBins - 1);
      const std::size_t bIdx =
          (static_cast<std::size_t>(bx) * nyB + static_cast<std::size_t>(by)) * nzB + static_cast<std::size_t>(bz);
      cw.binNextScratch[slot] = cw.binHeadScratch[bIdx];
      cw.binHeadScratch[bIdx] = static_cast<int>(slot);
    }
  }

  cw.prunedValid = false;

  if (wantCluster)
  {
    cw.clusterActive = true;
    cw.iClusters = (this->atomCount + 3uz) / 4uz;
    cw.iPadded = cw.iClusters * 4uz;

    std::ranges::sort(cw.mortonPrimaryScratch);
    cw.iLocalToSlot.assign(cw.iPadded, 0u);
    cw.slotToILocal.resize(this->atomCount);
    for (std::size_t k = 0; k < this->atomCount; ++k)
    {
      const std::uint32_t s = cw.mortonPrimaryScratch[k].second;
      cw.iLocalToSlot[k] = s;
      cw.slotToILocal[s] = static_cast<std::uint32_t>(k);
    }

    // Prepare per-thread cluster pair accumulators & L1d-resident iDegLocal arrays (zero heap allocations on steady
    // steps)
    for (std::size_t t = 0; t < this->threadCount; ++t)
    {
      auto& td = cw.threadData[t];
      td.rawCentral.clear();
      td.rawShifted.clear();
      td.iDegLocal.assign(cw.iPadded, 0u);
      td.iWriteLocal.resize(cw.iPadded);
    }

    struct PairScanCtx
    {
      FLForceFieldEvaluator* self{};
      FLCell cell{};
      double radSq{};
      int nxB{};
      int nyB{};
      int nzB{};
      int kS{};
      int sxMax{};
      int syMax{};
      int szMax{};
    } pctx{this, cell, buildRadiusSq, nxBins, nyBins, nzBins, kStencil, sxShellBound, syShellBound, szShellBound};

    if (kStencil >= 1)
    {
      const std::size_t totalBins =
          static_cast<std::size_t>(nxBins) * static_cast<std::size_t>(nyBins) * static_cast<std::size_t>(nzBins);
      this->parallelFor(
          totalBins, 16uz,
          [](std::size_t binBeg, std::size_t binEnd, std::size_t tid, void* p)
          {
            auto& c = *static_cast<PairScanCtx*>(p);
            auto& cwRef = *c.self->clusterWorkspace;
            auto& td = cwRef.threadData[tid];
            auto& outC = td.rawCentral;
            auto& outS = td.rawShifted;
            std::uint32_t* __restrict myDeg = td.iDegLocal.data();
            const std::uint32_t* __restrict slotToILoc = cwRef.slotToILocal.data();
            const int* __restrict head = cwRef.binHeadScratch.data();
            const int* __restrict next = cwRef.binNextScratch.data();
            const double3* __restrict posW = cwRef.posWrappedScratch.data();
            const int3* __restrict wrapI = cwRef.wrapIntScratch.data();
            const auto& exclByMin = c.self->excludedByMinSlot;

            auto isExcl = [&](std::size_t slotI, std::size_t slotJ, const int3& uShift) noexcept -> bool
            {
              const bool iLeJ = (slotI <= slotJ);
              const std::size_t sMin = iLeJ ? slotI : slotJ;
              const auto sMax = static_cast<std::uint32_t>(iLeJ ? slotJ : slotI);
              const int ox = iLeJ ? uShift.x : -uShift.x;
              const int oy = iLeJ ? uShift.y : -uShift.y;
              const int oz = iLeJ ? uShift.z : -uShift.z;
              for (const ExcludedTarget& entry : exclByMin[sMin])
              {
                if (entry.slotB > sMax) break;
                if (entry.slotB == sMax && entry.ox == ox && entry.oy == oy && entry.oz == oz) return true;
              }
              return false;
            };

            const auto nyU = static_cast<std::size_t>(c.nyB);
            const auto nzU = static_cast<std::size_t>(c.nzB);
            const std::size_t nyz = nyU * nzU;
            for (std::size_t homeBin = binBeg; homeBin < binEnd; ++homeBin)
            {
              if (head[homeBin] == -1) continue;
              const int bx = static_cast<int>(homeBin / nyz);
              const std::size_t rem = homeBin - static_cast<std::size_t>(bx) * nyz;
              const int by = static_cast<int>(rem / nzU);
              const int bz = static_cast<int>(rem - static_cast<std::size_t>(by) * nzU);

              for (int dz = 0; dz <= c.kS; ++dz)
              {
                int nbz = bz + dz;
                int shiftZ = 0;
                if (nbz >= c.nzB)
                {
                  nbz -= c.nzB;
                  shiftZ = 1;
                }
                const int dyMin = (dz == 0) ? 0 : -c.kS;
                for (int dy = dyMin; dy <= c.kS; ++dy)
                {
                  int nby = by + dy;
                  int shiftY = 0;
                  if (nby < 0)
                  {
                    nby += c.nyB;
                    shiftY = -1;
                  }
                  else if (nby >= c.nyB)
                  {
                    nby -= c.nyB;
                    shiftY = 1;
                  }
                  const int dxMin = (dz == 0 && dy == 0) ? 0 : -c.kS;
                  for (int dx = dxMin; dx <= c.kS; ++dx)
                  {
                    int nbx = bx + dx;
                    int shiftX = 0;
                    if (nbx < 0)
                    {
                      nbx += c.nxB;
                      shiftX = -1;
                    }
                    else if (nbx >= c.nxB)
                    {
                      nbx -= c.nxB;
                      shiftX = 1;
                    }
                    const std::size_t neighBin =
                        (static_cast<std::size_t>(nbx) * nyU + static_cast<std::size_t>(nby)) * nzU +
                        static_cast<std::size_t>(nbz);
                    if (head[neighBin] == -1) continue;

                    const bool sameBin = (dz == 0 && dy == 0 && dx == 0);
                    const int3 wrappedShift(shiftX, shiftY, shiftZ);
                    const double3 shiftVec = c.cell.rowMultiplyInt(wrappedShift);

                    for (int iInt = head[homeBin]; iInt != -1; iInt = next[static_cast<std::size_t>(iInt)])
                    {
                      const auto slotI = static_cast<std::size_t>(iInt);
                      const double3 pi = posW[slotI];
                      for (int jInt = head[neighBin]; jInt != -1; jInt = next[static_cast<std::size_t>(jInt)])
                      {
                        const auto slotJ = static_cast<std::size_t>(jInt);
                        if (sameBin && slotJ <= slotI) continue;
                        const double3 dr = (posW[slotJ] + shiftVec) - pi;
                        if (dr.length_squared() < c.radSq)
                        {
                          int3 uShift = wrappedShift - wrapI[slotJ] + wrapI[slotI];
                          if (!isExcl(slotI, slotJ, uShift))
                          {
                            if (uShift.x == 0 && uShift.y == 0 && uShift.z == 0)
                            {
                              const std::uint32_t ia = slotToILoc[slotI];
                              const std::uint32_t ib = slotToILoc[slotJ];
                              const std::uint32_t lo = std::min(ia, ib);
                              const std::uint32_t hi = std::max(ia, ib);
                              outC.push_back(ClusterWorkspace::RawCentralPair{lo, hi});
                              ++myDeg[lo];
                            }
                            else
                            {
                              std::size_t owner = slotI;
                              std::size_t target = slotJ;
                              if (owner != target)
                              {
                                const bool evenSum = (((owner + target) & 1uz) == 0uz);
                                if ((evenSum && owner > target) || (!evenSum && owner < target))
                                {
                                  std::swap(owner, target);
                                  uShift = -uShift;
                                }
                              }
                              const std::uint32_t ia = slotToILoc[owner];
                              outS.push_back(
                                  ClusterWorkspace::RawShiftedPair{ia, static_cast<std::uint32_t>(target), 0u, uShift});
                              ++myDeg[ia];
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          },
          &pctx);
    }
    else
    {
      this->parallelFor(
          this->atomCount, 16uz,
          [](std::size_t sBeg, std::size_t sEnd, std::size_t tid, void* p)
          {
            auto& c = *static_cast<PairScanCtx*>(p);
            auto& cwRef = *c.self->clusterWorkspace;
            auto& td = cwRef.threadData[tid];
            auto& outC = td.rawCentral;
            auto& outS = td.rawShifted;
            std::uint32_t* __restrict myDeg = td.iDegLocal.data();
            const std::uint32_t* __restrict slotToILoc = cwRef.slotToILocal.data();
            const double3* __restrict posW = cwRef.posWrappedScratch.data();
            const double3* __restrict sW = cwRef.sWrappedScratch.data();
            const int3* __restrict wrapI = cwRef.wrapIntScratch.data();
            const auto& exclByMin = c.self->excludedByMinSlot;
            const std::size_t nAtoms = c.self->atomCount;

            auto isExcl = [&](std::size_t slotI, std::size_t slotJ, const int3& uShift) noexcept -> bool
            {
              const bool iLeJ = (slotI <= slotJ);
              const std::size_t sMin = iLeJ ? slotI : slotJ;
              const auto sMax = static_cast<std::uint32_t>(iLeJ ? slotJ : slotI);
              const int ox = iLeJ ? uShift.x : -uShift.x;
              const int oy = iLeJ ? uShift.y : -uShift.y;
              const int oz = iLeJ ? uShift.z : -uShift.z;
              for (const ExcludedTarget& entry : exclByMin[sMin])
              {
                if (entry.slotB > sMax) break;
                if (entry.slotB == sMax && entry.ox == ox && entry.oy == oy && entry.oz == oz) return true;
              }
              return false;
            };

            for (std::size_t slotI = sBeg; slotI < sEnd; ++slotI)
            {
              const double3 pi = posW[slotI];
              for (std::size_t slotJ = slotI; slotJ < nAtoms; ++slotJ)
              {
                const double3 pj = posW[slotJ];
                const double3 ds = sW[slotJ] - sW[slotI];
                const int baseX = -static_cast<int>(std::llround(ds.x));
                const int baseY = -static_cast<int>(std::llround(ds.y));
                const int baseZ = -static_cast<int>(std::llround(ds.z));
                for (int ez = -c.szMax; ez <= c.szMax; ++ez)
                {
                  const int wz = baseZ + ez;
                  const double dz = (pj.z + static_cast<double>(wz) * c.cell.lz) - pi.z;
                  const double dz2 = dz * dz;
                  if (dz2 >= c.radSq) continue;
                  for (int ey = -c.syMax; ey <= c.syMax; ++ey)
                  {
                    const int wy = baseY + ey;
                    const double dy =
                        (pj.y + static_cast<double>(wy) * c.cell.ly + static_cast<double>(wz) * c.cell.yz) - pi.y;
                    const double dyz2 = dz2 + dy * dy;
                    if (dyz2 >= c.radSq) continue;
                    for (int ex = -c.sxMax; ex <= c.sxMax; ++ex)
                    {
                      const int wx = baseX + ex;
                      if (slotI == slotJ)
                      {
                        if (wx < 0) continue;
                        if (wx == 0 && wy < 0) continue;
                        if (wx == 0 && wy == 0 && wz <= 0) continue;
                      }
                      const double dx = (pj.x + static_cast<double>(wx) * c.cell.lx +
                                         static_cast<double>(wy) * c.cell.xy + static_cast<double>(wz) * c.cell.xz) -
                                        pi.x;
                      if (dyz2 + dx * dx < c.radSq)
                      {
                        int3 uShift = int3(wx, wy, wz) - wrapI[slotJ] + wrapI[slotI];
                        if (!isExcl(slotI, slotJ, uShift))
                        {
                          if (uShift.x == 0 && uShift.y == 0 && uShift.z == 0)
                          {
                            const std::uint32_t ia = slotToILoc[slotI];
                            const std::uint32_t ib = slotToILoc[slotJ];
                            const std::uint32_t lo = std::min(ia, ib);
                            const std::uint32_t hi = std::max(ia, ib);
                            outC.push_back(ClusterWorkspace::RawCentralPair{lo, hi});
                            ++myDeg[lo];
                          }
                          else
                          {
                            std::size_t owner = slotI;
                            std::size_t target = slotJ;
                            if (owner != target)
                            {
                              const bool evenSum = (((owner + target) & 1uz) == 0uz);
                              if ((evenSum && owner > target) || (!evenSum && owner < target))
                              {
                                std::swap(owner, target);
                                uShift = -uShift;
                              }
                            }
                            const std::uint32_t ia = slotToILoc[owner];
                            outS.push_back(
                                ClusterWorkspace::RawShiftedPair{ia, static_cast<std::uint32_t>(target), 0u, uShift});
                            ++myDeg[ia];
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          },
          &pctx);
    }

    // Resolve unique shift indices first, then deduplicate shifted ghost targets using sparse-reset flat table
    std::size_t totalCentral = 0uz;
    std::size_t totalShifted = 0uz;
    for (std::size_t t = 0; t < this->threadCount; ++t)
    {
      totalCentral += cw.threadData[t].rawCentral.size();
      totalShifted += cw.threadData[t].rawShifted.size();
      for (auto& p : cw.threadData[t].rawShifted)
      {
        p.auxIdx = resolveShiftIndex(p.shift);
      }
    }
    this->totalNeighborPairs = totalCentral + totalShifted;

    const std::size_t nShifts = this->uniqueShifts.size();
    cw.shiftVecsScratch.resize(nShifts);
    for (std::size_t k = 0; k < nShifts; ++k)
    {
      cw.shiftVecsScratch[k] = cell.rowMultiplyInt(this->uniqueShifts[k]);
    }

    constexpr std::size_t kMaxFlatGhostEntries = 4'000'000uz;
    const bool useFlatGhostTable = (nShifts * this->atomCount <= kMaxFlatGhostEntries);
    std::unordered_map<std::uint64_t, int> ghostIdMap;
    if (useFlatGhostTable)
    {
      const std::size_t needed = nShifts * this->atomCount;
      if (cw.ghostIdScratch.size() < needed)
      {
        cw.ghostIdScratch.resize(needed, -1);
      }
    }
    else
    {
      ghostIdMap.reserve(this->atomCount);
    }

    cw.rawGhostsScratch.clear();
    const double* __restrict rxPtr = this->evalRx.data();
    const double* __restrict ryPtr = this->evalRy.data();
    const double* __restrict rzPtr = this->evalRz.data();

    for (std::size_t t = 0; t < this->threadCount; ++t)
    {
      for (auto& p : cw.threadData[t].rawShifted)
      {
        const std::uint32_t slotJ = p.targetSlot;
        const std::uint32_t sIdx = p.auxIdx;
        int rawId = -1;
        if (useFlatGhostTable)
        {
          const std::size_t flatKey = static_cast<std::size_t>(sIdx) * this->atomCount + slotJ;
          int& idRef = cw.ghostIdScratch[flatKey];
          if (idRef < 0)
          {
            idRef = static_cast<int>(cw.rawGhostsScratch.size());
            const double3& sv = cw.shiftVecsScratch[sIdx];
            cw.rawGhostsScratch.push_back(ClusterWorkspace::RawGhost{
                slotJ, sIdx, flatKey, double3(rxPtr[slotJ] + sv.x, ryPtr[slotJ] + sv.y, rzPtr[slotJ] + sv.z)});
          }
          rawId = idRef;
        }
        else
        {
          const std::uint64_t packedKey = (static_cast<std::uint64_t>(sIdx) << 32u) | slotJ;
          const auto it = ghostIdMap.find(packedKey);
          if (it != ghostIdMap.end())
          {
            rawId = it->second;
          }
          else
          {
            rawId = static_cast<int>(cw.rawGhostsScratch.size());
            ghostIdMap.emplace(packedKey, rawId);
            const double3& sv = cw.shiftVecsScratch[sIdx];
            cw.rawGhostsScratch.push_back(ClusterWorkspace::RawGhost{
                slotJ, sIdx, 0uz, double3(rxPtr[slotJ] + sv.x, ryPtr[slotJ] + sv.y, rzPtr[slotJ] + sv.z)});
          }
        }
        p.auxIdx = static_cast<std::uint32_t>(rawId);
      }
    }

    if (useFlatGhostTable)
    {
      for (const auto& g : cw.rawGhostsScratch)
      {
        cw.ghostIdScratch[g.flatKey] = -1;
      }
    }

    cw.nGhosts = cw.rawGhostsScratch.size();
    cw.rawGhostToSortedScratch.resize(cw.nGhosts);
    cw.ghostSlot.resize(cw.nGhosts);
    cw.ghostShiftIdx.resize(cw.nGhosts);
    if (cw.nGhosts > 0uz)
    {
      double3 gLo = cw.rawGhostsScratch[0].pos;
      double3 gHi = gLo;
      for (const auto& g : cw.rawGhostsScratch)
      {
        gLo.x = std::min(gLo.x, g.pos.x);
        gLo.y = std::min(gLo.y, g.pos.y);
        gLo.z = std::min(gLo.z, g.pos.z);
        gHi.x = std::max(gHi.x, g.pos.x);
        gHi.y = std::max(gHi.y, g.pos.y);
        gHi.z = std::max(gHi.z, g.pos.z);
      }
      const double invEx = 1.0 / std::max(1.0, gHi.x - gLo.x);
      const double invEy = 1.0 / std::max(1.0, gHi.y - gLo.y);
      const double invEz = 1.0 / std::max(1.0, gHi.z - gLo.z);
      cw.mortonGhostScratch.resize(cw.nGhosts);
      for (std::size_t g = 0; g < cw.nGhosts; ++g)
      {
        const double3& p = cw.rawGhostsScratch[g].pos;
        cw.mortonGhostScratch[g] = {
            mortonCodeUnitCube((p.x - gLo.x) * invEx, (p.y - gLo.y) * invEy, (p.z - gLo.z) * invEz),
            static_cast<std::uint32_t>(g)};
      }
      std::ranges::sort(cw.mortonGhostScratch);
      for (std::size_t gs = 0; gs < cw.nGhosts; ++gs)
      {
        const std::uint32_t rawId = cw.mortonGhostScratch[gs].second;
        cw.rawGhostToSortedScratch[rawId] = static_cast<std::uint32_t>(gs);
        cw.ghostSlot[gs] = cw.rawGhostsScratch[rawId].slot;
        cw.ghostShiftIdx[gs] = cw.rawGhostsScratch[rawId].shiftIdx;
      }
    }

    // Build compact CSR mapping global slot s -> sorted ghost local indices (size == nGhosts, independent of threads!)
    cw.ghostDegScratch.assign(this->atomCount, 0u);
    for (std::size_t gs = 0; gs < cw.nGhosts; ++gs)
    {
      ++cw.ghostDegScratch[cw.ghostSlot[gs]];
    }
    cw.ghostsOfSlotOffsets.resize(this->atomCount + 1uz);
    cw.ghostsOfSlotOffsets[0] = 0u;
    for (std::size_t s = 0; s < this->atomCount; ++s)
    {
      cw.ghostsOfSlotOffsets[s + 1uz] = cw.ghostsOfSlotOffsets[s] + cw.ghostDegScratch[s];
    }
    cw.ghostWriteScratch.assign(cw.ghostsOfSlotOffsets.begin(), cw.ghostsOfSlotOffsets.end());
    cw.ghostsOfSlotJLoc.resize(cw.nGhosts);
    const auto iPaddedU32 = static_cast<std::uint32_t>(cw.iPadded);
    for (std::size_t gs = 0; gs < cw.nGhosts; ++gs)
    {
      const std::uint32_t s = cw.ghostSlot[gs];
      cw.ghostsOfSlotJLoc[cw.ghostWriteScratch[s]++] = iPaddedU32 + static_cast<std::uint32_t>(gs);
    }

    cw.jClusters = (cw.iPadded + cw.nGhosts + 3uz) / 4uz;
    cw.jPadded = cw.jClusters * 4uz;
    cw.localX.resize(cw.jClusters);
    cw.localY.resize(cw.jClusters);
    cw.localZ.resize(cw.jClusters);
    cw.localCharge.assign(cw.jClusters, AlignedDouble4{});
    cw.pruneLocalX.resize(cw.jClusters);
    cw.pruneLocalY.resize(cw.jClusters);
    cw.pruneLocalZ.resize(cw.jClusters);
    cw.localType.assign(cw.jPadded, 0u);
    cw.iRowOffset.assign(cw.iPadded, 0uz);

    const std::size_t stride = this->maxAtomType + 1uz;
    for (std::size_t k = 0; k < this->atomCount; ++k)
    {
      const std::uint32_t s = cw.iLocalToSlot[k];
      const std::uint16_t tp = this->typeBySlot[s];
      cw.localType[k] = tp;
      cw.iRowOffset[k] = static_cast<std::size_t>(tp) * stride;
      cw.localCharge[k >> 2u].v[k & 3u] = this->chargeBySlot[s];
    }
    for (std::size_t gs = 0; gs < cw.nGhosts; ++gs)
    {
      const std::size_t jLoc = cw.iPadded + gs;
      const std::uint32_t s = cw.ghostSlot[gs];
      cw.localType[jLoc] = this->typeBySlot[s];
      cw.localCharge[jLoc >> 2u].v[jLoc & 3u] = this->chargeBySlot[s];
    }

    cw.clusterIFx.assign(cw.iClusters, AlignedDouble4{});
    cw.clusterIFy.assign(cw.iClusters, AlignedDouble4{});
    cw.clusterIFz.assign(cw.iClusters, AlignedDouble4{});
    for (std::size_t t = 0; t < this->threadCount; ++t)
    {
      cw.threadData[t].clusterJFx.resize(cw.jClusters);
      cw.threadData[t].clusterJFy.resize(cw.jClusters);
      cw.threadData[t].clusterJFz.resize(cw.jClusters);
    }

    // 2D prefix sum over per-thread iDegLocal -> lock-free parallel iTargets scatter
    cw.iStartScratch.resize(cw.iPadded + 1uz);
    std::uint32_t running = 0u;
    for (std::size_t k = 0; k < cw.iPadded; ++k)
    {
      cw.iStartScratch[k] = running;
      for (std::size_t t = 0; t < this->threadCount; ++t)
      {
        cw.threadData[t].iWriteLocal[k] = running;
        running += cw.threadData[t].iDegLocal[k];
      }
    }
    cw.iStartScratch[cw.iPadded] = running;
    cw.iTargetsScratch.resize(running);

    this->parallelFor(
        this->threadCount, 1uz,
        [](std::size_t tBeg, std::size_t tEnd, std::size_t, void* p)
        {
          auto& cwRef = *static_cast<ClusterWorkspace*>(p);
          const auto iPadU32 = static_cast<std::uint32_t>(cwRef.iPadded);
          const std::uint32_t* __restrict rawToSorted = cwRef.rawGhostToSortedScratch.data();
          std::uint32_t* __restrict iTarg = cwRef.iTargetsScratch.data();
          for (std::size_t t = tBeg; t < tEnd; ++t)
          {
            auto& td = cwRef.threadData[t];
            std::uint32_t* __restrict iWr = td.iWriteLocal.data();
            for (const auto& cp : td.rawCentral)
            {
              iTarg[iWr[cp.lo]++] = cp.hi;
            }
            for (const auto& sp : td.rawShifted)
            {
              iTarg[iWr[sp.ownerOrIA]++] = iPadU32 + rawToSorted[sp.auxIdx];
            }
          }
        },
        &cw);

    // Partition iClusters into L1d-sized 16-cluster micro-tiles and fold 4x4 (jCluster, mask16) blocks in parallel
    constexpr std::size_t kClustersPerTile = 16uz;
    const std::size_t numTiles = (cw.iClusters + kClustersPerTile - 1uz) / kClustersPerTile;
    cw.clusterTiles.resize(numTiles);
    for (std::size_t cm = 0; cm < numTiles; ++cm)
    {
      cw.clusterTiles[cm].icBegin = cm * kClustersPerTile;
      cw.clusterTiles[cm].icEnd = std::min(cw.iClusters, (cm + 1uz) * kClustersPerTile);
    }

    struct FoldCtx
    {
      ClusterWorkspace* cw{};
      std::size_t atomCount{};
    } fctx{&cw, this->atomCount};

    this->parallelFor(
        numTiles, 1uz,
        [](std::size_t cmBeg, std::size_t cmEnd, std::size_t tid, void* p)
        {
          auto& c = *static_cast<FoldCtx*>(p);
          auto& cwRef = *c.cw;
          auto& td = cwRef.threadData[tid];
          if (td.stampOfJC.size() < cwRef.jClusters)
          {
            td.stampOfJC.assign(cwRef.jClusters, 0u);
            td.entryOfJC.resize(cwRef.jClusters);
          }
          const std::uint32_t* __restrict iStart = cwRef.iStartScratch.data();
          const std::uint32_t* __restrict iTargets = cwRef.iTargetsScratch.data();

          for (std::size_t cm = cmBeg; cm < cmEnd; ++cm)
          {
            auto& tile = cwRef.clusterTiles[cm];
            const std::size_t icCount = tile.icEnd - tile.icBegin;
            tile.outerStart.resize(icCount + 1uz);
            tile.outerJC.clear();
            tile.outerMask.clear();

            for (std::size_t localIC = 0; localIC < icCount; ++localIC)
            {
              const std::size_t ic = tile.icBegin + localIC;
              tile.outerStart[localIC] = static_cast<std::uint32_t>(tile.outerJC.size());
              std::uint32_t stamp = ++td.currentStamp;
              if (stamp == 0u) [[unlikely]]
              {
                std::ranges::fill(td.stampOfJC, 0u);
                td.currentStamp = 1u;
                stamp = 1u;
              }
              for (std::size_t a = 0; a < 4; ++a)
              {
                const std::size_t iLoc = ic * 4uz + a;
                if (iLoc >= c.atomCount) break;
                for (std::uint32_t n = iStart[iLoc]; n < iStart[iLoc + 1uz]; ++n)
                {
                  const std::uint32_t jLoc = iTargets[n];
                  const std::uint32_t jc = jLoc >> 2u;
                  const std::uint32_t lane = jLoc & 3u;
                  std::uint32_t entry = 0u;
                  if (td.stampOfJC[jc] != stamp)
                  {
                    entry = static_cast<std::uint32_t>(tile.outerJC.size());
                    tile.outerJC.push_back(jc);
                    tile.outerMask.push_back(0u);
                    td.stampOfJC[jc] = stamp;
                    td.entryOfJC[jc] = entry;
                  }
                  else
                  {
                    entry = td.entryOfJC[jc];
                  }
                  tile.outerMask[entry] |= 1u << (static_cast<std::uint32_t>(a) * 4u + lane);
                }
              }
            }
            tile.outerStart[icCount] = static_cast<std::uint32_t>(tile.outerJC.size());
          }
        },
        &fctx);
  }
  else
  {
    // General fallback CSR half-neighbor list for small cells where minPerpendicularHeight <= cutoff + skin
    cw.clusterActive = false;
    cw.centralDegScratch.assign(this->atomCount, 0u);
    cw.shiftedDegScratch.assign(this->atomCount, 0u);
    auto& rawC = cw.threadData[0].rawCentral;
    auto& rawS = cw.threadData[0].rawShifted;
    rawC.clear();
    rawS.clear();

    for (std::size_t slotI = 0; slotI < this->atomCount; ++slotI)
    {
      const double3 pi = cw.posWrappedScratch[slotI];
      for (std::size_t slotJ = slotI; slotJ < this->atomCount; ++slotJ)
      {
        const double3 pj = cw.posWrappedScratch[slotJ];
        const double3 ds = cw.sWrappedScratch[slotJ] - cw.sWrappedScratch[slotI];
        const int baseX = -static_cast<int>(std::llround(ds.x));
        const int baseY = -static_cast<int>(std::llround(ds.y));
        const int baseZ = -static_cast<int>(std::llround(ds.z));

        for (int ez = -szShellBound; ez <= szShellBound; ++ez)
        {
          const int wz = baseZ + ez;
          const double dz = (pj.z + static_cast<double>(wz) * cell.lz) - pi.z;
          const double dz2 = dz * dz;
          if (dz2 >= buildRadiusSq) continue;

          for (int ey = -syShellBound; ey <= syShellBound; ++ey)
          {
            const int wy = baseY + ey;
            const double dy = (pj.y + static_cast<double>(wy) * cell.ly + static_cast<double>(wz) * cell.yz) - pi.y;
            const double dyz2 = dz2 + dy * dy;
            if (dyz2 >= buildRadiusSq) continue;

            for (int ex = -sxShellBound; ex <= sxShellBound; ++ex)
            {
              const int wx = baseX + ex;
              if (slotI == slotJ)
              {
                if (wx < 0) continue;
                if (wx == 0 && wy < 0) continue;
                if (wx == 0 && wy == 0 && wz <= 0) continue;
              }
              const double dx = (pj.x + static_cast<double>(wx) * cell.lx + static_cast<double>(wy) * cell.xy +
                                 static_cast<double>(wz) * cell.xz) -
                                pi.x;
              if (dyz2 + dx * dx < buildRadiusSq)
              {
                int3 unwrappedShift = int3(wx, wy, wz) - cw.wrapIntScratch[slotJ] + cw.wrapIntScratch[slotI];
                if (!isExcludedFast(slotI, slotJ, unwrappedShift))
                {
                  std::size_t owner = slotI;
                  std::size_t target = slotJ;
                  if (owner != target)
                  {
                    const bool evenSum = (((owner + target) & 1uz) == 0uz);
                    if ((evenSum && owner > target) || (!evenSum && owner < target))
                    {
                      std::swap(owner, target);
                      unwrappedShift = -unwrappedShift;
                    }
                  }
                  if (unwrappedShift.x == 0 && unwrappedShift.y == 0 && unwrappedShift.z == 0)
                  {
                    ++cw.centralDegScratch[owner];
                    rawC.push_back(ClusterWorkspace::RawCentralPair{static_cast<std::uint32_t>(owner),
                                                                    static_cast<std::uint32_t>(target)});
                  }
                  else
                  {
                    ++cw.shiftedDegScratch[owner];
                    rawS.push_back(ClusterWorkspace::RawShiftedPair{
                        static_cast<std::uint32_t>(owner), static_cast<std::uint32_t>(target), 0u, unwrappedShift});
                  }
                }
              }
            }
          }
        }
      }
    }

    this->centralRowOffsets[0] = 0u;
    this->shiftedRowOffsets[0] = 0u;
    for (std::size_t i = 0; i < this->atomCount; ++i)
    {
      this->centralRowOffsets[i + 1uz] = this->centralRowOffsets[i] + cw.centralDegScratch[i];
      this->shiftedRowOffsets[i + 1uz] = this->shiftedRowOffsets[i] + cw.shiftedDegScratch[i];
    }
    this->centralTargets.resize(rawC.size());
    this->shiftedTargets.resize(rawS.size());
    cw.cWriteScratch.assign(this->centralRowOffsets.begin(), this->centralRowOffsets.end());
    cw.sWriteScratch.assign(this->shiftedRowOffsets.begin(), this->shiftedRowOffsets.end());
    for (const auto& p : rawC)
    {
      this->centralTargets[cw.cWriteScratch[p.lo]++] = p.hi;
    }
    for (const auto& p : rawS)
    {
      const std::uint32_t sIdx = resolveShiftIndex(p.shift);
      this->shiftedTargets[cw.sWriteScratch[p.ownerOrIA]++] = FLShiftedNeighbor{p.targetSlot, sIdx};
    }
    this->totalNeighborPairs = this->centralTargets.size() + this->shiftedTargets.size();
  }

  this->buildCell = cell;
  std::memcpy(this->buildRx.data(), this->evalRx.data(), this->atomCount * sizeof(double));
  std::memcpy(this->buildRy.data(), this->evalRy.data(), this->atomCount * sizeof(double));
  std::memcpy(this->buildRz.data(), this->evalRz.data(), this->atomCount * sizeof(double));
  this->neighborListValid = true;
  ++this->neighborListRebuilds;
}

void FLForceFieldEvaluator::executeBondedTask(std::size_t taskIdx, std::size_t tid, bool computeVirial,
                                              bool computeEnergy)
{
  ThreadScratch& scratch = this->threadScratch[tid];
  ClusterWorkspace& cw = *this->clusterWorkspace;
  auto& td = cw.threadData[tid];
  const auto& desc = cw.bondedTasks[taskIdx];
  const auto beg = static_cast<std::size_t>(desc.begin);
  const auto end = static_cast<std::size_t>(desc.end);

  double* __restrict bfx = td.bondedFx.data();
  double* __restrict bfy = td.bondedFy.data();
  double* __restrict bfz = td.bondedFz.data();
  const double* __restrict px = this->evalRx.data();
  const double* __restrict py = this->evalRy.data();
  const double* __restrict pz = this->evalRz.data();
  const double* __restrict bshX = cw.bondedShiftX.data();
  const double* __restrict bshY = cw.bondedShiftY.data();
  const double* __restrict bshZ = cw.bondedShiftZ.data();

  if (desc.kind == 0u)
  {
    ExactAccumulator eBondAcc{};
    double eBondBlk = 0.0;
    for (std::size_t idx = beg; idx < end; ++idx)
    {
      const ClusterWorkspace::FastBondTerm& term = cw.fastBonds[idx];
      const FLBondCoeff& coeff = this->bondCoeffsFlat[term.coeffType];
      const std::uint32_t sh = term.shift1From0;
      const double3 u((px[term.s1] - px[term.s0]) + bshX[sh], (py[term.s1] - py[term.s0]) + bshY[sh],
                      (pz[term.s1] - pz[term.s0]) + bshZ[sh]);
      const double rSq = u.length_squared();
      if (!(rSq > 1.0e-24)) [[unlikely]]
      {
        this->evalErrorCode.store(1, std::memory_order_relaxed);
        return;
      }
      const double r = std::sqrt(rSq);
      const double diff = r - coeff.r0A;
      double dUdr = 0.0;
      if (coeff.style == FLBondStyle::Harmonic)
      {
        if (computeEnergy) eBondBlk += coeff.kKcalMolA2 * diff * diff;
        dUdr = 2.0 * coeff.kKcalMolA2 * diff;
      }
      else if (coeff.style == FLBondStyle::Morse)
      {
        const double ex = std::exp(-coeff.param3 * diff);
        const double oneMinusEx = 1.0 - ex;
        if (computeEnergy) eBondBlk += coeff.kKcalMolA2 * oneMinusEx * oneMinusEx;
        dUdr = 2.0 * coeff.kKcalMolA2 * coeff.param3 * ex * oneMinusEx;
      }
      else
      {
        if (computeEnergy)
        {
          eBondBlk += diff * diff * (coeff.kKcalMolA2 + diff * (coeff.param3 + coeff.param4 * diff));
        }
        dUdr = diff * (2.0 * coeff.kKcalMolA2 + diff * (3.0 * coeff.param3 + 4.0 * coeff.param4 * diff));
      }
      if (computeEnergy && ((idx - beg + 1uz) & 15uz) == 0uz)
      {
        eBondAcc.add(eBondBlk);
        eBondBlk = 0.0;
      }
      const double3 g = (dUdr / r) * u;
      if (computeVirial)
      {
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s1, u, g);
      }
      else
      {
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s1, g);
      }
    }
    if (computeEnergy)
    {
      if (eBondBlk != 0.0) eBondAcc.add(eBondBlk);
      scratch.ebond += eBondAcc.total();
    }
    return;
  }

  if (desc.kind == 1u)
  {
    ExactAccumulator eAngleAcc{};
    double eAngleBlk = 0.0;
    for (std::size_t idx = beg; idx < end; ++idx)
    {
      const ClusterWorkspace::FastAngleTerm& term = cw.fastAngles[idx];
      const ClusterWorkspace::FastAngleCoeff& coeff = cw.fastAngleCoeffs[term.coeffType];
      const double jx = px[term.s1];
      const double jy = py[term.s1];
      const double jz = pz[term.s1];
      const std::uint32_t sh0 = term.shift0From1;
      const std::uint32_t sh2 = term.shift2From1;
      const double3 u((px[term.s0] - jx) + bshX[sh0], (py[term.s0] - jy) + bshY[sh0], (pz[term.s0] - jz) + bshZ[sh0]);
      const double3 v((px[term.s2] - jx) + bshX[sh2], (py[term.s2] - jy) + bshY[sh2], (pz[term.s2] - jz) + bshZ[sh2]);
      CosineDerivatives cd{};
      if (!cosineWithGradientsNoThrow(u, v, cd)) [[unlikely]]
      {
        this->evalErrorCode.store(2, std::memory_order_relaxed);
        return;
      }

      double dEdCos = 0.0;
      if (coeff.style == 1u)
      {
        if (computeEnergy)
        {
          eAngleBlk += coeff.c0 + cd.cosAngle * (coeff.c1 + coeff.c2 * cd.cosAngle);
        }
        dEdCos = coeff.c1 + coeff.d2 * cd.cosAngle;
      }
      else if (coeff.style == 2u)
      {
        const double theta = std::acos(cd.cosAngle);
        const double dTheta = theta - coeff.c1;
        if (computeEnergy)
        {
          eAngleBlk += coeff.c0 * dTheta * dTheta;
        }
        const double sinTheta = std::sqrt(std::max(0.0, 1.0 - cd.cosAngle * cd.cosAngle));
        if (sinTheta > 1.0e-12)
        {
          dEdCos = -(2.0 * coeff.c0 * dTheta) / sinTheta;
        }
        else if (cd.cosAngle < -0.5 && std::abs(coeff.c1 - std::numbers::pi) < 1.0e-12)
        {
          dEdCos = 2.0 * coeff.c0;
        }
        else if (cd.cosAngle > 0.5 && std::abs(coeff.c1) < 1.0e-12)
        {
          dEdCos = -2.0 * coeff.c0;
        }
        else
        {
          dEdCos = -(2.0 * coeff.c0 * dTheta) / 1.0e-12;
        }
      }
      else
      {
        const auto [tn, dtn] = chebyshevTnAndDerivativeFast(cd.cosAngle, coeff.periodicityN);
        if (computeEnergy)
        {
          eAngleBlk += coeff.c0 + coeff.c1 * tn;
        }
        dEdCos = coeff.c1 * dtn;
      }
      if (computeEnergy && ((idx - beg + 1uz) & 15uz) == 0uz)
      {
        eAngleAcc.add(eAngleBlk);
        eAngleBlk = 0.0;
      }
      if (computeVirial)
      {
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s1, term.s0, u, dEdCos * cd.gradU);
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s1, term.s2, v, dEdCos * cd.gradV);
      }
      else
      {
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s1, term.s0, dEdCos * cd.gradU);
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s1, term.s2, dEdCos * cd.gradV);
      }
    }
    if (computeEnergy)
    {
      if (eAngleBlk != 0.0) eAngleAcc.add(eAngleBlk);
      scratch.eangle += eAngleAcc.total();
    }
    return;
  }

  if (desc.kind == 2u)
  {
    ExactAccumulator eDihedAcc{};
    double eDihedBlk = 0.0;
    for (std::size_t idx = beg; idx < end; ++idx)
    {
      const ClusterWorkspace::FastDihedralTerm& term = cw.fastDihedrals[idx];
      const ClusterWorkspace::FastDihedralCoeff& coeff = cw.fastDihedralCoeffs[term.coeffType];
      const std::uint32_t sh01 = term.shift1From0;
      const std::uint32_t sh12 = term.shift2From1;
      const std::uint32_t sh23 = term.shift3From2;
      const double3 u((px[term.s1] - px[term.s0]) + bshX[sh01], (py[term.s1] - py[term.s0]) + bshY[sh01],
                      (pz[term.s1] - pz[term.s0]) + bshZ[sh01]);
      const double3 v((px[term.s2] - px[term.s1]) + bshX[sh12], (py[term.s2] - py[term.s1]) + bshY[sh12],
                      (pz[term.s2] - pz[term.s1]) + bshZ[sh12]);
      const double3 w((px[term.s3] - px[term.s2]) + bshX[sh23], (py[term.s3] - py[term.s2]) + bshY[sh23],
                      (pz[term.s3] - pz[term.s2]) + bshZ[sh23]);
      CosineDerivatives cd{};
      if (!cosineWithGradientsNoThrow(double3::cross(u, v), double3::cross(v, w), cd)) [[unlikely]]
      {
        this->evalErrorCode.store(2, std::memory_order_relaxed);
        return;
      }
      double factor = 0.0;
      if (coeff.style == 1u)
      {
        const double c = cd.cosAngle;
        if (computeEnergy)
        {
          eDihedBlk += coeff.p0 + c * (coeff.p1 + c * (coeff.p2 + c * (coeff.p3 + c * coeff.p4)));
        }
        factor = coeff.p1 + c * (2.0 * coeff.p2 + c * (3.0 * coeff.p3 + 4.0 * coeff.p4 * c));
      }
      else
      {
        const auto [tn, dtn] = chebyshevTnAndDerivativeFast(cd.cosAngle, coeff.periodicityN);
        if (computeEnergy)
        {
          eDihedBlk += coeff.p0 + coeff.p1 * tn;
        }
        factor = coeff.p1 * dtn;
      }
      if (computeEnergy && ((idx - beg + 1uz) & 15uz) == 0uz)
      {
        eDihedAcc.add(eDihedBlk);
        eDihedBlk = 0.0;
      }

      const double3 g1 = factor * cd.gradU;
      const double3 g2 = factor * cd.gradV;
      if (computeVirial)
      {
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s1, u, double3::cross(v, g1));
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s1, term.s2, v,
                                        double3::cross(g1, u) + double3::cross(w, g2));
        accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s2, term.s3, w, double3::cross(g2, v));
      }
      else
      {
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s1, double3::cross(v, g1));
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s1, term.s2, double3::cross(g1, u) + double3::cross(w, g2));
        accumulateSoAEdgeForce(bfx, bfy, bfz, term.s2, term.s3, double3::cross(g2, v));
      }
    }
    if (computeEnergy)
    {
      if (eDihedBlk != 0.0) eDihedAcc.add(eDihedBlk);
      scratch.edihed += eDihedAcc.total();
    }
    return;
  }

  if (desc.kind == 3u)
  {
    ExactAccumulator eImpAcc{};
    double eImpBlk = 0.0;
    for (std::size_t idx = beg; idx < end; ++idx)
    {
      const ClusterWorkspace::FastImproperGroup& grp = cw.fastImproperGroups[idx];
      const double cx = px[grp.sCenter];
      const double cy = py[grp.sCenter];
      const double cz = pz[grp.sCenter];

      double3 vec[3];
      double invLen[3];
      double3 hat[3];
      for (std::size_t m = 0; m < 3; ++m)
      {
        const std::uint32_t nb = grp.sNb[m];
        const std::uint32_t sh = grp.shiftNb[m];
        vec[m] = double3((px[nb] - cx) + bshX[sh], (py[nb] - cy) + bshY[sh], (pz[nb] - cz) + bshZ[sh]);
        const double lSq = vec[m].length_squared();
        if (!(lSq > 1.0e-20)) [[unlikely]]
        {
          this->evalErrorCode.store(2, std::memory_order_relaxed);
          return;
        }
        invLen[m] = 1.0 / std::sqrt(lSq);
        hat[m] = vec[m] * invLen[m];
      }

      double3 fEdge[3] = {double3(0.0, 0.0, 0.0), double3(0.0, 0.0, 0.0), double3(0.0, 0.0, 0.0)};
      for (std::size_t r = 0; r < 3; ++r)
      {
        const std::uint8_t i1 = grp.p1[r];
        const std::uint8_t i2 = grp.p2[r];
        const std::uint8_t i3 = grp.p3[r];
        const FLImproperCoeff& coeff = this->improperCoeffsFlat[grp.coeffType[r]];

        const double3 nVec = double3::cross(vec[i1], vec[i2]);
        const double nSq = nVec.length_squared();
        if (!(nSq > 1.0e-20)) [[unlikely]]
        {
          this->evalErrorCode.store(2, std::memory_order_relaxed);
          return;
        }
        const double invN = 1.0 / std::sqrt(nSq);
        const double3 nHat = nVec * invN;
        const double c = std::clamp(double3::dot(nHat, hat[i3]), -1.0, 1.0);
        const double3 gradN = (hat[i3] - c * nHat) * invN;
        const double3 gradW = (nHat - c * hat[i3]) * invLen[i3];

        const double sAbs = std::sqrt(std::max(0.0, 1.0 - c * c));
        if (coeff.style == FLImproperStyle::HarmonicAngle)
        {
          const double chi = std::asin(c);
          const double dChi = chi - coeff.c0;
          if (computeEnergy)
          {
            eImpBlk += coeff.kKcalMol * dChi * dChi;
          }
          const double g = (2.0 * coeff.kKcalMol * dChi) / std::max(sAbs, 1.0e-12);
          fEdge[i1] += g * double3::cross(vec[i2], gradN);
          fEdge[i2] += g * double3::cross(gradN, vec[i1]);
          fEdge[i3] += g * gradW;
        }
        else
        {
          const double signS = (double3::dot(vec[i3], hat[i1] + hat[i2]) > 0.0) ? -1.0 : 1.0;
          const double s = signS * sAbs;
          if (computeEnergy)
          {
            eImpBlk += coeff.kKcalMol * (coeff.c0 + coeff.c1 * s + coeff.c2 * (2.0 * s * s - 1.0));
          }
          if (sAbs > 1.0e-12)
          {
            const double g = -coeff.kKcalMol * (coeff.c1 + 4.0 * coeff.c2 * s) * (c / s);
            fEdge[i1] += g * double3::cross(vec[i2], gradN);
            fEdge[i2] += g * double3::cross(gradN, vec[i1]);
            fEdge[i3] += g * gradW;
          }
        }
      }

      if (computeEnergy && ((idx - beg + 1uz) & 7uz) == 0uz)
      {
        eImpAcc.add(eImpBlk);
        eImpBlk = 0.0;
      }

      if (computeVirial)
      {
        for (std::size_t m = 0; m < 3; ++m)
        {
          accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, grp.sCenter, grp.sNb[m], vec[m], fEdge[m]);
        }
      }
      else
      {
        for (std::size_t m = 0; m < 3; ++m)
        {
          accumulateSoAEdgeForce(bfx, bfy, bfz, grp.sCenter, grp.sNb[m], fEdge[m]);
        }
      }
    }
    if (computeEnergy)
    {
      if (eImpBlk != 0.0) eImpAcc.add(eImpBlk);
      scratch.eimp += eImpAcc.total();
    }
    return;
  }

  if (desc.kind == 4u)
  {
    ExactAccumulator eImpAcc{};
    double eImpBlk = 0.0;
    for (std::size_t idx = beg; idx < end; ++idx)
    {
      const ClusterWorkspace::FastFallbackImproper& term = cw.fastFallbackImpropers[idx];
      const FLImproperCoeff& coeff = this->improperCoeffsFlat[term.coeffType];
      const double cx = px[term.s0];
      const double cy = py[term.s0];
      const double cz = pz[term.s0];
      const double3 u((px[term.s1] - cx) + bshX[term.shift1], (py[term.s1] - cy) + bshY[term.shift1],
                      (pz[term.s1] - cz) + bshZ[term.shift1]);
      const double3 v((px[term.s2] - cx) + bshX[term.shift2], (py[term.s2] - cy) + bshY[term.shift2],
                      (pz[term.s2] - cz) + bshZ[term.shift2]);
      const double3 w((px[term.s3] - cx) + bshX[term.shift3], (py[term.s3] - cy) + bshY[term.shift3],
                      (pz[term.s3] - cz) + bshZ[term.shift3]);
      CosineDerivatives cd{};
      if (!cosineWithGradientsNoThrow(double3::cross(u, v), w, cd)) [[unlikely]]
      {
        this->evalErrorCode.store(2, std::memory_order_relaxed);
        return;
      }
      const double sAbs = std::sqrt(std::max(0.0, 1.0 - cd.cosAngle * cd.cosAngle));
      if (coeff.style == FLImproperStyle::HarmonicAngle)
      {
        const double chi = std::asin(cd.cosAngle);
        const double dChi = chi - coeff.c0;
        if (computeEnergy)
        {
          eImpBlk += coeff.kKcalMol * dChi * dChi;
        }
        const double g = (2.0 * coeff.kKcalMol * dChi) / std::max(sAbs, 1.0e-12);
        if (computeVirial)
        {
          accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s1, u,
                                          g * double3::cross(v, cd.gradU));
          accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s2, v,
                                          g * double3::cross(cd.gradU, u));
          accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s3, w, g * cd.gradV);
        }
        else
        {
          accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s1, g * double3::cross(v, cd.gradU));
          accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s2, g * double3::cross(cd.gradU, u));
          accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s3, g * cd.gradV);
        }
      }
      else
      {
        const double3 uHat = u / u.length();
        const double3 vHat = v / v.length();
        const double signS = (double3::dot(w, uHat + vHat) > 0.0) ? -1.0 : 1.0;
        const double s = signS * sAbs;
        if (computeEnergy)
        {
          eImpBlk += coeff.kKcalMol * (coeff.c0 + coeff.c1 * s + coeff.c2 * (2.0 * s * s - 1.0));
        }
        if (sAbs > 1.0e-12)
        {
          const double g = -coeff.kKcalMol * (coeff.c1 + 4.0 * coeff.c2 * s) * (cd.cosAngle / s);
          if (computeVirial)
          {
            accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s1, u,
                                            g * double3::cross(v, cd.gradU));
            accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s2, v,
                                            g * double3::cross(cd.gradU, u));
            accumulateSoAEdgeForceAndVirial(bfx, bfy, bfz, scratch.virial, term.s0, term.s3, w, g * cd.gradV);
          }
          else
          {
            accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s1, g * double3::cross(v, cd.gradU));
            accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s2, g * double3::cross(cd.gradU, u));
            accumulateSoAEdgeForce(bfx, bfy, bfz, term.s0, term.s3, g * cd.gradV);
          }
        }
      }
    }
    if (computeEnergy)
    {
      if (eImpBlk != 0.0) eImpAcc.add(eImpBlk);
      scratch.eimp += eImpAcc.total();
    }
    return;
  }

  // desc.kind == 5u: scaled 1-2 / 1-3 / 1-4 LJ & intramolecular Coulomb exclusion/scaling pairs
  const std::size_t stride = this->maxAtomType + 1uz;
  const std::uint16_t* __restrict types = this->typeBySlot.data();
  const double* __restrict qSlot = this->chargeBySlot.data();
  const double ljRcSq = cw.ljRcSq;
  const double coulRcSq = cw.coulRcSq;
  const bool activeCoul = this->hasActiveCoulomb;
  const bool isCutCoul = (cw.coulStyle == FLCoulombStyle::Cut);

  ExactAccumulator eVdwAcc{};
  ExactAccumulator eCoulAcc{};
  double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

  for (std::size_t idx = beg; idx < end; ++idx)
  {
    const ClusterWorkspace::FastSpecialPairTerm& sp = cw.fastSpecialPairs[idx];
    const double dx = (px[sp.s1] - px[sp.s0]) + bshX[sp.shift1From0];
    const double dy = (py[sp.s1] - py[sp.s0]) + bshY[sp.shift1From0];
    const double dz = (pz[sp.s1] - pz[sp.s0]) + bshZ[sp.shift1From0];
    const double rSq = dx * dx + dy * dy + dz * dz;
    if (!(rSq > 1.0e-16)) [[unlikely]]
    {
      this->evalErrorCode.store(3, std::memory_order_relaxed);
      return;
    }
    const double r2inv = 1.0 / rSq;
    double fpair = 0.0;

    if (sp.scaleLJ != 0.0 && rSq < ljRcSq)
    {
      const FLLJPairPrecomp& p = this->ljPrecompTable[static_cast<std::size_t>(types[sp.s0]) * stride +
                                                      static_cast<std::size_t>(types[sp.s1])];
      if (p.lj3 != 0.0)
      {
        const double r6inv = r2inv * r2inv * r2inv;
        if (computeEnergy)
        {
          eVdwAcc.add(sp.scaleLJ * (r6inv * (p.lj3 * r6inv - p.lj4) - p.offset));
        }
        fpair += sp.scaleLJ * r2inv * r6inv * (p.lj1 * r6inv - p.lj2);
      }
    }

    if (activeCoul && rSq < coulRcSq)
    {
      const double qq = qSlot[sp.s0] * qSlot[sp.s1];
      if (qq != 0.0)
      {
        const double r = std::sqrt(rSq);
        const double rinv = 1.0 / r;
        const double cqq = cw.qqrd2eEff * qq;
        if (isCutCoul)
        {
          if (sp.scaleCoul != 0.0)
          {
            if (computeEnergy) eCoulAcc.add(sp.scaleCoul * cqq * (rinv - cw.coulShiftB));
            fpair += sp.scaleCoul * cqq * rinv * r2inv;
          }
        }
        else
        {
          const double ar = cw.coulAlpha * r;
          const double erfcVal = std::erfc(ar);
          const double expVal = std::exp(-ar * ar);
          const double exclOneMinusW = 1.0 - sp.scaleCoul;
          if (computeEnergy)
          {
            eCoulAcc.add(cqq * ((erfcVal - exclOneMinusW) * rinv - cw.coulShiftB + cw.coulShiftA * r));
          }
          const double fScalar =
              cqq * ((erfcVal - exclOneMinusW) * r2inv + cw.twoAlphaInvSqrtPi * expVal * rinv - cw.coulShiftA);
          fpair += fScalar * rinv;
        }
      }
    }

    if (fpair != 0.0)
    {
      const double gx = fpair * dx;
      const double gy = fpair * dy;
      const double gz = fpair * dz;
      bfx[sp.s0] -= gx;
      bfy[sp.s0] -= gy;
      bfz[sp.s0] -= gz;
      bfx[sp.s1] += gx;
      bfy[sp.s1] += gy;
      bfz[sp.s1] += gz;
      if (computeVirial)
      {
        vxx += dx * gx;
        vyy += dy * gy;
        vzz += dz * gz;
        vxy += dx * gy;
        vxz += dx * gz;
        vyz += dy * gz;
      }
    }
  }
  if (computeVirial)
  {
    scratch.virial.m11 += vxx;
    scratch.virial.m22 += vyy;
    scratch.virial.m33 += vzz;
    scratch.virial.m12 += vxy;
    scratch.virial.m21 += vxy;
    scratch.virial.m13 += vxz;
    scratch.virial.m31 += vxz;
    scratch.virial.m23 += vyz;
    scratch.virial.m32 += vyz;
  }
  if (computeEnergy)
  {
    scratch.evdwl += eVdwAcc.total();
    scratch.ecoul += eCoulAcc.total();
  }
}

void FLForceFieldEvaluator::executeFallbackNonbondedRange(std::size_t atomBegin, std::size_t atomEnd, std::size_t tid,
                                                          bool computeVirial, bool computeEnergy)
{
  ThreadScratch& scratch = this->threadScratch[tid];
  double* __restrict fx = scratch.fx.data();
  double* __restrict fy = scratch.fy.data();
  double* __restrict fz = scratch.fz.data();

  const double* __restrict px = this->evalRx.data();
  const double* __restrict py = this->evalRy.data();
  const double* __restrict pz = this->evalRz.data();
  const std::size_t stride = this->maxAtomType + 1uz;
  const std::uint16_t* __restrict types = this->typeBySlot.data();
  const std::uint32_t* __restrict cOffsets = this->centralRowOffsets.data();
  const std::uint32_t* __restrict cTargets = this->centralTargets.data();
  const std::uint32_t* __restrict sOffsets = this->shiftedRowOffsets.data();
  const FLShiftedNeighbor* __restrict sTargets = this->shiftedTargets.data();
  const double* __restrict shX = this->evalShiftX.data();
  const double* __restrict shY = this->evalShiftY.data();
  const double* __restrict shZ = this->evalShiftZ.data();
  const double* __restrict qSlot = this->chargeBySlot.data();
  const ClusterWorkspace& cw = *this->clusterWorkspace;
  const double ljRcSq = cw.ljRcSq;
  const double coulRcSq = cw.coulRcSq;
  const double maxPairRcSq = this->hasActiveCoulomb ? std::max(ljRcSq, coulRcSq) : ljRcSq;
  const bool activeCoul = this->hasActiveCoulomb;
  const bool isCutCoul = (cw.coulStyle == FLCoulombStyle::Cut);

  ExactAccumulator eVdwAcc{};
  ExactAccumulator eCoulAcc{};
  double vxx = 0.0;
  double vyy = 0.0;
  double vzz = 0.0;
  double vxy = 0.0;
  double vxz = 0.0;
  double vyz = 0.0;

  for (std::size_t slotI = atomBegin; slotI < atomEnd; ++slotI)
  {
    const double xi = px[slotI];
    const double yi = py[slotI];
    const double zi = pz[slotI];
    const double qi = qSlot[slotI];
    const FLLJPairPrecomp* __restrict rowLJ = &this->ljPrecompTable[static_cast<std::size_t>(types[slotI]) * stride];
    double fxi = 0.0;
    double fyi = 0.0;
    double fzi = 0.0;
    double eVdwAtomC = 0.0;
    double eCoulAtomC = 0.0;

    for (std::uint32_t idx = cOffsets[slotI]; idx < cOffsets[slotI + 1uz]; ++idx)
    {
      const std::uint32_t slotJ = cTargets[idx];
      const double dx = px[slotJ] - xi;
      const double dy = py[slotJ] - yi;
      const double dz = pz[slotJ] - zi;
      const double rSq = dx * dx + dy * dy + dz * dz;
      if (rSq < maxPairRcSq)
      {
        if (!(rSq > 1.0e-16)) [[unlikely]]
        {
          this->evalErrorCode.store(3, std::memory_order_relaxed);
          return;
        }
        const double r2inv = 1.0 / rSq;
        double fpair = 0.0;
        if (rSq < ljRcSq)
        {
          const FLLJPairPrecomp& p = rowLJ[types[slotJ]];
          if (p.lj3 != 0.0)
          {
            const double r6inv = r2inv * r2inv * r2inv;
            if (computeEnergy) eVdwAtomC += r6inv * (p.lj3 * r6inv - p.lj4) - p.offset;
            fpair += r2inv * r6inv * (p.lj1 * r6inv - p.lj2);
          }
        }
        if (activeCoul && rSq < coulRcSq)
        {
          const double qq = qi * qSlot[slotJ];
          if (qq != 0.0)
          {
            const double r = std::sqrt(rSq);
            const double rinv = 1.0 / r;
            const double cqq = cw.qqrd2eEff * qq;
            if (isCutCoul)
            {
              if (computeEnergy) eCoulAtomC += cqq * (rinv - cw.coulShiftB);
              fpair += cqq * rinv * r2inv;
            }
            else
            {
              const double ar = cw.coulAlpha * r;
              const double erfcVal = std::erfc(ar);
              const double expVal = std::exp(-ar * ar);
              if (computeEnergy) eCoulAtomC += cqq * (erfcVal * rinv - cw.coulShiftB + cw.coulShiftA * r);
              fpair += cqq * (erfcVal * r2inv + cw.twoAlphaInvSqrtPi * expVal * rinv - cw.coulShiftA) * rinv;
            }
          }
        }
        if (fpair != 0.0)
        {
          const double gx = fpair * dx;
          const double gy = fpair * dy;
          const double gz = fpair * dz;
          fxi -= gx;
          fyi -= gy;
          fzi -= gz;
          fx[slotJ] += gx;
          fy[slotJ] += gy;
          fz[slotJ] += gz;
          if (computeVirial)
          {
            vxx += dx * gx;
            vyy += dy * gy;
            vzz += dz * gz;
            vxy += dx * gy;
            vxz += dx * gz;
            vyz += dy * gz;
          }
        }
      }
    }
    if (computeEnergy)
    {
      if (eVdwAtomC != 0.0) eVdwAcc.add(eVdwAtomC);
      if (eCoulAtomC != 0.0) eCoulAcc.add(eCoulAtomC);
    }

    double eVdwAtomS = 0.0;
    double eCoulAtomS = 0.0;
    for (std::uint32_t idx = sOffsets[slotI]; idx < sOffsets[slotI + 1uz]; ++idx)
    {
      const FLShiftedNeighbor nb = sTargets[idx];
      const std::uint32_t slotJ = nb.slotJ;
      const std::uint32_t sIdx = nb.shiftIdx;
      const double dx = (px[slotJ] + shX[sIdx]) - xi;
      const double dy = (py[slotJ] + shY[sIdx]) - yi;
      const double dz = (pz[slotJ] + shZ[sIdx]) - zi;
      const double rSq = dx * dx + dy * dy + dz * dz;
      if (rSq < maxPairRcSq)
      {
        if (!(rSq > 1.0e-16)) [[unlikely]]
        {
          this->evalErrorCode.store(3, std::memory_order_relaxed);
          return;
        }
        const double r2inv = 1.0 / rSq;
        double fpair = 0.0;
        if (rSq < ljRcSq)
        {
          const FLLJPairPrecomp& p = rowLJ[types[slotJ]];
          if (p.lj3 != 0.0)
          {
            const double r6inv = r2inv * r2inv * r2inv;
            if (computeEnergy) eVdwAtomS += r6inv * (p.lj3 * r6inv - p.lj4) - p.offset;
            fpair += r2inv * r6inv * (p.lj1 * r6inv - p.lj2);
          }
        }
        if (activeCoul && rSq < coulRcSq)
        {
          const double qq = qi * qSlot[slotJ];
          if (qq != 0.0)
          {
            const double r = std::sqrt(rSq);
            const double rinv = 1.0 / r;
            const double cqq = cw.qqrd2eEff * qq;
            if (isCutCoul)
            {
              if (computeEnergy) eCoulAtomS += cqq * (rinv - cw.coulShiftB);
              fpair += cqq * rinv * r2inv;
            }
            else
            {
              const double ar = cw.coulAlpha * r;
              const double erfcVal = std::erfc(ar);
              const double expVal = std::exp(-ar * ar);
              if (computeEnergy) eCoulAtomS += cqq * (erfcVal * rinv - cw.coulShiftB + cw.coulShiftA * r);
              fpair += cqq * (erfcVal * r2inv + cw.twoAlphaInvSqrtPi * expVal * rinv - cw.coulShiftA) * rinv;
            }
          }
        }
        if (fpair != 0.0)
        {
          const double gx = fpair * dx;
          const double gy = fpair * dy;
          const double gz = fpair * dz;
          fxi -= gx;
          fyi -= gy;
          fzi -= gz;
          fx[slotJ] += gx;
          fy[slotJ] += gy;
          fz[slotJ] += gz;
          if (computeVirial)
          {
            vxx += dx * gx;
            vyy += dy * gy;
            vzz += dz * gz;
            vxy += dx * gy;
            vxz += dx * gz;
            vyz += dy * gz;
          }
        }
      }
    }
    if (computeEnergy)
    {
      if (eVdwAtomS != 0.0) eVdwAcc.add(eVdwAtomS);
      if (eCoulAtomS != 0.0) eCoulAcc.add(eCoulAtomS);
    }

    fx[slotI] += fxi;
    fy[slotI] += fyi;
    fz[slotI] += fzi;
  }
  if (computeVirial)
  {
    scratch.virial.m11 += vxx;
    scratch.virial.m22 += vyy;
    scratch.virial.m33 += vzz;
    scratch.virial.m12 += vxy;
    scratch.virial.m21 += vxy;
    scratch.virial.m13 += vxz;
    scratch.virial.m31 += vxz;
    scratch.virial.m23 += vyz;
    scratch.virial.m32 += vyz;
  }
  if (computeEnergy)
  {
    scratch.evdwl += eVdwAcc.total();
    scratch.ecoul += eCoulAcc.total();
  }
}

void FLForceFieldEvaluator::executeWorkerEvaluate(std::size_t tid)
{
  WorkerPool& pool = *this->workerPool;
  ThreadScratch& scratch = this->threadScratch[tid];
  ClusterWorkspace& cw = *this->clusterWorkspace;
  auto& td = cw.threadData[tid];

  // Phase 1: Zero thread-private bonded buffers, unwrap coordinates (if needed), and check neighbor skin in parallel
  std::memset(td.bondedFx.data(), 0, this->atomCount * sizeof(double));
  std::memset(td.bondedFy.data(), 0, this->atomCount * sizeof(double));
  std::memset(td.bondedFz.data(), 0, this->atomCount * sizeof(double));
  scratch.ebond = 0.0;
  scratch.eangle = 0.0;
  scratch.edihed = 0.0;
  scratch.eimp = 0.0;
  scratch.evdwl = 0.0;
  scratch.ecoul = 0.0;
  scratch.virial = double3x3{};

  if (pool.needUnwrapFlag || pool.needSkinCheckFlag)
  {
    constexpr std::size_t kPrepGrain = 256uz;
    const std::size_t nPrepChunks = (this->atomCount + kPrepGrain - 1uz) / kPrepGrain;
    double* __restrict rx = this->evalRx.data();
    double* __restrict ry = this->evalRy.data();
    double* __restrict rz = this->evalRz.data();
    const double* __restrict bx = this->buildRx.data();
    const double* __restrict by = this->buildRy.data();
    const double* __restrict bz = this->buildRz.data();

    for (;;)
    {
      const std::size_t c = pool.nextPrepChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (c >= nPrepChunks) break;
      const std::size_t beg = c * kPrepGrain;
      const std::size_t end = std::min(this->atomCount, beg + kPrepGrain);
      if (pool.needUnwrapFlag)
      {
        const FLCell cell = pool.evalStatePtr->cell;
        const FLAtomRecord* __restrict atoms = pool.evalStatePtr->atoms.data();
        for (std::size_t s = beg; s < end; ++s)
        {
          const double3 ru = cell.unwrapPosition(atoms[s].position, atoms[s].image);
          rx[s] = ru.x;
          ry[s] = ru.y;
          rz[s] = ru.z;
        }
      }
      if (pool.needSkinCheckFlag && pool.anyRebuildNeeded.load(std::memory_order_relaxed) == 0u)
      {
        bool hit = false;
#if RASPA_FL_X86_AVX2_DISPATCH
        if (cw.hasAvx2)
        {
          hit = skinExceededRangeAvx2(rx, ry, rz, bx, by, bz, beg, end, pool.maxAllowedDispSq, pool.strictZeroSkinFlag);
        }
        else
#endif
        {
          const double thresh = pool.strictZeroSkinFlag ? 0.0 : pool.maxAllowedDispSq;
          for (std::size_t s = beg; s < end; ++s)
          {
            const double dx = rx[s] - bx[s];
            const double dy = ry[s] - by[s];
            const double dz = rz[s] - bz[s];
            if (!(dx * dx + dy * dy + dz * dz <= thresh))
            {
              hit = true;
              break;
            }
          }
        }
        if (hit)
        {
          pool.anyRebuildNeeded.store(1u, std::memory_order_relaxed);
        }
      }
    }
  }

  pool.barrier1.arrive_and_wait();
  if (pool.anyRebuildNeeded.load(std::memory_order_relaxed) != 0u)
  {
    pool.finishBarrier.arrive_and_wait();
    return;
  }

  // Phase 2: Zero thread-private nonbonded buffers, gather primary & ghost local coordinates, and check prune skin
  if (cw.clusterActive)
  {
    std::memset(td.clusterJFx.data(), 0, cw.jClusters * sizeof(AlignedDouble4));
    std::memset(td.clusterJFy.data(), 0, cw.jClusters * sizeof(AlignedDouble4));
    std::memset(td.clusterJFz.data(), 0, cw.jClusters * sizeof(AlignedDouble4));

    constexpr std::size_t kLocClusterGrain = 64uz;
    const std::size_t nLocChunks = (cw.jClusters + kLocClusterGrain - 1uz) / kLocClusterGrain;
    const bool checkPrune = (cw.pruneSkinA > 0.0) && cw.prunedValid && (cw.pruneLocalX.size() == cw.jClusters);
    const double maxPruneDisp = 0.5 * (0.95 * cw.pruneSkinA);
    const double maxPruneDispSq = maxPruneDisp * maxPruneDisp;

    const double* __restrict rx = this->evalRx.data();
    const double* __restrict ry = this->evalRy.data();
    const double* __restrict rz = this->evalRz.data();
    const double* __restrict shX = this->evalShiftX.data();
    const double* __restrict shY = this->evalShiftY.data();
    const double* __restrict shZ = this->evalShiftZ.data();

    for (;;)
    {
      const std::size_t chunk = pool.nextLocalChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (chunk >= nLocChunks) break;
      const std::size_t cBeg = chunk * kLocClusterGrain;
      const std::size_t cEnd = std::min(cw.jClusters, cBeg + kLocClusterGrain);

      for (std::size_t c = cBeg; c < cEnd; ++c)
      {
        if (c < cw.iClusters)
        {
          const std::size_t kBase = c * 4uz;
          for (std::size_t lane = 0; lane < 4; ++lane)
          {
            const std::size_t k = kBase + lane;
            if (k < this->atomCount) [[likely]]
            {
              const std::uint32_t s = cw.iLocalToSlot[k];
              cw.localX[c].v[lane] = rx[s];
              cw.localY[c].v[lane] = ry[s];
              cw.localZ[c].v[lane] = rz[s];
            }
            else
            {
              cw.localX[c].v[lane] = 0.0;
              cw.localY[c].v[lane] = 0.0;
              cw.localZ[c].v[lane] = 0.0;
            }
          }
        }
        else
        {
          const std::size_t gBase = (c - cw.iClusters) * 4uz;
          for (std::size_t lane = 0; lane < 4; ++lane)
          {
            const std::size_t gs = gBase + lane;
            if (gs < cw.nGhosts) [[likely]]
            {
              const std::uint32_t s = cw.ghostSlot[gs];
              const std::uint32_t sIdx = cw.ghostShiftIdx[gs];
              cw.localX[c].v[lane] = rx[s] + shX[sIdx];
              cw.localY[c].v[lane] = ry[s] + shY[sIdx];
              cw.localZ[c].v[lane] = rz[s] + shZ[sIdx];
            }
            else
            {
              cw.localX[c].v[lane] = 0.0;
              cw.localY[c].v[lane] = 0.0;
              cw.localZ[c].v[lane] = 0.0;
            }
          }
        }
      }

      if (checkPrune && pool.anyPruneNeeded.load(std::memory_order_relaxed) == 0u)
      {
        bool pHit = false;
#if RASPA_FL_X86_AVX2_DISPATCH
        if (cw.hasAvx2)
        {
          pHit = checkPruneDispClustersAvx2(cw.localX.data(), cw.localY.data(), cw.localZ.data(), cw.pruneLocalX.data(),
                                            cw.pruneLocalY.data(), cw.pruneLocalZ.data(), cBeg, cEnd, maxPruneDispSq);
        }
        else
#endif
        {
          for (std::size_t c = cBeg; c < cEnd && !pHit; ++c)
          {
            for (std::size_t lane = 0; lane < 4; ++lane)
            {
              const double dx = cw.localX[c].v[lane] - cw.pruneLocalX[c].v[lane];
              const double dy = cw.localY[c].v[lane] - cw.pruneLocalY[c].v[lane];
              const double dz = cw.localZ[c].v[lane] - cw.pruneLocalZ[c].v[lane];
              if (!(dx * dx + dy * dy + dz * dz <= maxPruneDispSq))
              {
                pHit = true;
                break;
              }
            }
          }
        }
        if (pHit)
        {
          pool.anyPruneNeeded.store(1u, std::memory_order_relaxed);
        }
      }
    }
  }
  else
  {
    std::memset(scratch.fx.data(), 0, this->atomCount * sizeof(double));
    std::memset(scratch.fy.data(), 0, this->atomCount * sizeof(double));
    std::memset(scratch.fz.data(), 0, this->atomCount * sizeof(double));
  }

  pool.barrier2.arrive_and_wait();

  // Phase 3: LPT dynamic work stealing — coarse 4x4 cluster micro-tiles first (fusing L1d prune + eval), fine bonded
  // tasks second to absorb heterogeneous P-core / E-core tail imbalance down to < 2.5 us
  const bool computeVirial = pool.computeVirialFlag;
  const bool computeEnergy = pool.computeEnergyFlag;
  const bool doPrune =
      cw.clusterActive && (cw.pruneSkinA > 0.0) && (pool.anyPruneNeeded.load(std::memory_order_relaxed) != 0u);

  if (doPrune)
  {
    constexpr std::size_t kSnapGrain = 64uz;
    const std::size_t nSnapChunks = (cw.jClusters + kSnapGrain - 1uz) / kSnapGrain;
    for (;;)
    {
      const std::size_t sc = pool.nextPruneSnapChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (sc >= nSnapChunks) break;
      const std::size_t cBeg = sc * kSnapGrain;
      const std::size_t count = std::min(cw.jClusters, cBeg + kSnapGrain) - cBeg;
      std::memcpy(cw.pruneLocalX.data() + cBeg, cw.localX.data() + cBeg, count * sizeof(AlignedDouble4));
      std::memcpy(cw.pruneLocalY.data() + cBeg, cw.localY.data() + cBeg, count * sizeof(AlignedDouble4));
      std::memcpy(cw.pruneLocalZ.data() + cBeg, cw.localZ.data() + cBeg, count * sizeof(AlignedDouble4));
    }
  }

  if (cw.clusterActive)
  {
    const double rcSq = this->ljCutoffA * this->ljCutoffA;
    const bool usePruned = (cw.pruneSkinA > 0.0) && (doPrune || cw.prunedValid);
    const std::size_t nTiles = cw.clusterTiles.size();
    ExactAccumulator evdwAcc{};
    ExactAccumulator ecoulAcc{};

    for (;;)
    {
      const std::size_t cm = pool.nextClusterTile.fetch_add(1uz, std::memory_order_relaxed);
      if (cm >= nTiles) break;
      if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
      auto& tile = cw.clusterTiles[cm];
      if (doPrune)
      {
#if RASPA_FL_X86_AVX2_DISPATCH
        if (cw.hasAvx2)
          pruneClusterTileAvx2(cw, tile);
        else
#endif
          pruneClusterTilePortable(cw, tile);
      }
      if (!this->hasActiveCoulomb)
      {
        double eTile = 0.0;
#if RASPA_FL_X86_AVX2_DISPATCH
        if (cw.hasAvx2)
        {
          eTile = computeEnergy ? evalClusterTileAvx2<true>(cw, tile, td, usePruned, rcSq, this->evalErrorCode)
                                : evalClusterTileAvx2<false>(cw, tile, td, usePruned, rcSq, this->evalErrorCode);
        }
        else
#endif
        {
          eTile = computeEnergy ? evalClusterTilePortable<true>(cw, tile, td, usePruned, rcSq, this->evalErrorCode)
                                : evalClusterTilePortable<false>(cw, tile, td, usePruned, rcSq, this->evalErrorCode);
        }
        if (computeEnergy && eTile != 0.0) evdwAcc.add(eTile);
      }
      else
      {
        const auto [eVdwTile, eCoulTile] =
            computeEnergy ? evalClusterTileLjCoulombPortable<true>(cw, tile, td, usePruned, this->evalErrorCode)
                          : evalClusterTileLjCoulombPortable<false>(cw, tile, td, usePruned, this->evalErrorCode);
        if (computeEnergy)
        {
          if (eVdwTile != 0.0) evdwAcc.add(eVdwTile);
          if (eCoulTile != 0.0) ecoulAcc.add(eCoulTile);
        }
      }
    }
    if (computeEnergy)
    {
      scratch.evdwl += evdwAcc.total();
      scratch.ecoul += ecoulAcc.total();
    }
  }
  else
  {
    constexpr std::size_t kFbGrain = 32uz;
    const std::size_t nFbChunks = (this->atomCount + kFbGrain - 1uz) / kFbGrain;
    for (;;)
    {
      const std::size_t fc = pool.nextClusterTile.fetch_add(1uz, std::memory_order_relaxed);
      if (fc >= nFbChunks) break;
      if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
      const std::size_t aBeg = fc * kFbGrain;
      const std::size_t aEnd = std::min(this->atomCount, aBeg + kFbGrain);
      this->executeFallbackNonbondedRange(aBeg, aEnd, tid, computeVirial, computeEnergy);
    }
  }

  const std::size_t nBondedTasks = cw.bondedTasks.size();
  for (;;)
  {
    const std::size_t bt = pool.nextBondedTask.fetch_add(1uz, std::memory_order_relaxed);
    if (bt >= nBondedTasks) break;
    if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
    this->executeBondedTask(bt, tid, computeVirial, computeEnergy);
  }

  pool.midBarrier.arrive_and_wait();
  if (this->evalErrorCode.load(std::memory_order_relaxed) != 0)
  {
    pool.finishBarrier.arrive_and_wait();
    return;
  }

  // Phase 4a: Sequential AVX2 reduction of thread-local clusterJFx/Y/Z into threadData[0] + optional O(N_local) virial
  if (cw.clusterActive)
  {
    constexpr std::size_t kRedGrain = 64uz;
    const std::size_t nRedChunks = (cw.jClusters + kRedGrain - 1uz) / kRedGrain;
    auto& td0 = cw.threadData[0];
    const double3 virOrigin = computeVirial ? this->activeEvalCell.toCartesian(double3(0.5, 0.5, 0.5)) : double3{};
    double s11 = 0.0, s12 = 0.0, s13 = 0.0;
    double s21 = 0.0, s22 = 0.0, s23 = 0.0;
    double s31 = 0.0, s32 = 0.0, s33 = 0.0;

    for (;;)
    {
      const std::size_t rc = pool.nextReduceJChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (rc >= nRedChunks) break;
      const std::size_t cBeg = rc * kRedGrain;
      const std::size_t cEnd = std::min(cw.jClusters, cBeg + kRedGrain);
      const std::size_t count = cEnd - cBeg;

      for (std::size_t t = 1; t < this->threadCount; ++t)
      {
        const auto& tdt = cw.threadData[t];
#if RASPA_FL_X86_AVX2_DISPATCH
        if (cw.hasAvx2)
        {
          addAlignedDouble4RangeAvx2(td0.clusterJFx.data() + cBeg, tdt.clusterJFx.data() + cBeg, count);
          addAlignedDouble4RangeAvx2(td0.clusterJFy.data() + cBeg, tdt.clusterJFy.data() + cBeg, count);
          addAlignedDouble4RangeAvx2(td0.clusterJFz.data() + cBeg, tdt.clusterJFz.data() + cBeg, count);
        }
        else
#endif
        {
          for (std::size_t c = cBeg; c < cEnd; ++c)
          {
            for (std::size_t l = 0; l < 4; ++l)
            {
              td0.clusterJFx[c].v[l] += tdt.clusterJFx[c].v[l];
              td0.clusterJFy[c].v[l] += tdt.clusterJFy[c].v[l];
              td0.clusterJFz[c].v[l] += tdt.clusterJFz[c].v[l];
            }
          }
        }
      }

      if (computeVirial)
      {
        for (std::size_t c = cBeg; c < cEnd; ++c)
        {
          const bool hasI = (c < cw.iClusters);
          for (std::size_t l = 0; l < 4; ++l)
          {
            const double rx = cw.localX[c].v[l] - virOrigin.x;
            const double ry = cw.localY[c].v[l] - virOrigin.y;
            const double rz = cw.localZ[c].v[l] - virOrigin.z;
            const double fxVal = td0.clusterJFx[c].v[l] + (hasI ? cw.clusterIFx[c].v[l] : 0.0);
            const double fyVal = td0.clusterJFy[c].v[l] + (hasI ? cw.clusterIFy[c].v[l] : 0.0);
            const double fzVal = td0.clusterJFz[c].v[l] + (hasI ? cw.clusterIFz[c].v[l] : 0.0);
            s11 += rx * fxVal;
            s12 += rx * fyVal;
            s13 += rx * fzVal;
            s21 += ry * fxVal;
            s22 += ry * fyVal;
            s23 += ry * fzVal;
            s31 += rz * fxVal;
            s32 += rz * fyVal;
            s33 += rz * fzVal;
          }
        }
      }
    }

    if (computeVirial)
    {
      scratch.virial.m11 += s11;
      scratch.virial.m12 += s12;
      scratch.virial.m13 += s13;
      scratch.virial.m21 += s21;
      scratch.virial.m22 += s22;
      scratch.virial.m23 += s23;
      scratch.virial.m31 += s31;
      scratch.virial.m32 += s32;
      scratch.virial.m33 += s33;
    }

    pool.reduceBarrier.arrive_and_wait();
  }

  // Phase 4b: Dynamic final per-slot force gather
  constexpr std::size_t kGatherGrain = 256uz;
  const std::size_t nGatherChunks = (this->atomCount + kGatherGrain - 1uz) / kGatherGrain;
  double3* __restrict dst = this->activeOutForces->data();

  if (cw.clusterActive)
  {
    const auto& td0 = cw.threadData[0];
    const AlignedDouble4* __restrict iFx = cw.clusterIFx.data();
    const AlignedDouble4* __restrict iFy = cw.clusterIFy.data();
    const AlignedDouble4* __restrict iFz = cw.clusterIFz.data();
    const AlignedDouble4* __restrict jFx = td0.clusterJFx.data();
    const AlignedDouble4* __restrict jFy = td0.clusterJFy.data();
    const AlignedDouble4* __restrict jFz = td0.clusterJFz.data();
    const std::uint32_t* __restrict sToILoc = cw.slotToILocal.data();
    const std::uint32_t* __restrict gOff = cw.ghostsOfSlotOffsets.data();
    const std::uint32_t* __restrict gJLoc = cw.ghostsOfSlotJLoc.data();

    for (;;)
    {
      const std::size_t gc = pool.nextGatherChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (gc >= nGatherChunks) break;
      const std::size_t sBeg = gc * kGatherGrain;
      const std::size_t sEnd = std::min(this->atomCount, sBeg + kGatherGrain);

      for (std::size_t s = sBeg; s < sEnd; ++s)
      {
        const std::uint32_t iLoc = sToILoc[s];
        const std::uint32_t ic = iLoc >> 2u;
        const std::uint32_t lane = iLoc & 3u;
        double sumX = iFx[ic].v[lane] + jFx[ic].v[lane];
        double sumY = iFy[ic].v[lane] + jFy[ic].v[lane];
        double sumZ = iFz[ic].v[lane] + jFz[ic].v[lane];

        for (std::size_t t = 0; t < this->threadCount; ++t)
        {
          const auto& tdb = cw.threadData[t];
          sumX += tdb.bondedFx[s];
          sumY += tdb.bondedFy[s];
          sumZ += tdb.bondedFz[s];
        }
        for (std::uint32_t g = gOff[s]; g < gOff[s + 1uz]; ++g)
        {
          const std::uint32_t jLoc = gJLoc[g];
          sumX += jFx[jLoc >> 2u].v[jLoc & 3u];
          sumY += jFy[jLoc >> 2u].v[jLoc & 3u];
          sumZ += jFz[jLoc >> 2u].v[jLoc & 3u];
        }
        dst[s] = double3(sumX, sumY, sumZ);
      }
    }
  }
  else
  {
    for (;;)
    {
      const std::size_t gc = pool.nextGatherChunk.fetch_add(1uz, std::memory_order_relaxed);
      if (gc >= nGatherChunks) break;
      const std::size_t sBeg = gc * kGatherGrain;
      const std::size_t sEnd = std::min(this->atomCount, sBeg + kGatherGrain);
      for (std::size_t s = sBeg; s < sEnd; ++s)
      {
        double sumX = 0.0;
        double sumY = 0.0;
        double sumZ = 0.0;
        for (std::size_t t = 0; t < this->threadCount; ++t)
        {
          const auto& tdb = cw.threadData[t];
          const auto& ts = this->threadScratch[t];
          sumX += tdb.bondedFx[s] + ts.fx[s];
          sumY += tdb.bondedFy[s] + ts.fy[s];
          sumZ += tdb.bondedFz[s] + ts.fz[s];
        }
        dst[s] = double3(sumX, sumY, sumZ);
      }
    }
  }

  pool.finishBarrier.arrive_and_wait();
}

void FLForceFieldEvaluator::evaluateCore(const FLState* stateOpt, const FLCell& cell, FLEvaluationResult& out,
                                         bool computeVirial, bool computeEnergy)
{
  ClusterWorkspace& cw = *this->clusterWorkspace;

  auto refreshShiftTables = [&]()
  {
    const std::size_t nShifts = this->uniqueShifts.size();
    this->evalShiftX.resize(nShifts);
    this->evalShiftY.resize(nShifts);
    this->evalShiftZ.resize(nShifts);
    for (std::size_t k = 0; k < nShifts; ++k)
    {
      const double3 sv = cell.rowMultiplyInt(this->uniqueShifts[k]);
      this->evalShiftX[k] = sv.x;
      this->evalShiftY[k] = sv.y;
      this->evalShiftZ[k] = sv.z;
    }

    const std::size_t nBondedShifts = cw.uniqueBondedShifts.size();
    cw.bondedShiftX.resize(nBondedShifts);
    cw.bondedShiftY.resize(nBondedShifts);
    cw.bondedShiftZ.resize(nBondedShifts);
    cw.bondedShiftX[0] = 0.0;
    cw.bondedShiftY[0] = 0.0;
    cw.bondedShiftZ[0] = 0.0;
    for (std::size_t k = 1; k < nBondedShifts; ++k)
    {
      const double3 sv = cell.rowMultiplyInt(cw.uniqueBondedShifts[k]);
      cw.bondedShiftX[k] = sv.x;
      cw.bondedShiftY[k] = sv.y;
      cw.bondedShiftZ[k] = sv.z;
    }
  };

  out.energy = FLEnergyComponents{};
  out.virialKcalMol = double3x3{};
  out.pressureAtm.fill(0.0);
  out.scalarPressureAtm = 0.0;
  out.forcesBySlot.resize(this->atomCount);
  this->activeEvalCell = cell;
  this->activeOutForces = &out.forcesBySlot;
  this->evalErrorCode.store(0, std::memory_order_relaxed);

  double maxAllowedDispSq = 0.0;
  const bool canReuse = this->checkCanReuseNeighborList(cell, maxAllowedDispSq);
  bool needUnwrap = (stateOpt != nullptr);
  bool needSkinCheck = canReuse;

  if (!canReuse)
  {
    if (needUnwrap)
    {
      this->unwrapStateIntoEvalR(*stateOpt);
      needUnwrap = false;
    }
    this->rebuildNeighborListFromEvalR(cell);
    needSkinCheck = false;
  }

  refreshShiftTables();

  if (this->workerPool != nullptr)
  {
    WorkerPool& pool = *this->workerPool;
    auto launchEvaluate = [&](bool doUnwrap, bool doSkin)
    {
      pool.evalStatePtr = stateOpt;
      pool.needUnwrapFlag = doUnwrap;
      pool.needSkinCheckFlag = doSkin;
      pool.strictZeroSkinFlag = (this->neighborSkinA <= 0.0);
      pool.maxAllowedDispSq = maxAllowedDispSq;
      pool.computeVirialFlag = computeVirial;
      pool.computeEnergyFlag = computeEnergy;
      pool.nextPrepChunk.store(0uz, std::memory_order_relaxed);
      pool.nextLocalChunk.store(0uz, std::memory_order_relaxed);
      pool.nextPruneSnapChunk.store(0uz, std::memory_order_relaxed);
      pool.nextClusterTile.store(0uz, std::memory_order_relaxed);
      pool.nextBondedTask.store(0uz, std::memory_order_relaxed);
      pool.nextReduceJChunk.store(0uz, std::memory_order_relaxed);
      pool.nextGatherChunk.store(0uz, std::memory_order_relaxed);
      pool.anyRebuildNeeded.store(0u, std::memory_order_relaxed);
      const bool initialPrune =
          cw.clusterActive && (cw.pruneSkinA > 0.0) && (!cw.prunedValid || cw.pruneLocalX.size() != cw.jClusters);
      pool.anyPruneNeeded.store(initialPrune ? 1u : 0u, std::memory_order_relaxed);
      pool.task = WorkerPool::TaskKind::Evaluate;
      pool.startBarrier.arrive_and_wait();
      this->executeWorkerEvaluate(0uz);
    };

    launchEvaluate(needUnwrap, needSkinCheck);
    if (pool.anyRebuildNeeded.load(std::memory_order_relaxed) != 0u)
    {
      this->rebuildNeighborListFromEvalR(cell);
      refreshShiftTables();
      launchEvaluate(false, false);
    }
    if (cw.clusterActive && (cw.pruneSkinA > 0.0) && (pool.anyPruneNeeded.load(std::memory_order_relaxed) != 0u))
    {
      cw.prunedValid = true;
    }
  }
  else
  {
    // Zero-barrier single-thread fast path
    if (needUnwrap)
    {
      const FLAtomRecord* __restrict atoms = stateOpt->atoms.data();
      for (std::size_t s = 0; s < this->atomCount; ++s)
      {
        const double3 ru = cell.unwrapPosition(atoms[s].position, atoms[s].image);
        this->evalRx[s] = ru.x;
        this->evalRy[s] = ru.y;
        this->evalRz[s] = ru.z;
      }
    }
    if (needSkinCheck)
    {
      bool hit = false;
#if RASPA_FL_X86_AVX2_DISPATCH
      if (cw.hasAvx2)
      {
        hit = skinExceededRangeAvx2(this->evalRx.data(), this->evalRy.data(), this->evalRz.data(), this->buildRx.data(),
                                    this->buildRy.data(), this->buildRz.data(), 0uz, this->atomCount, maxAllowedDispSq,
                                    this->neighborSkinA <= 0.0);
      }
      else
#endif
      {
        const double thresh = (this->neighborSkinA <= 0.0) ? 0.0 : maxAllowedDispSq;
        for (std::size_t s = 0; s < this->atomCount; ++s)
        {
          const double dx = this->evalRx[s] - this->buildRx[s];
          const double dy = this->evalRy[s] - this->buildRy[s];
          const double dz = this->evalRz[s] - this->buildRz[s];
          if (!(dx * dx + dy * dy + dz * dz <= thresh))
          {
            hit = true;
            break;
          }
        }
      }
      if (hit)
      {
        this->rebuildNeighborListFromEvalR(cell);
        refreshShiftTables();
      }
    }

    auto& td0 = cw.threadData[0];
    ThreadScratch& scratch0 = this->threadScratch[0];
    std::memset(td0.bondedFx.data(), 0, this->atomCount * sizeof(double));
    std::memset(td0.bondedFy.data(), 0, this->atomCount * sizeof(double));
    std::memset(td0.bondedFz.data(), 0, this->atomCount * sizeof(double));
    scratch0.ebond = 0.0;
    scratch0.eangle = 0.0;
    scratch0.edihed = 0.0;
    scratch0.eimp = 0.0;
    scratch0.evdwl = 0.0;
    scratch0.ecoul = 0.0;
    scratch0.virial = double3x3{};

    bool doPrune = false;
    if (cw.clusterActive)
    {
      std::memset(td0.clusterJFx.data(), 0, cw.jClusters * sizeof(AlignedDouble4));
      std::memset(td0.clusterJFy.data(), 0, cw.jClusters * sizeof(AlignedDouble4));
      std::memset(td0.clusterJFz.data(), 0, cw.jClusters * sizeof(AlignedDouble4));

      const double* __restrict rx = this->evalRx.data();
      const double* __restrict ry = this->evalRy.data();
      const double* __restrict rz = this->evalRz.data();
      for (std::size_t k = 0; k < this->atomCount; ++k)
      {
        const std::uint32_t s = cw.iLocalToSlot[k];
        cw.localX[k >> 2u].v[k & 3u] = rx[s];
        cw.localY[k >> 2u].v[k & 3u] = ry[s];
        cw.localZ[k >> 2u].v[k & 3u] = rz[s];
      }
      for (std::size_t k = this->atomCount; k < cw.iPadded; ++k)
      {
        cw.localX[k >> 2u].v[k & 3u] = 0.0;
        cw.localY[k >> 2u].v[k & 3u] = 0.0;
        cw.localZ[k >> 2u].v[k & 3u] = 0.0;
      }
      const double* __restrict shX = this->evalShiftX.data();
      const double* __restrict shY = this->evalShiftY.data();
      const double* __restrict shZ = this->evalShiftZ.data();
      for (std::size_t gs = 0; gs < cw.nGhosts; ++gs)
      {
        const std::size_t jLoc = cw.iPadded + gs;
        const std::uint32_t s = cw.ghostSlot[gs];
        const std::uint32_t sIdx = cw.ghostShiftIdx[gs];
        cw.localX[jLoc >> 2u].v[jLoc & 3u] = rx[s] + shX[sIdx];
        cw.localY[jLoc >> 2u].v[jLoc & 3u] = ry[s] + shY[sIdx];
        cw.localZ[jLoc >> 2u].v[jLoc & 3u] = rz[s] + shZ[sIdx];
      }
      for (std::size_t jLoc = cw.iPadded + cw.nGhosts; jLoc < cw.jPadded; ++jLoc)
      {
        cw.localX[jLoc >> 2u].v[jLoc & 3u] = 0.0;
        cw.localY[jLoc >> 2u].v[jLoc & 3u] = 0.0;
        cw.localZ[jLoc >> 2u].v[jLoc & 3u] = 0.0;
      }

      if (cw.pruneSkinA > 0.0)
      {
        if (!cw.prunedValid || cw.pruneLocalX.size() != cw.jClusters)
        {
          doPrune = true;
        }
        else
        {
          const double maxPruneDisp = 0.5 * (0.95 * cw.pruneSkinA);
          const double maxPruneDispSq = maxPruneDisp * maxPruneDisp;
#if RASPA_FL_X86_AVX2_DISPATCH
          if (cw.hasAvx2)
          {
            doPrune = checkPruneDispClustersAvx2(cw.localX.data(), cw.localY.data(), cw.localZ.data(),
                                                 cw.pruneLocalX.data(), cw.pruneLocalY.data(), cw.pruneLocalZ.data(),
                                                 0uz, cw.jClusters, maxPruneDispSq);
          }
          else
#endif
          {
            for (std::size_t c = 0; c < cw.jClusters && !doPrune; ++c)
            {
              for (std::size_t l = 0; l < 4; ++l)
              {
                const double dx = cw.localX[c].v[l] - cw.pruneLocalX[c].v[l];
                const double dy = cw.localY[c].v[l] - cw.pruneLocalY[c].v[l];
                const double dz = cw.localZ[c].v[l] - cw.pruneLocalZ[c].v[l];
                if (!(dx * dx + dy * dy + dz * dz <= maxPruneDispSq))
                {
                  doPrune = true;
                  break;
                }
              }
            }
          }
        }
        if (doPrune)
        {
          std::memcpy(cw.pruneLocalX.data(), cw.localX.data(), cw.jClusters * sizeof(AlignedDouble4));
          std::memcpy(cw.pruneLocalY.data(), cw.localY.data(), cw.jClusters * sizeof(AlignedDouble4));
          std::memcpy(cw.pruneLocalZ.data(), cw.localZ.data(), cw.jClusters * sizeof(AlignedDouble4));
          cw.prunedValid = true;
        }
      }

      const double rcSq = this->ljCutoffA * this->ljCutoffA;
      const bool usePruned = (cw.pruneSkinA > 0.0) && cw.prunedValid;
      ExactAccumulator evdwAcc{};
      ExactAccumulator ecoulAcc{};
      for (auto& tile : cw.clusterTiles)
      {
        if (doPrune)
        {
#if RASPA_FL_X86_AVX2_DISPATCH
          if (cw.hasAvx2)
            pruneClusterTileAvx2(cw, tile);
          else
#endif
            pruneClusterTilePortable(cw, tile);
        }
        if (!this->hasActiveCoulomb)
        {
          double eTile = 0.0;
#if RASPA_FL_X86_AVX2_DISPATCH
          if (cw.hasAvx2)
          {
            eTile = computeEnergy ? evalClusterTileAvx2<true>(cw, tile, td0, usePruned, rcSq, this->evalErrorCode)
                                  : evalClusterTileAvx2<false>(cw, tile, td0, usePruned, rcSq, this->evalErrorCode);
          }
          else
#endif
          {
            eTile = computeEnergy ? evalClusterTilePortable<true>(cw, tile, td0, usePruned, rcSq, this->evalErrorCode)
                                  : evalClusterTilePortable<false>(cw, tile, td0, usePruned, rcSq, this->evalErrorCode);
          }
          if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
          if (computeEnergy && eTile != 0.0) evdwAcc.add(eTile);
        }
        else
        {
          const auto [eVdwTile, eCoulTile] =
              computeEnergy ? evalClusterTileLjCoulombPortable<true>(cw, tile, td0, usePruned, this->evalErrorCode)
                            : evalClusterTileLjCoulombPortable<false>(cw, tile, td0, usePruned, this->evalErrorCode);
          if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
          if (computeEnergy)
          {
            if (eVdwTile != 0.0) evdwAcc.add(eVdwTile);
            if (eCoulTile != 0.0) ecoulAcc.add(eCoulTile);
          }
        }
      }
      if (computeEnergy)
      {
        scratch0.evdwl += evdwAcc.total();
        scratch0.ecoul += ecoulAcc.total();
      }
    }
    else
    {
      std::memset(scratch0.fx.data(), 0, this->atomCount * sizeof(double));
      std::memset(scratch0.fy.data(), 0, this->atomCount * sizeof(double));
      std::memset(scratch0.fz.data(), 0, this->atomCount * sizeof(double));
      this->executeFallbackNonbondedRange(0uz, this->atomCount, 0uz, computeVirial, computeEnergy);
    }

    if (this->evalErrorCode.load(std::memory_order_relaxed) == 0)
    {
      for (std::size_t bt = 0; bt < cw.bondedTasks.size(); ++bt)
      {
        this->executeBondedTask(bt, 0uz, computeVirial, computeEnergy);
        if (this->evalErrorCode.load(std::memory_order_relaxed) != 0) break;
      }
    }

    if (this->evalErrorCode.load(std::memory_order_relaxed) == 0)
    {
      double3* __restrict dst = out.forcesBySlot.data();
      if (cw.clusterActive)
      {
        if (computeVirial)
        {
          const double3 virOrigin = cell.toCartesian(double3(0.5, 0.5, 0.5));
          double s11 = 0.0, s12 = 0.0, s13 = 0.0;
          double s21 = 0.0, s22 = 0.0, s23 = 0.0;
          double s31 = 0.0, s32 = 0.0, s33 = 0.0;
          for (std::size_t c = 0; c < cw.jClusters; ++c)
          {
            const bool hasI = (c < cw.iClusters);
            for (std::size_t l = 0; l < 4; ++l)
            {
              const double rx = cw.localX[c].v[l] - virOrigin.x;
              const double ry = cw.localY[c].v[l] - virOrigin.y;
              const double rz = cw.localZ[c].v[l] - virOrigin.z;
              const double fxVal = td0.clusterJFx[c].v[l] + (hasI ? cw.clusterIFx[c].v[l] : 0.0);
              const double fyVal = td0.clusterJFy[c].v[l] + (hasI ? cw.clusterIFy[c].v[l] : 0.0);
              const double fzVal = td0.clusterJFz[c].v[l] + (hasI ? cw.clusterIFz[c].v[l] : 0.0);
              s11 += rx * fxVal;
              s12 += rx * fyVal;
              s13 += rx * fzVal;
              s21 += ry * fxVal;
              s22 += ry * fyVal;
              s23 += ry * fzVal;
              s31 += rz * fxVal;
              s32 += rz * fyVal;
              s33 += rz * fzVal;
            }
          }
          scratch0.virial.m11 += s11;
          scratch0.virial.m12 += s12;
          scratch0.virial.m13 += s13;
          scratch0.virial.m21 += s21;
          scratch0.virial.m22 += s22;
          scratch0.virial.m23 += s23;
          scratch0.virial.m31 += s31;
          scratch0.virial.m32 += s32;
          scratch0.virial.m33 += s33;
        }

        const std::uint32_t* __restrict gOff = cw.ghostsOfSlotOffsets.data();
        const std::uint32_t* __restrict gJLoc = cw.ghostsOfSlotJLoc.data();
        for (std::size_t s = 0; s < this->atomCount; ++s)
        {
          const std::uint32_t iLoc = cw.slotToILocal[s];
          const std::uint32_t ic = iLoc >> 2u;
          const std::uint32_t lane = iLoc & 3u;
          double sumX = td0.bondedFx[s] + cw.clusterIFx[ic].v[lane] + td0.clusterJFx[ic].v[lane];
          double sumY = td0.bondedFy[s] + cw.clusterIFy[ic].v[lane] + td0.clusterJFy[ic].v[lane];
          double sumZ = td0.bondedFz[s] + cw.clusterIFz[ic].v[lane] + td0.clusterJFz[ic].v[lane];
          for (std::uint32_t g = gOff[s]; g < gOff[s + 1uz]; ++g)
          {
            const std::uint32_t jLoc = gJLoc[g];
            sumX += td0.clusterJFx[jLoc >> 2u].v[jLoc & 3u];
            sumY += td0.clusterJFy[jLoc >> 2u].v[jLoc & 3u];
            sumZ += td0.clusterJFz[jLoc >> 2u].v[jLoc & 3u];
          }
          dst[s] = double3(sumX, sumY, sumZ);
        }
      }
      else
      {
        for (std::size_t s = 0; s < this->atomCount; ++s)
        {
          dst[s] = double3(td0.bondedFx[s] + scratch0.fx[s], td0.bondedFy[s] + scratch0.fy[s],
                           td0.bondedFz[s] + scratch0.fz[s]);
        }
      }
    }
  }

  const int err = this->evalErrorCode.load(std::memory_order_relaxed);
  if (err != 0) [[unlikely]]
  {
    if (err == 1) throw std::runtime_error("[FrenkelLadd]: zero bond distance encountered");
    if (err == 2) throw std::runtime_error("[FrenkelLadd]: degenerate vector norm in angle/dihedral/improper");
    throw std::runtime_error("[FrenkelLadd]: overlapping non-bonded atoms encountered");
  }

  if (computeEnergy || computeVirial)
  {
    for (std::size_t t = 0; t < this->threadCount; ++t)
    {
      const ThreadScratch& ts = this->threadScratch[t];
      if (computeEnergy)
      {
        out.energy.ebond += ts.ebond;
        out.energy.eangle += ts.eangle;
        out.energy.edihed += ts.edihed;
        out.energy.eimp += ts.eimp;
        out.energy.evdwl += ts.evdwl;
        out.energy.ecoul += ts.ecoul;
      }
      if (computeVirial)
      {
        out.virialKcalMol += ts.virial;
      }
    }
    if (computeEnergy)
    {
      if (this->hasActiveCoulomb)
      {
        out.energy.ecoul += this->selfCoulombEnergyKcalMol;
      }
      out.energy.etail = 0.0;
      out.energy.pe = out.energy.ebond + out.energy.eangle + out.energy.edihed + out.energy.eimp + out.energy.evdwl +
                      out.energy.ecoul;
    }
    if (computeVirial)
    {
      const double factor = Constants::MD::nktv2p / cell.volume();
      out.pressureAtm[0] = out.virialKcalMol.m11 * factor;
      out.pressureAtm[1] = out.virialKcalMol.m22 * factor;
      out.pressureAtm[2] = out.virialKcalMol.m33 * factor;
      out.pressureAtm[3] = 0.5 * (out.virialKcalMol.m12 + out.virialKcalMol.m21) * factor;
      out.pressureAtm[4] = 0.5 * (out.virialKcalMol.m13 + out.virialKcalMol.m31) * factor;
      out.pressureAtm[5] = 0.5 * (out.virialKcalMol.m23 + out.virialKcalMol.m32) * factor;
      out.scalarPressureAtm = (out.pressureAtm[0] + out.pressureAtm[1] + out.pressureAtm[2]) / 3.0;
    }
  }
}

void FLForceFieldEvaluator::evaluateInto(const FLState& state, FLEvaluationResult& out, bool computeVirial,
                                         bool computeEnergy)
{
  if (this->deviceBackend != nullptr)
  {
    this->deviceBackend->evaluateInto(state, out, computeVirial);
    return;
  }
  if (state.atoms.size() != this->atomCount)
  {
    throw std::invalid_argument("[FrenkelLadd]: state atom count mismatch in evaluateInto");
  }
  this->evaluateCore(&state, state.cell, out, computeVirial, computeEnergy);
}

void FLForceFieldEvaluator::evaluatePreUnwrappedInto(const FLCell& cell, FLEvaluationResult& out, bool computeVirial,
                                                     bool computeEnergy)
{
  if (this->deviceBackend != nullptr)
  {
    throw std::logic_error("[FrenkelLadd]: evaluatePreUnwrappedInto is for CPU SoA evaluation only");
  }
  this->evaluateCore(nullptr, cell, out, computeVirial, computeEnergy);
}

FLEvaluationResult FLForceFieldEvaluator::evaluate(const FLState& state, bool computeVirial)
{
  FLEvaluationResult out{};
  this->evaluateInto(state, out, computeVirial, true);
  return out;
}
}  // namespace FrenkelLadd
