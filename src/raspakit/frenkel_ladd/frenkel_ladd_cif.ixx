module;

export module frenkel_ladd_cif;

import std;

import double3;
import frenkel_ladd_forcefield;
import int3;
import json;

export namespace FrenkelLadd
{
struct FLUff4MofAtomParams
{
  double r1A{};
  double theta0Deg{};
  double x1A{};
  double d1KcalMol{};
  double zeta{};
  double z1Eff{};
  double viKcalMol{};
  double ujKcalMol{};
  double xiEn{};
  double hardness{};
  double radiusA{};
  std::optional<double> customMassU{};
  std::string customElement{};
};

struct FLCifBuildOptions
{
  std::string forceFieldName{"UFF4MOF"};
  double cutoffA{12.5};
  bool geometricMixing{true};
  bool shiftPotential{true};
  bool tailCorrection{false};
  FLCoulombStyle coulombStyle{FLCoulombStyle::None};
  double coulombCutoffA{0.0};
  double coulombAlpha{0.20};
  double dielectric{1.0};
  std::array<double, 3> specialLJ{0.0, 0.0, 1.0};
  std::array<double, 3> specialCoulomb{0.0, 0.0, 1.0};
  double defaultBondScaleFactor{0.90};
  nlohmann::json overrides{nlohmann::json::object()};
};

struct FLCifBuildResult
{
  FLLammpsDataFile data{};
  FLForceFieldParameters ffParams{};
  std::vector<std::string> siteTypeNames{};       // size N, force-field type label per atom slot
  std::vector<std::string> siteElementSymbols{};  // size N, chemical element symbol per atom slot
  std::vector<std::string> atomTypeNamesById{};   // 1-based atom type ID -> force-field type label (index 0 unused)
  nlohmann::json summaryJson{};
};

/// Returns the complete built-in UFF4MOF parameter dictionary (Rappe 1992 + Addicoat 2014 + Coupry 2016, 221 types).
[[nodiscard]] const std::map<std::string, FLUff4MofAtomParams>& builtinUff4MofDatabase();

/// Builds a flexible periodic MOF topology and force-field parameters directly from CIF content using UFF4MOF as the
/// default force field, with optional R2-P (`dry_fit.json`) and general JSON parameter / functional-form overrides.
[[nodiscard]] FLCifBuildResult buildFrameworkFromCIFString(std::string_view cifContent,
                                                           const FLCifBuildOptions& options = {},
                                                           std::string_view sourceLabel = "inline.cif");

/// Builds a flexible periodic MOF topology and force-field parameters directly from a `.cif` file path.
[[nodiscard]] FLCifBuildResult buildFrameworkFromCIF(const std::filesystem::path& cifPath,
                                                     const FLCifBuildOptions& options = {});
}  // namespace FrenkelLadd
