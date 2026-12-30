module;

export module frenkel_ladd_driver;

import std;

import frenkel_ladd_analysis;
import frenkel_ladd_cif;
import frenkel_ladd_forcefield;
import frenkel_ladd_md;
import frenkel_ladd_preparation;
import frenkel_ladd_settings;
import input_reader;
import json;

export struct FrenkelLaddDriver
{
  FrenkelLaddDriverSettings settings{};
  nlohmann::json resultJson{};

  explicit FrenkelLaddDriver(const FrenkelLaddDriverSettings& config);
  explicit FrenkelLaddDriver(const InputReader& reader);
  ~FrenkelLaddDriver();

  void run();

  [[nodiscard]] static FrenkelLaddDriverSettings parseSettingsJson(const nlohmann::json& flBlock,
                                                                   const std::filesystem::path& baseDirectory);
};
