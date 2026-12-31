#include <gtest/gtest.h>

import std;

import frenkel_ladd_analysis;
import frenkel_ladd_numbers;

// The readers of the text files took a number from std::from_chars and accepted a result out of range where the
// value was finite and at most one, for a number too small for a double. The standard library leaves the value as
// it was for a number that is too large as well: 1e999 was read as the zero the value started with, and a spring
// constant, a charge or a special-bonds weight written with one digit too many in its exponent was zero without
// an error.
TEST(FrenkelLadd, a_number_beyond_the_largest_double_is_refused_by_the_file_readers)
{
  using namespace FrenkelLadd;

  for (const std::string_view token : {"1e999", "-1e999", "+1e999", "1.0E+400", "0.5e309", "123456789e301"})
  {
    EXPECT_FALSE(parseStrictNumber(token).has_value()) << token;
  }
  // one hundred digits before the exponent
  EXPECT_FALSE(parseStrictNumber(std::string(100, '9') + "e250").has_value());

  // a number that is too small is zero
  for (const std::string_view token : {"1e-999", "-1e-999", "0.5e-400", "0.000001e-320"})
  {
    const std::optional<double> value = parseStrictNumber(token);
    ASSERT_TRUE(value.has_value()) << token;
    EXPECT_EQ(*value, 0.0) << token;
  }

  // numbers in the range are read as before
  EXPECT_EQ(parseStrictNumber("1.5"), 1.5);
  EXPECT_EQ(parseStrictNumber("+1.5"), 1.5);
  EXPECT_EQ(parseStrictNumber("-2.5e-3"), -2.5e-3);
  EXPECT_EQ(parseStrictNumber("1e308"), 1.0e308);
  EXPECT_EQ(parseStrictNumber("0e999"), 0.0);
  EXPECT_EQ(parseStrictNumber(".25"), 0.25);

  // and what is not one number is refused
  for (const std::string_view token :
       {"", "+", "++1", "+-1", "1.5x", "1e", "nan", "inf", "-inf", "infinity", " 1", "1 "})
  {
    EXPECT_FALSE(parseStrictNumber(token).has_value()) << "'" << token << "'";
  }

  // the file of the spring constants: type, count, mass, spring constant, mean square displacement
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() / std::format("raspa_fl_numbers_{}", std::random_device{}());
  std::filesystem::create_directories(directory);
  const std::filesystem::path path = directory / "force_k.dat";
  {
    std::ofstream file(path);
    file << "# type count mass_u k_kcal_mol_A2 mean_MSD_A2\n1 8 12.0107 10.5 0.2\n";
  }
  const std::vector<EinsteinTypeEntry> entries = readForceKFile(path);
  ASSERT_EQ(entries.size(), 1uz);
  {
    std::ofstream file(path);
    file << "# type count mass_u k_kcal_mol_A2 mean_MSD_A2\n1 8 12.0107 1e999 0.2\n";
  }
  EXPECT_THROW((void)readForceKFile(path), std::invalid_argument);
  std::filesystem::remove_all(directory);
}
