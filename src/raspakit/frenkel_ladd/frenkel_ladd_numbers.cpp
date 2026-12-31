module;

module frenkel_ladd_numbers;

import std;

import finite_value;

namespace
{
// Whether a decimal number is too small for a double, for a number that 'std::from_chars' has read completely
// and reported as out of range: [-]digits[.digits][(e|E)[+|-]digits]. The power of ten of its first digit that
// is not zero is far below zero for a number that is too small and far above it for one that is too large.
bool isBelowTheRangeOfADouble(std::string_view number)
{
  if (!number.empty() && number.front() == '-') number.remove_prefix(1);
  const std::size_t exponentMark = number.find_first_of("eE");
  const std::string_view mantissa = number.substr(0, exponentMark);
  const std::size_t point = mantissa.find('.');
  const std::size_t integerDigits = point == std::string_view::npos ? mantissa.size() : point;
  const std::size_t firstDigit = mantissa.find_first_of("123456789");
  if (firstDigit == std::string_view::npos) return true;  // zero in every digit
  // the power of ten of the first digit that is not zero: 12.5 has 1, 0.00125 has -3
  long long power = firstDigit < integerDigits ? static_cast<long long>(integerDigits - firstDigit) - 1
                                               : -static_cast<long long>(firstDigit - integerDigits);
  if (exponentMark != std::string_view::npos)
  {
    std::string_view digits = number.substr(exponentMark + 1);
    const bool negative = !digits.empty() && digits.front() == '-';
    if (!digits.empty() && (digits.front() == '-' || digits.front() == '+')) digits.remove_prefix(1);
    long long exponent = 0;
    for (const char digit : digits)
    {
      if (digit < '0' || digit > '9') break;
      exponent = std::min(exponent * 10 + (digit - '0'), 1'000'000'000LL);
    }
    power += negative ? -exponent : exponent;
  }
  return power < 0;
}
}  // namespace

std::optional<double> FrenkelLadd::parseStrictNumber(std::string_view token)
{
  if (token.empty()) return std::nullopt;
  const char* begin = token.data();
  const char* end = token.data() + token.size();
  if (*begin == '+')
  {
    ++begin;
    if (begin == end || *begin == '+' || *begin == '-') return std::nullopt;
  }
  double value = 0.0;
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ptr != end) return std::nullopt;
  if (ec == std::errc::result_out_of_range)
  {
    // The standard library leaves 'value' as it was for a number beyond the range of a double, too large and too
    // small alike (libstdc++), or sets it to an infinity or to zero (other libraries). The text decides: 1e999
    // was read as the zero that 'value' started with.
    if (!isBelowTheRangeOfADouble(std::string_view(begin, end))) return std::nullopt;
    return *begin == '-' ? -0.0 : 0.0;
  }
  if (ec != std::errc{} || !isFiniteValue(value)) return std::nullopt;
  return value;
}
