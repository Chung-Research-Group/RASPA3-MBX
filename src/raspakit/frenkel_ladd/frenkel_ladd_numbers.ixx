module;

export module frenkel_ladd_numbers;

import std;

export namespace FrenkelLadd
{
/// The number that a token of a text file holds, for the readers of the data, force-field and reference files.
/// Nothing where the token is not one number of a double: an empty token, text after the number, an infinity, a
/// NaN, or a number beyond the largest double. A number that is too small for a double is read as zero. One
/// leading '+' is accepted.
[[nodiscard]] std::optional<double> parseStrictNumber(std::string_view token);
}  // namespace FrenkelLadd
