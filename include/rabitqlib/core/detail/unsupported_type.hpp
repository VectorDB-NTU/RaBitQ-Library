#pragma once

namespace rabitqlib::detail {

// Always false. A function template compiled in the library for listed types
// declares those as explicit specializations; its primary template asserts this, so
// any other type, or a listed type whose specialization is missing, fails to compile.
template <typename...>
inline constexpr bool kUnsupportedType = false;

}  // namespace rabitqlib::detail
