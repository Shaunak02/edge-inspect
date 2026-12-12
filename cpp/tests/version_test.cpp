#include "edge_inspect/version.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string_view>

TEST(Version, IsNotEmpty) { EXPECT_FALSE(edge_inspect::version().empty()); }

TEST(Version, HasMajorMinorPatchFormat) {
  const std::string_view v = edge_inspect::version();
  EXPECT_EQ(std::count(v.begin(), v.end(), '.'), 2);
}
