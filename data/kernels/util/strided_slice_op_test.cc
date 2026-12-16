/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.
Copyright 2026 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "data/kernels/util/strided_slice_op.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/test_utils/shape.h"  // from @xla_serving
#include "data/test_utils/status_macros.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/host_buffer_test_utils.h"  // from @xla_serving
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {
namespace {

using ::xla_serving::data::test_utils::PartialShapeOrDie;
using ::testing::PrintToString;

using Vec = typename StridedSliceAssignBCast::Vec;
struct BroadcastPair {
  Vec from;
  Vec to;

  friend std::ostream& operator<<(std::ostream& os, const BroadcastPair& pair) {
    return os << absl::StrCat("BroadcastPair{", PrintToString(pair.from), "->",
                              PrintToString(pair.to), "}");
  }
};

struct BroadcastRemap {
  int64_t dims;
  Vec map;

  friend std::ostream& operator<<(std::ostream& os,
                                  const BroadcastRemap& remap) {
    return os << absl::StrCat("BroadcastRemap{", remap.dims, ", ",
                              PrintToString(remap.map), "}");
  }
};

int64_t NumberOfElements(const Vec& shape) {
  int64_t number_of_elements = 1;
  for (int64_t elem : shape) {
    number_of_elements *= elem;
  }
  return number_of_elements;
}

MATCHER_P2(Broadcasts, input_shape, output_shape,
           absl::StrCat("broadcasts ", PrintToString(input_shape), " to ",
                        PrintToString(output_shape))) {
  const size_t size = input_shape.size();
  for (size_t i = 0; i < size; ++i) {
    if (!((arg[i] == 1 && input_shape[i] == output_shape[i]) ||
          (arg[i] == output_shape[i] && input_shape[i] == 1))) {
      return false;
    }
  }
  return true;
}

MATCHER_P(HasSuffix, suffix, "") {
  const size_t offset = arg.size() - suffix.size();
  for (size_t i = 0; i < suffix.size(); ++i) {
    if (suffix[i] != arg[i + offset]) {
      return false;
    }
  }
  return true;
}

MATCHER_P(HasSameNumberOfElementsAs, other, "") {
  return NumberOfElements(arg) == NumberOfElements(other);
}

TEST(StridedSliceAssignBCastTest, BroadcastingToSameRankWorks) {
  const BroadcastPair test_pairs[] = {
      {/*from=*/Vec{1}, /*to=*/Vec{5}},
      {/*from=*/Vec{1, 1}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{1, 5}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{4, 1}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{1, 1, 1}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{1, 1, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{1, 4, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{2, 1, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{2, 4, 1}, /*to=*/Vec{2, 4, 5}},
  };
  for (const BroadcastPair& test_pair : test_pairs) {
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    EXPECT_TRUE(bcast.IsValid()) << test_pair;
    EXPECT_TRUE(bcast.IsBroadcastingRequired());
    EXPECT_EQ(bcast.result_shape(), test_pair.to);
    EXPECT_EQ(bcast.reshape(), test_pair.from);
    EXPECT_THAT(bcast.bcast(), Broadcasts(test_pair.from, test_pair.to));
  }
}

TEST(StridedSliceAssignBCastTest, BroadcastingToLargerRankWorks) {
  const BroadcastPair test_pairs[] = {
      {/*from=*/Vec{}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{1}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{1, 1}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{1, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{4, 1}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{4, 5}, /*to=*/Vec{2, 4, 5}},
  };
  for (const BroadcastPair& test_pair : test_pairs) {
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    EXPECT_TRUE(bcast.IsValid()) << test_pair;
    EXPECT_TRUE(bcast.IsBroadcastingRequired());
    EXPECT_EQ(bcast.result_shape(), test_pair.to);
    EXPECT_THAT(bcast.reshape(), HasSuffix(test_pair.from));
    EXPECT_THAT(bcast.reshape(), HasSameNumberOfElementsAs(test_pair.from));
    EXPECT_THAT(bcast.bcast(), Broadcasts(bcast.reshape(), test_pair.to));
  }
}

TEST(StridedSliceAssignBCastTest, BroadcastingToSmallerRankWorks) {
  const BroadcastPair test_pairs[] = {
      {/*from=*/Vec{1, 1}, /*to=*/Vec{5}},
      {/*from=*/Vec{1, 1, 5}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{1, 4, 1}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{1, 1, 1, 5}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{1, 1, 4, 1}, /*to=*/Vec{4, 5}},
  };
  for (const BroadcastPair& test_pair : test_pairs) {
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    EXPECT_TRUE(bcast.IsValid()) << test_pair;
    EXPECT_TRUE(bcast.IsBroadcastingRequired());
    EXPECT_EQ(bcast.result_shape(), test_pair.to);
    EXPECT_THAT(test_pair.from, HasSuffix(bcast.reshape()));
    EXPECT_THAT(bcast.reshape(), HasSameNumberOfElementsAs(test_pair.from));
    EXPECT_THAT(bcast.bcast(), Broadcasts(bcast.reshape(), test_pair.to));
  }
}

TEST(StridedSliceAssignBCastTest, ReshapeOnlyWorks) {
  // Same shape or one is prefixed by ones.
  const BroadcastPair test_pairs[] = {
      {/*from=*/Vec{}, /*to=*/Vec{1, 1}},
      {/*from=*/Vec{5}, /*to=*/Vec{5}},
      {/*from=*/Vec{5}, /*to=*/Vec{1, 5}},
      {/*from=*/Vec{1, 1}, /*to=*/Vec{}},
      {/*from=*/Vec{1, 5}, /*to=*/Vec{5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{1, 1, 1, 2, 4, 5}},
      {/*from=*/Vec{1, 1, 1, 2, 4, 5}, /*to=*/Vec{2, 4, 5}},
  };
  for (const BroadcastPair& test_pair : test_pairs) {
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    EXPECT_TRUE(bcast.IsValid()) << test_pair;
    EXPECT_FALSE(bcast.IsBroadcastingRequired());
    EXPECT_EQ(bcast.result_shape(), test_pair.to);
    EXPECT_THAT(bcast.reshape(), HasSameNumberOfElementsAs(test_pair.from));
    EXPECT_THAT(bcast.bcast(), Broadcasts(bcast.reshape(), test_pair.to));
  }
}

TEST(StridedSliceAssignBCastTest, InvalidBroadcastFails) {
  const BroadcastPair test_pairs[] = {
      {/*from=*/Vec{5}, /*to=*/Vec{1}},
      {/*from=*/Vec{3}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{4}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{5}, /*to=*/Vec{}},

      {/*from=*/Vec{3, 5}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{4, 3}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{5, 5}, /*to=*/Vec{1, 5}},
      {/*from=*/Vec{2, 4}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{4, 3}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{3, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{3, 5}, /*to=*/Vec{5}},
      {/*from=*/Vec{3, 5}, /*to=*/Vec{}},

      {/*from=*/Vec{3, 4, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{1, 4, 5}},
      {/*from=*/Vec{2, 3, 5}, /*to=*/Vec{2, 4, 5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5, 2}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5, 1}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 1, 5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{4, 5}},
      {/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4}},
      {/*from=*/Vec{1, 4, 5}, /*to=*/Vec{4, 1}},
      {/*from=*/Vec{1, 4, 5}, /*to=*/Vec{5}},
      {/*from=*/Vec{1, 4, 5}, /*to=*/Vec{}},
  };
  for (const BroadcastPair& test_pair : test_pairs) {
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    EXPECT_FALSE(bcast.IsValid()) << test_pair;
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsToItselfWorks) {
  const std::pair<BroadcastPair, BroadcastRemap> test_inputs[] = {
      {BroadcastPair{/*from=*/Vec{}, /*to=*/Vec{}},
       BroadcastRemap{/*dims=*/0, /*map=*/Vec{}}},
      {BroadcastPair{/*from=*/Vec{4, 5}, /*to=*/Vec{4, 5}},
       BroadcastRemap{/*dims=*/2, /*map=*/Vec{0, 1}}},
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{0, 1, 2}}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = test_input.first;
    const BroadcastRemap& test_remap = test_input.second;
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_TRUE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
    EXPECT_EQ(bcast.result_shape(), test_pair.to);
    EXPECT_THAT(bcast.bcast(),
                Broadcasts(bcast.reshape(), bcast.result_shape()));
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsRemovingAxesWorks) {
  // Tuples of {broadcast inputs, remapping info, expected result shape}.
  // In all practical cases, only dimensions of size 1 will be removed.
  const std::tuple<BroadcastPair, BroadcastRemap, Vec> test_inputs[] = {
      {BroadcastPair{/*from=*/Vec{2, 1, 4, 1, 5}, /*to=*/Vec{2, 1, 4, 1, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{0, -1, 1, -1, 2}}, Vec{2, 4, 5}},
      {BroadcastPair{/*from=*/Vec{1, 4, 1}, /*to=*/Vec{1, 4, 1}},
       BroadcastRemap{/*dims=*/1, /*map=*/Vec{-1, 0, -1}}, Vec{4}},
      {BroadcastPair{/*from=*/Vec{1, 1, 1}, /*to=*/Vec{1, 1, 1}},
       BroadcastRemap{/*dims=*/0, /*map=*/Vec{-1, -1, -1}}, Vec{}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = std::get<0>(test_input);
    const BroadcastRemap& test_remap = std::get<1>(test_input);
    const Vec& expected_result_shape = std::get<2>(test_input);
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_TRUE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
    EXPECT_EQ(bcast.result_shape(), expected_result_shape);
    EXPECT_THAT(bcast.bcast(),
                Broadcasts(bcast.reshape(), bcast.result_shape()));
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsAddingAxesWorks) {
  // Tuples of {broadcast inputs, remapping info, expected result shape}.
  const std::tuple<BroadcastPair, BroadcastRemap, Vec> test_inputs[] = {
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/5, /*map=*/Vec{0, 2, 4}}, Vec{2, 1, 4, 1, 5}},
      {BroadcastPair{/*from=*/Vec{4, 5}, /*to=*/Vec{4, 5}},
       BroadcastRemap{/*dims=*/4, /*map=*/Vec{1, 2}}, Vec{1, 4, 5, 1}},
      {BroadcastPair{/*from=*/Vec{}, /*to=*/Vec{}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{}}, Vec{1, 1, 1}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = std::get<0>(test_input);
    const BroadcastRemap& test_remap = std::get<1>(test_input);
    const Vec& expected_result_shape = std::get<2>(test_input);
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_TRUE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
    EXPECT_EQ(bcast.result_shape(), expected_result_shape);
    EXPECT_THAT(bcast.bcast(),
                Broadcasts(bcast.reshape(), bcast.result_shape()));
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsAddingAndRemovingAxesWorks) {
  // Tuples of {broadcast inputs, remapping info, expected result shape}.
  const std::tuple<BroadcastPair, BroadcastRemap, Vec> test_inputs[] = {
      // Adds and removes dimensions.
      {BroadcastPair{/*from=*/Vec{1}, /*to=*/Vec{1}},
       BroadcastRemap{/*dims=*/1, /*map=*/Vec{-1}}, Vec{1}},
      {BroadcastPair{/*from=*/Vec{1}, /*to=*/Vec{1}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{-1}}, Vec{1, 1, 1}},
      {BroadcastPair{/*from=*/Vec{1, 5}, /*to=*/Vec{1, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{-1, 1}}, Vec{1, 5, 1}},
      {BroadcastPair{/*from=*/Vec{1, 5}, /*to=*/Vec{2, 1, 4, 1, 5}},
       BroadcastRemap{/*dims=*/4, /*map=*/Vec{0, -1, 1, -1, 3}},
       Vec{2, 4, 1, 5}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = std::get<0>(test_input);
    const BroadcastRemap& test_remap = std::get<1>(test_input);
    const Vec& expected_result_shape = std::get<2>(test_input);
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_TRUE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
    EXPECT_EQ(bcast.result_shape(), expected_result_shape);
    EXPECT_THAT(bcast.bcast(),
                Broadcasts(bcast.reshape(), bcast.result_shape()));
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsInvalidSizeFails) {
  const std::pair<BroadcastPair, BroadcastRemap> test_inputs[] = {
      // Map size must equal target `to` size.
      {BroadcastPair{/*from=*/Vec{}, /*to=*/Vec{}},
       BroadcastRemap{/*dims=*/0, /*map=*/Vec{-1}}},
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{0, 1, -1, 2}}},
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{0, 2}}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = test_input.first;
    const BroadcastRemap& test_remap = test_input.second;
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_FALSE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
  }
}

TEST(StridedSliceAssignBCastTest, RemapDimensionsOutOfBoundsFails) {
  const std::pair<BroadcastPair, BroadcastRemap> test_inputs[] = {
      // Dimensions must be < dims.
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/3, /*map=*/Vec{0, 1, 3}}},
      {BroadcastPair{/*from=*/Vec{2, 4, 5}, /*to=*/Vec{2, 4, 5}},
       BroadcastRemap{/*dims=*/2, /*map=*/Vec{0, 1, 2}}},
  };
  for (const auto& test_input : test_inputs) {
    const BroadcastPair& test_pair = test_input.first;
    const BroadcastRemap& test_remap = test_input.second;
    StridedSliceAssignBCast bcast(test_pair.from, test_pair.to);
    ASSERT_TRUE(bcast.IsValid());
    EXPECT_FALSE(bcast.RemapDimensions(test_remap.dims, test_remap.map))
        << PrintToString(test_input);
  }
}

using IntVector = absl::InlinedVector<int64_t, 4UL>;

xla::ifrt::Shape AsTensorShape(absl::Span<const int64_t> dim_sizes) {
  return xla::ifrt::Shape(dim_sizes);
}

// Stands in for TF's `test::AsTensor`: builds a 1-D buffer from `values`.
template <typename T>
xla_serving::HostBuffer AsTensor(std::vector<T> values) {
  const int64_t size = values.size();
  return xla_serving::AsHostBuffer<T>(absl::MakeConstSpan(values),
                              xla::ifrt::Shape({size}));
}

TEST(ValidateStridedSliceOpTest, BasicStride) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 1});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({7, 7});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({2, 2});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x2;
  int32_t end_mask_spec = 0x1;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({5, 4}));
  EXPECT_EQ(final_shape, AsTensorShape({5, 4}));
  EXPECT_FALSE(is_identity);
  EXPECT_FALSE(is_simple_slice);
  EXPECT_FALSE(slice_dim0);
  EXPECT_EQ(begin, (IntVector{1, 0}));
  EXPECT_EQ(end, (IntVector{10, 7}));
  EXPECT_EQ(strides, (IntVector{2, 2}));
}

TEST(ValidateStridedSliceOpTest, NegativeBeginEnd) {
  xla_serving::HostBuffer begin_tensor =
      AsTensor<int32_t>({-9, /*Will use bounds*/ -20});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({-3, -3});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({2, 2});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({3, 4}));
  EXPECT_EQ(final_shape, AsTensorShape({3, 4}));
  EXPECT_EQ(begin, (IntVector{1, 0}));
  EXPECT_EQ(end, (IntVector{7, 7}));
}

TEST(ValidateStridedSliceOpTest, EmptyOutputDim) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 1});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({7, 1});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({2, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({3, 0}));
  EXPECT_EQ(final_shape, AsTensorShape({3, 0}));
}

TEST(ValidateStridedSliceOpTest, ZeroStrideFails) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 1});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({7, 7});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({0, 2});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x2;
  int32_t end_mask_spec = 0x1;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("strides.* must be non-zero")));
}

TEST(ValidateStridedSliceOpTest, ShrinkAxis) {
  // Shrink middle axis.
  xla_serving::HostBuffer begin_tensor = AsTensor<int16_t>({0, 1, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int16_t>({3, 1, 5});
  xla_serving::HostBuffer strides_tensor = AsTensor<int16_t>({1, 1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({3, 4, 5});
  int32_t begin_mask_spec = 0x2;
  int32_t end_mask_spec = 0x2;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x2;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(final_shape, AsTensorShape({3, 5}));
}

TEST(ValidateStridedSliceOpTest, ShrinkSliceOutOfBoundsFails) {
  // Shrink middle axis.
  xla_serving::HostBuffer begin_tensor = AsTensor<int16_t>({0, 7, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int16_t>({3, 7, 5});
  xla_serving::HostBuffer strides_tensor = AsTensor<int16_t>({1, 1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({3, 4, 5});
  int32_t begin_mask_spec = 0x2;
  int32_t end_mask_spec = 0x2;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x2;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("slice index .* out of bounds")));
}

TEST(ValidateStridedSliceOpTest, ShrinkAxisNegativeStrideFails) {
  // Shrink middle axis.
  xla_serving::HostBuffer begin_tensor = AsTensor<int16_t>({0, 1, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int16_t>({3, 2, 5});
  xla_serving::HostBuffer strides_tensor = AsTensor<int16_t>({1, -1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({3, 4, 5});
  int32_t begin_mask_spec = 0x2;
  int32_t end_mask_spec = 0x2;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x2;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("only stride 1 allowed")));
}

TEST(ValidateStridedSliceOpTest, NewAxis) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int64_t>({0, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int64_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int64_t>({1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x2;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({10, 10}));
  EXPECT_EQ(final_shape, AsTensorShape({10, 1, 10}));
}

TEST(ValidateStridedSliceOpTest, Ellipsis) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({0, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x1;
  int32_t new_axis_mask = 0x2;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape, begin_mask_spec,
      end_mask_spec, ellipsis_mask, new_axis_mask, shrink_axis_mask,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({10, 10}));
  EXPECT_EQ(final_shape, AsTensorShape({10, 10, 1}));
}

TEST(ValidateStridedSliceOpTest, MultipleEllipsisFails) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({0, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x3;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             "Multiple ellipses in slice spec not allowed"));
}

TEST(ValidateStridedSliceOpTest, WrongBeginTensorFails) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({0});  // Incorrect shape.
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x1;
  int32_t new_axis_mask = 0x2;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("Expected .* equal size tensors")));
}

TEST(ValidateStridedSliceOpTest, WrongStridesTensorWithNullBeginFails) {
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1});  // Invalid shape.
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x1;
  int32_t new_axis_mask = 0x2;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          /*begin_tensor=*/nullptr, &end_tensor, strides_tensor, input_shape,
          begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
          shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
          &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("Expected .* equal size tensors")));
}

TEST(ValidateStridedSliceOpTest, NullBeginEndWithShrinkAxis) {
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({2, -2, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10, 1});
  int32_t begin_mask_spec = 0x3;
  int32_t end_mask_spec = 0x3;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x4;

  // Function outputs.
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
      input_shape, begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
      shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
      &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec));

  EXPECT_EQ(processing_shape, AsTensorShape({5, 5, 1}));
  EXPECT_EQ(final_shape, AsTensorShape({5, 5}));
  EXPECT_EQ(strides, (IntVector{2, -2, 1}));
}

TEST(ValidateStridedSliceOpTest, PartialInputShape) {
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({10, 10});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
  api::PartialShape input_shape =
      PartialShapeOrDie({api::Dim::Static(10), api::Dim::Unknown()});
  int32_t begin_mask_spec = 0x0;
  int32_t end_mask_spec = 0x0;
  int32_t ellipsis_mask = 0x0;
  int32_t new_axis_mask = 0x0;
  int32_t shrink_axis_mask = 0x0;

  // Function outputs.
  api::PartialShape processing_shape(AsTensorShape({})),
      final_shape(AsTensorShape({}));
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      /*begin_tensor=*/nullptr, &end_tensor, strides_tensor, input_shape,
      begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
      shrink_axis_mask, &processing_shape, &final_shape, &is_identity,
      &is_simple_slice, &slice_dim0, &begin, &end, &strides, &shape_spec));
  EXPECT_EQ(processing_shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Unknown()}));
  EXPECT_EQ(final_shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Unknown()}));
}

// Positive control: valid matching int64 begin, end, and strides succeed.
TEST(ValidateStridedSliceOpTest, MatchingInt64BeginEndStridesSucceeds) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int64_t>({1, 2});
  xla_serving::HostBuffer end_tensor = AsTensor<int64_t>({8, 9});
  xla_serving::HostBuffer strides_tensor = AsTensor<int64_t>({1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  EXPECT_EQ(final_shape, AsTensorShape({7, 7}));
}

// Negative regression: reject mismatched or invalid begin, end, and strides
// dtypes.
TEST(ValidateStridedSliceOpTest, RejectsMismatchedOrInvalidDtypes) {
  xla_serving::HostBuffer begin_int64 = AsTensor<int64_t>({0, 0});
  xla_serving::HostBuffer end_int32 = AsTensor<int32_t>({5, 5});
  xla_serving::HostBuffer end_int64 = AsTensor<int64_t>({5, 5});
  xla_serving::HostBuffer strides_int32 = AsTensor<int32_t>({1, 1});
  xla_serving::HostBuffer strides_float = AsTensor<float>({1.0f, 1.0f});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10});

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_int64, &end_int32, strides_int32, input_shape,
          /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
          /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
          &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin,
          &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex(
              "Expected begin and strides to have the same dtype")));

  EXPECT_THAT(
      ValidateStridedSliceOp(
          /*begin_tensor=*/nullptr, &end_int64, strides_int32, input_shape,
          /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
          /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
          &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin,
          &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex(
              "Expected end and strides to have the same dtype")));

  EXPECT_THAT(
      ValidateStridedSliceOp(
          /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_float,
          input_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
          /*ellipsis_mask=*/0, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
          &processing_shape, &final_shape, &is_identity, &is_simple_slice,
          &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("Expected strides to have dtype")));
}

TEST(ValidateStridedSliceOpTest, ZeroElementShapeAtMaxBoundSucceeds) {
  xla_serving::HostBuffer strides_tensor = AsTensor<int64_t>({1});
  xla::ifrt::Shape input_shape =
      AsTensorShape({api::PartialShape::kMaxNumElements, 0, 1});

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;

  EXPECT_OK(ValidateStridedSliceOp(
      /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
      input_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
      /*ellipsis_mask=*/1, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides));
  EXPECT_EQ(final_shape, input_shape);
}

TEST(ValidateStridedSliceOpTest, TooManyDimensionsFails) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({0, 0});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({0, 0});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
  xla::ifrt::Shape input_shape(std::vector<int64_t>(254, 1));

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, input_shape,
          /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/2,
          /*new_axis_mask=*/1, /*shrink_axis_mask=*/0, &processing_shape,
          &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin,
          &end, &strides),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             "Too many dimensions in tensor"));
}

TEST(ValidateStridedSliceOpTest, RejectsOversizedStridesWithNullBegin) {
  xla_serving::HostBuffer strides_tensor =
      AsTensor<int32_t>(std::vector<int32_t>(32, 1));
  xla::ifrt::Shape input_shape(std::vector<int64_t>(32, 2));

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;

  EXPECT_THAT(
      ValidateStridedSliceOp(
          /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
          input_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
          /*ellipsis_mask=*/0, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
          &processing_shape, &final_shape, &is_identity, &is_simple_slice,
          &slice_dim0, &begin, &end, &strides),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::ContainsRegex("Expected .* equal size tensors")));
}

TEST(ValidateStridedSliceOpTest, Allows31SparseDimsWithoutEllipsis) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>(std::vector<int32_t>(31, 0));
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>(std::vector<int32_t>(31, 1));
  xla_serving::HostBuffer strides_tensor =
      AsTensor<int32_t>(std::vector<int32_t>(31, 1));
  xla::ifrt::Shape rank31_shape(std::vector<int64_t>(31, 2));

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  EXPECT_EQ(final_shape, xla::ifrt::Shape(std::vector<int64_t>(31, 1)));
  EXPECT_EQ(shape_spec.begin_dense_mask, 0);
  EXPECT_EQ(shape_spec.end_dense_mask, 0);
  EXPECT_EQ(shape_spec.shrink_axis_dense_mask, 0);

  // With a leading new_axis, the implicit ellipsis at sparse index 31 expands
  // the 31st input dimension (index 30).
  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
      /*new_axis_mask=*/1, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  ASSERT_EQ(final_shape.dims().size(), 32);
  EXPECT_EQ(final_shape.dims()[0], 1);
  EXPECT_EQ(final_shape.dims()[30], 1);
  EXPECT_EQ(final_shape.dims()[31], 2);
  EXPECT_EQ(shape_spec.begin_dense_mask, 1 << 30);
  EXPECT_EQ(shape_spec.end_dense_mask, 1 << 30);
  EXPECT_EQ(shape_spec.shrink_axis_dense_mask, 0);
  EXPECT_EQ(shape_spec.processing_to_sparse_mapping[30], 31);

  // On a rank-32 input without shape_spec, the implicit ellipsis expands dim 31
  // without reading past the 31-element input tensors.
  xla::ifrt::Shape rank32_shape(std::vector<int64_t>(32, 2));
  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, rank32_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0,
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides));
  ASSERT_EQ(final_shape.dims().size(), 32);
  EXPECT_EQ(begin[31], 0);
  EXPECT_EQ(end[31], 2);
  EXPECT_EQ(final_shape.dims()[31], 2);

  // Accepted boundary directly below 32 when begin/end are null.
  EXPECT_OK(ValidateStridedSliceOp(
      /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
      rank31_shape, /*begin_mask_spec=*/std::numeric_limits<int32_t>::max(),
      /*end_mask_spec=*/std::numeric_limits<int32_t>::max(),
      /*ellipsis_mask=*/0, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides));
  EXPECT_EQ(final_shape, rank31_shape);
}

TEST(ValidateStridedSliceOpTest, Allows31SparseDimsWithHighBitEllipsis) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>(std::vector<int32_t>(31, 0));
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>(std::vector<int32_t>(31, 1));
  xla_serving::HostBuffer strides_tensor =
      AsTensor<int32_t>(std::vector<int32_t>(31, 1));
  xla::ifrt::Shape rank31_shape(std::vector<int64_t>(31, 2));

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  // Explicit ellipsis at bit 30.
  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/1 << 30,
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  EXPECT_EQ(final_shape.dims()[30], 2);
  EXPECT_EQ(shape_spec.begin_dense_mask, 1 << 30);
  EXPECT_EQ(shape_spec.end_dense_mask, 1 << 30);

  // Sign-bit-only ellipsis_mask (INT32_MIN) exercises the unsigned power-of-two
  // check without signed underflow on INT32_MIN - 1.
  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
      /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
      /*ellipsis_mask=*/std::numeric_limits<int32_t>::min(),
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  EXPECT_EQ(final_shape, xla::ifrt::Shape(std::vector<int64_t>(31, 1)));

  EXPECT_THAT(
      ValidateStridedSliceOp(
          &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
          /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/-1,
          /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &processing_shape,
          &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin,
          &end, &strides),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             "Multiple ellipses in slice spec not allowed"));
}

TEST(ValidateStridedSliceOpTest, PacksDenseMasksIntoShapeSpec) {
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 0, 0, 2, 3});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({8, 0, 0, 7, 0});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1, 1, 1, 1});
  xla::ifrt::Shape input_shape = AsTensorShape({10, 10, 10, 10, 10});

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  // Sparse 0 -> dense 0 (begin_mask), sparse 1 -> ellipsis (dense 1, 2),
  // sparse 2 -> new_axis, sparse 3 -> dense 3 (end_mask),
  // sparse 4 -> dense 4 (shrink_axis_mask).
  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape,
      /*begin_mask_spec=*/0x1, /*end_mask_spec=*/0x8, /*ellipsis_mask=*/0x2,
      /*new_axis_mask=*/0x4, /*shrink_axis_mask=*/0x10, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides, &shape_spec));
  EXPECT_EQ(shape_spec.begin_dense_mask, 0x7);
  EXPECT_EQ(shape_spec.end_dense_mask, 0xE);
  EXPECT_EQ(shape_spec.shrink_axis_dense_mask, 0x10);
}

TEST(ValidateStridedSliceOpTest, HighRankInputShapeRespectsShapeSpecMaskBound) {
  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;
  StridedSliceShapeSpec shape_spec;

  // Rank 31 with shape_spec: verify distinct masks up to bit 30.
  {
    xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 0, 0, 0});
    xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({2, 0, 1, 0});
    xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1, 1, 1});
    xla::ifrt::Shape rank31_shape(std::vector<int64_t>(31, 2));
    EXPECT_OK(ValidateStridedSliceOp(
        &begin_tensor, &end_tensor, strides_tensor, rank31_shape,
        /*begin_mask_spec=*/0x1, /*end_mask_spec=*/0x4, /*ellipsis_mask=*/0x2,
        /*new_axis_mask=*/0, /*shrink_axis_mask=*/0x8, &processing_shape,
        &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
        &strides, &shape_spec));
    EXPECT_EQ(shape_spec.begin_dense_mask, (1 << 29) - 1);
    EXPECT_EQ(shape_spec.end_dense_mask, ((1 << 30) - 1) & ~1);
    EXPECT_EQ(shape_spec.shrink_axis_dense_mask, 1 << 30);
  }

  // Rank 32 with shape_spec: bit 31 fits in 32-bit int32_t masks (matching TF).
  {
    xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({0, 0});
    xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({0, 0});
    xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1});
    xla::ifrt::Shape rank32_shape(std::vector<int64_t>(32, 2));
    EXPECT_OK(ValidateStridedSliceOp(
        &begin_tensor, &end_tensor, strides_tensor, rank32_shape,
        /*begin_mask_spec=*/0, /*end_mask_spec=*/0, /*ellipsis_mask=*/0x1,
        /*new_axis_mask=*/0, /*shrink_axis_mask=*/0x2, &processing_shape,
        &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
        &strides, &shape_spec));
    EXPECT_EQ(shape_spec.begin_dense_mask, std::numeric_limits<int32_t>::max());
    EXPECT_EQ(shape_spec.end_dense_mask, std::numeric_limits<int32_t>::max());
    EXPECT_EQ(shape_spec.shrink_axis_dense_mask,
              std::numeric_limits<int32_t>::min());
  }
  {
    xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1});
    xla::ifrt::Shape rank32_shape(std::vector<int64_t>(32, 2));
    EXPECT_OK(ValidateStridedSliceOp(
        /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
        rank32_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
        /*ellipsis_mask=*/1, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
        &processing_shape, &final_shape, &is_identity, &is_simple_slice,
        &slice_dim0, &begin, &end, &strides, &shape_spec));
    EXPECT_EQ(shape_spec.begin_dense_mask, -1);
    EXPECT_EQ(shape_spec.end_dense_mask, -1);
    EXPECT_EQ(shape_spec.shrink_axis_dense_mask, 0);
  }

  // Rank 33 succeeds without shape_spec and fails with shape_spec.
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1});
  xla::ifrt::Shape rank33_shape(std::vector<int64_t>(33, 2));
  EXPECT_OK(ValidateStridedSliceOp(
      /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
      rank33_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
      /*ellipsis_mask=*/1, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
      &processing_shape, &final_shape, &is_identity, &is_simple_slice,
      &slice_dim0, &begin, &end, &strides));
  EXPECT_EQ(final_shape, rank33_shape);

  EXPECT_THAT(
      ValidateStridedSliceOp(
          /*begin_tensor=*/nullptr, /*end_tensor=*/nullptr, strides_tensor,
          rank33_shape, /*begin_mask_spec=*/0, /*end_mask_spec=*/0,
          /*ellipsis_mask=*/1, /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
          &processing_shape, &final_shape, &is_identity, &is_simple_slice,
          &slice_dim0, &begin, &end, &strides, &shape_spec),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr(
              "Too many dimensions for 32-bit strided slice mask: 33")));
}

TEST(ValidateStridedSliceOpTest, HighRankDenseMasksStayIndependentPast32Dims) {
  std::vector<int64_t> dims(35, 1);
  dims[0] = 5;
  dims[1] = 3;
  dims[2] = 4;
  dims[32] = 6;
  dims[33] = 7;
  dims[34] = 8;
  xla::ifrt::Shape input_shape(dims);

  // Sparse 0 -> dense 0 (unmasked), sparse 1 -> ellipsis (dense 1..31),
  // sparse 2 -> dense 32 (begin_mask), sparse 3 -> dense 33 (end_mask),
  // sparse 4 -> dense 34 (shrink_axis_mask).
  xla_serving::HostBuffer begin_tensor = AsTensor<int32_t>({1, 0, 2, 2, -1});
  xla_serving::HostBuffer end_tensor = AsTensor<int32_t>({4, 0, 5, 5, 0});
  xla_serving::HostBuffer strides_tensor = AsTensor<int32_t>({1, 1, 1, 1, 1});

  xla::ifrt::Shape processing_shape({}), final_shape({});
  bool is_identity, is_simple_slice, slice_dim0;
  IntVector begin, end, strides;

  EXPECT_OK(ValidateStridedSliceOp(
      &begin_tensor, &end_tensor, strides_tensor, input_shape,
      /*begin_mask_spec=*/0x4, /*end_mask_spec=*/0x8, /*ellipsis_mask=*/0x2,
      /*new_axis_mask=*/0, /*shrink_axis_mask=*/0x10, &processing_shape,
      &final_shape, &is_identity, &is_simple_slice, &slice_dim0, &begin, &end,
      &strides));
  ASSERT_EQ(processing_shape.dims().size(), 35);
  ASSERT_EQ(final_shape.dims().size(), 34);
  EXPECT_EQ(begin[0], 1);
  EXPECT_EQ(end[0], 4);
  EXPECT_EQ(final_shape.dims()[0], 3);
  EXPECT_EQ(final_shape.dims()[1], 3);
  EXPECT_EQ(final_shape.dims()[2], 4);
  EXPECT_EQ(begin[32], 0);
  EXPECT_EQ(end[32], 5);
  EXPECT_EQ(final_shape.dims()[32], 5);
  EXPECT_EQ(begin[33], 2);
  EXPECT_EQ(end[33], 7);
  EXPECT_EQ(final_shape.dims()[33], 5);
  EXPECT_EQ(begin[34], 7);
  EXPECT_EQ(end[34], 8);
  EXPECT_EQ(processing_shape.dims()[34], 1);
  EXPECT_FALSE(is_identity);
  EXPECT_TRUE(is_simple_slice);
  EXPECT_FALSE(slice_dim0);
}

}  // namespace
}  // namespace xla_serving::data::kernel
