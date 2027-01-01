// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "data/kernels/bucket_pad/bucket_pad_transform.h"  // from @xla_serving

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/bucket_pad/bucket_pad_transform.pb.h"  // from @xla_serving
#include "data/processor/cc/api/shape.h"  // from @xla_serving
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "data/processor/cc/api/value.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/processor/cc/utils/default_value.pb.h"  // from @xla_serving
#include "data/processor/proto/transform_config.pb.h"  // from @xla_serving
#include "data/test_utils/shape.h"  // from @xla_serving
#include "data/test_utils/status_macros.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/tsl/lib/monitoring/cell_reader.h"  // from @xla
#include "xla/tsl/lib/monitoring/test_utils.h"  // from @xla

namespace xla_serving::data::composite::transforms {
namespace {

using ::absl_testing::StatusIs;
using ::xla_serving::data::test_utils::PartialShapeOrDie;
using ::tsl::monitoring::testing::CellReader;
using ::tsl::monitoring::testing::Histogram;

TEST(BucketPadTransformTest, Basic2DPadSuccess) {
  // Buckets: [4, 8, 16]. Input shape: [2, 3] -> Expect: [2, 4]
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8, 16}, /*axis=*/1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                        xla::ifrt::Shape({2, 3}));
  float* in_ptr = static_cast<float*>(input.base());
  in_ptr[0] = 1.0f;
  in_ptr[1] = 2.0f;
  in_ptr[2] = 3.0f;
  in_ptr[3] = 4.0f;
  in_ptr[4] = 5.0f;
  in_ptr[5] = 6.0f;

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));

  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{2, 4}));
  const float* out_ptr = static_cast<const float*>(output.base());

  // Row 0
  EXPECT_FLOAT_EQ(out_ptr[0], 1.0f);
  EXPECT_FLOAT_EQ(out_ptr[1], 2.0f);
  EXPECT_FLOAT_EQ(out_ptr[2], 3.0f);
  EXPECT_FLOAT_EQ(out_ptr[3], 0.0f);  // Padded

  // Row 1
  EXPECT_FLOAT_EQ(out_ptr[4], 4.0f);
  EXPECT_FLOAT_EQ(out_ptr[5], 5.0f);
  EXPECT_FLOAT_EQ(out_ptr[6], 6.0f);
  EXPECT_FLOAT_EQ(out_ptr[7], 0.0f);  // Padded
}

TEST(BucketPadTransformTest, ExactBucketHitNoExtraPadding) {
  // Input shape: [2, 4] matching bucket 4 exactly
  ASSERT_OK_AND_ASSIGN(auto transform,
                       BucketPadTransform::Create(
                           /*target_dimensions=*/{4, 8, 16}, /*axis=*/-1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({2, 4}));
  int32_t* in_ptr = static_cast<int32_t*>(input.base());
  for (int i = 0; i < 8; ++i) {
    in_ptr[i] = i + 10;
  }

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));

  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{2, 4}));
  const int32_t* out_ptr = static_cast<const int32_t*>(output.base());
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(out_ptr[i], i + 10);
  }
}

TEST(BucketPadTransformTest, CustomPadValue) {
  utils::DefaultValue pad_val_proto;
  pad_val_proto.set_float_value(-1.0f);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       BucketPadTransform::Create(/*target_dimensions=*/{5},
                                                  /*axis=*/1, pad_val_proto));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                        xla::ifrt::Shape({1, 2}));
  float* in_ptr = static_cast<float*>(input.base());
  in_ptr[0] = 7.0f;
  in_ptr[1] = 8.0f;

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));

  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{1, 5}));
  const float* out_ptr = static_cast<const float*>(output.base());
  EXPECT_FLOAT_EQ(out_ptr[0], 7.0f);
  EXPECT_FLOAT_EQ(out_ptr[1], 8.0f);
  EXPECT_FLOAT_EQ(out_ptr[2], -1.0f);
  EXPECT_FLOAT_EQ(out_ptr[3], -1.0f);
  EXPECT_FLOAT_EQ(out_ptr[4], -1.0f);
}

TEST(BucketPadTransformTest, ExceedsMaxBucketFails) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                        xla::ifrt::Shape({1, 10}));

  EXPECT_THAT((*transform)(input),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, HigherRank3DTensor) {
  // Input: [2, 3, 2] padded along axis=1 with buckets [4, 6] -> Output: [2, 4,
  // 2]
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 6}, /*axis=*/1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({2, 3, 2}));
  int32_t* in_ptr = static_cast<int32_t*>(input.base());
  for (int i = 0; i < 12; ++i) {
    in_ptr[i] = i + 1;
  }

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));

  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{2, 4, 2}));
  const int32_t* out_ptr = static_cast<const int32_t*>(output.base());

  // Batch 0: rows 0, 1, 2 copied; row 3 is zero-padded
  EXPECT_EQ(out_ptr[0], 1);
  EXPECT_EQ(out_ptr[1], 2);
  EXPECT_EQ(out_ptr[2], 3);
  EXPECT_EQ(out_ptr[3], 4);
  EXPECT_EQ(out_ptr[4], 5);
  EXPECT_EQ(out_ptr[5], 6);
  EXPECT_EQ(out_ptr[6], 0);
  EXPECT_EQ(out_ptr[7], 0);  // Padded row

  // Batch 1: rows 0, 1, 2 copied; row 3 is zero-padded
  EXPECT_EQ(out_ptr[8], 7);
  EXPECT_EQ(out_ptr[9], 8);
  EXPECT_EQ(out_ptr[10], 9);
  EXPECT_EQ(out_ptr[11], 10);
  EXPECT_EQ(out_ptr[12], 11);
  EXPECT_EQ(out_ptr[13], 12);
  EXPECT_EQ(out_ptr[14], 0);
  EXPECT_EQ(out_ptr[15], 0);  // Padded row
}

TEST(BucketPadTransformTest, SerializationAndDeserialization) {
  ASSERT_OK_AND_ASSIGN(
      auto orig, BucketPadTransform::Create(/*target_dimensions=*/{16, 32, 64},
                                            /*axis=*/1));

  ASSERT_OK_AND_ASSIGN(auto proto_config, orig->ToProto());
  EXPECT_EQ(proto_config.op_name(), "BucketPadTransform");

  ASSERT_OK_AND_ASSIGN(
      auto deserialized_base,
      TransformBase::FromProto(proto_config, /*resources=*/{}));
  auto* deserialized =
      dynamic_cast<BucketPadTransform*>(deserialized_base.get());
  ASSERT_NE(deserialized, nullptr);

  EXPECT_EQ(deserialized->target_dimensions(),
            (std::vector<int64_t>{16, 32, 64}));
  EXPECT_EQ(deserialized->axis(), 1);
}

TEST(BucketPadTransformTest, ShapeInference) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16, 32}, /*axis=*/1));

  api::ShapeInferenceContext context;
  const api::HostBufferSpec in_spec{xla::ifrt::DType(xla::ifrt::DType::kF32),
                                    xla::ifrt::Shape({64, 10})};
  std::vector<api::ShapeInferenceValue> inputs = {
      api::ShapeInferenceValue(in_spec)};
  context.inputs = absl::MakeConstSpan(inputs);

  ASSERT_OK(transform->PropagateSignature(context));
  ASSERT_EQ(context.outputs.size(), 1);
  EXPECT_TRUE(context.outputs[0].IsSpec());
  EXPECT_EQ(context.outputs[0].spec().shape, xla::ifrt::Shape({64, 16}));
}

// Propagates the signature of `transform` for an f32 input of shape `shape`.
absl::StatusOr<api::HostBufferSpec> PropagateShape(
    const BucketPadTransform& transform, const api::PartialShape& shape) {
  const std::vector<api::ShapeInferenceValue> inputs = {
      api::HostBufferSpec{xla::ifrt::DType(xla::ifrt::DType::kF32), shape}};
  api::ShapeInferenceContext context;
  context.inputs = absl::MakeConstSpan(inputs);
  if (absl::Status status = transform.PropagateSignature(context);
      !status.ok()) {
    return status;
  }
  if (context.outputs.size() != 1 || !context.outputs[0].IsSpec()) {
    return absl::InternalError("Expected a single spec as output.");
  }
  return context.outputs[0].spec();
}

TEST(BucketPadTransformTest, ShapeInferenceWithUnknownPaddedDimension) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16, 32}, /*axis=*/1));

  ASSERT_OK_AND_ASSIGN(
      api::HostBufferSpec out_spec,
      PropagateShape(*transform, PartialShapeOrDie({api::Dim::Static(64),
                                                    api::Dim::Unknown()})));
  EXPECT_EQ(out_spec.dtype, xla::ifrt::DType(xla::ifrt::DType::kF32));
  EXPECT_EQ(out_spec.shape,
            PartialShapeOrDie({api::Dim::Static(64), api::Dim::Unknown()}));
}

TEST(BucketPadTransformTest, ShapeInferenceForwardsUnknownUnpaddedDimension) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16, 32}, /*axis=*/-1));

  ASSERT_OK_AND_ASSIGN(
      api::HostBufferSpec out_spec,
      PropagateShape(*transform, PartialShapeOrDie({api::Dim::Unknown(),
                                                    api::Dim::Static(10)})));
  EXPECT_EQ(out_spec.shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(16)}));
}

TEST(BucketPadTransformTest, ShapeInferenceBeyondLargestBucketIsUnknown) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16, 32}, /*axis=*/1));

  ASSERT_OK_AND_ASSIGN(api::HostBufferSpec out_spec,
                       PropagateShape(*transform, xla::ifrt::Shape({64, 40})));
  EXPECT_EQ(out_spec.shape,
            PartialShapeOrDie({api::Dim::Static(64), api::Dim::Unknown()}));
}

TEST(BucketPadTransformTest, ShapeInferenceZeroPaddedDimResolvesToFirstBucket) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16, 32}, /*axis=*/1));

  ASSERT_OK_AND_ASSIGN(api::HostBufferSpec out_spec,
                       PropagateShape(*transform, xla::ifrt::Shape({64, 0})));
  EXPECT_EQ(out_spec.shape, xla::ifrt::Shape({64, 16}));

  // Dynamic PartialShape with unknown outer dim and zero padded axis dim:
  // [?, 0, 4] -> [?, 16, 4].
  ASSERT_OK_AND_ASSIGN(
      api::HostBufferSpec rank3_spec,
      PropagateShape(*transform,
                     PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(0),
                                        api::Dim::Static(4)})));
  EXPECT_EQ(rank3_spec.shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(16),
                               api::Dim::Static(4)}));

  // Resolving a static 0 to bucket 16 must reject shapes whose known product
  // exceeds the PartialShape bound ([2^55, 0] -> [2^55, 16] = 2^59).
  EXPECT_THAT(
      PropagateShape(*transform,
                     PartialShapeOrDie({api::Dim::Static(int64_t{1} << 55),
                                        api::Dim::Static(0)})),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, ShapeInferenceForwardsScalar) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16}, /*axis=*/0));

  ASSERT_OK_AND_ASSIGN(
      api::HostBufferSpec out_spec,
      PropagateShape(*transform, api::PartialShape(xla::ifrt::Shape({}))));
  EXPECT_EQ(out_spec.shape, api::PartialShape(xla::ifrt::Shape({})));
}

TEST(BucketPadTransformTest, RejectInvalidDimensions) {
  EXPECT_THAT(BucketPadTransform::Create(/*target_dimensions=*/{}, /*axis=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      BucketPadTransform::Create(/*target_dimensions=*/{-1, 16}, /*axis=*/0),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      BucketPadTransform::Create(/*target_dimensions=*/{0, 16}, /*axis=*/0),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, RejectScalarTensor) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/0));

  xla_serving::HostBuffer scalar_input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                               xla::ifrt::Shape({}));
  EXPECT_THAT((*transform)(scalar_input),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, RejectOutOfBoundsAxis) {
  ASSERT_OK_AND_ASSIGN(
      auto transform_pos,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/3));
  ASSERT_OK_AND_ASSIGN(
      auto transform_neg,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/-4));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                        xla::ifrt::Shape({2, 3}));
  EXPECT_THAT((*transform_pos)(input),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((*transform_neg)(input),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, ExecuteContextSuccessAndErrorHandling) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/1));

  // Invalid: Empty inputs
  api::ExecuteContext empty_context;
  EXPECT_THAT(transform->Execute(empty_context),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Invalid: Multiple inputs
  xla_serving::HostBuffer input1(xla::ifrt::DType(xla::ifrt::DType::kF32),
                         xla::ifrt::Shape({1, 2}));
  xla_serving::HostBuffer input2(xla::ifrt::DType(xla::ifrt::DType::kF32),
                         xla::ifrt::Shape({1, 2}));
  std::vector<api::Value> multi_inputs;
  multi_inputs.push_back(api::Value(std::move(input1)));
  multi_inputs.push_back(api::Value(std::move(input2)));
  api::ExecuteContext multi_context;
  multi_context.inputs = absl::MakeConstSpan(multi_inputs);
  EXPECT_THAT(transform->Execute(multi_context),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Valid: Exactly 1 input
  xla_serving::HostBuffer valid_input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                              xla::ifrt::Shape({1, 2}));
  float* valid_ptr = static_cast<float*>(valid_input.base());
  valid_ptr[0] = 5.0f;
  valid_ptr[1] = 6.0f;

  std::vector<api::Value> valid_inputs;
  valid_inputs.push_back(api::Value(std::move(valid_input)));
  api::ExecuteContext valid_context;
  valid_context.inputs = absl::MakeConstSpan(valid_inputs);
  ASSERT_OK(transform->Execute(valid_context));
  ASSERT_EQ(valid_context.outputs.size(), 1);
  const auto& out_buf = valid_context.outputs[0].Get<xla_serving::HostBuffer>();
  EXPECT_EQ(out_buf.shape().dims(), (std::vector<int64_t>{1, 4}));
}

TEST(BucketPadTransformTest, ConfigUnpackError) {
  ::xla_serving::data::composite::TransformConfig invalid_config;
  invalid_config.set_op_name("BucketPadTransform");
  EXPECT_THAT(TransformBase::FromProto(invalid_config, /*resources=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, Float64Support) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kF64),
                        xla::ifrt::Shape({1, 2}));
  double* in_ptr = static_cast<double*>(input.base());
  in_ptr[0] = 3.14159;
  in_ptr[1] = 2.71828;

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));
  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{1, 4}));
  const double* out_ptr = static_cast<const double*>(output.base());
  EXPECT_DOUBLE_EQ(out_ptr[0], 3.14159);
  EXPECT_DOUBLE_EQ(out_ptr[1], 2.71828);
  EXPECT_DOUBLE_EQ(out_ptr[2], 0.0);
  EXPECT_DOUBLE_EQ(out_ptr[3], 0.0);
}

TEST(BucketPadTransformTest, Int64Support) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4}, /*axis=*/1));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kS64),
                        xla::ifrt::Shape({1, 2}));
  int64_t* in_ptr = static_cast<int64_t*>(input.base());
  in_ptr[0] = 100000000000LL;
  in_ptr[1] = 200000000000LL;

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));
  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{1, 4}));
  const int64_t* out_ptr = static_cast<const int64_t*>(output.base());
  EXPECT_EQ(out_ptr[0], 100000000000LL);
  EXPECT_EQ(out_ptr[1], 200000000000LL);
  EXPECT_EQ(out_ptr[2], 0LL);
  EXPECT_EQ(out_ptr[3], 0LL);
}

TEST(BucketPadTransformTest, UnsignedIntTypesSupport) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{3}, /*axis=*/1));

  // Uint32
  xla_serving::HostBuffer input_u32(xla::ifrt::DType(xla::ifrt::DType::kU32),
                            xla::ifrt::Shape({1, 2}));
  uint32_t* u32_ptr = static_cast<uint32_t*>(input_u32.base());
  u32_ptr[0] = 42;
  u32_ptr[1] = 99;
  ASSERT_OK_AND_ASSIGN(auto out_u32, (*transform)(input_u32));
  const uint32_t* out_u32_ptr = static_cast<const uint32_t*>(out_u32.base());
  EXPECT_EQ(out_u32_ptr[0], 42);
  EXPECT_EQ(out_u32_ptr[1], 99);
  EXPECT_EQ(out_u32_ptr[2], 0);

  // Uint64
  xla_serving::HostBuffer input_u64(xla::ifrt::DType(xla::ifrt::DType::kU64),
                            xla::ifrt::Shape({1, 2}));
  uint64_t* u64_ptr = static_cast<uint64_t*>(input_u64.base());
  u64_ptr[0] = 123456789012345ULL;
  u64_ptr[1] = 987654321098765ULL;
  ASSERT_OK_AND_ASSIGN(auto out_u64, (*transform)(input_u64));
  const uint64_t* out_u64_ptr = static_cast<const uint64_t*>(out_u64.base());
  EXPECT_EQ(out_u64_ptr[0], 123456789012345ULL);
  EXPECT_EQ(out_u64_ptr[1], 987654321098765ULL);
  EXPECT_EQ(out_u64_ptr[2], 0ULL);
}

TEST(BucketPadTransformTest, Int8AndUint8Support) {
  utils::DefaultValue pad_val;
  pad_val.set_int_value(7);
  ASSERT_OK_AND_ASSIGN(auto transform,
                       BucketPadTransform::Create(/*target_dimensions=*/{3},
                                                  /*axis=*/1, pad_val));

  // Int8
  xla_serving::HostBuffer input_s8(xla::ifrt::DType(xla::ifrt::DType::kS8),
                           xla::ifrt::Shape({1, 1}));
  int8_t* s8_ptr = static_cast<int8_t*>(input_s8.base());
  s8_ptr[0] = -12;
  ASSERT_OK_AND_ASSIGN(auto out_s8, (*transform)(input_s8));
  const int8_t* out_s8_ptr = static_cast<const int8_t*>(out_s8.base());
  EXPECT_EQ(out_s8_ptr[0], -12);
  EXPECT_EQ(out_s8_ptr[1], 7);
  EXPECT_EQ(out_s8_ptr[2], 7);

  // Uint8
  xla_serving::HostBuffer input_u8(xla::ifrt::DType(xla::ifrt::DType::kU8),
                           xla::ifrt::Shape({1, 1}));
  uint8_t* u8_ptr = static_cast<uint8_t*>(input_u8.base());
  u8_ptr[0] = 200;
  ASSERT_OK_AND_ASSIGN(auto out_u8, (*transform)(input_u8));
  const uint8_t* out_u8_ptr = static_cast<const uint8_t*>(out_u8.base());
  EXPECT_EQ(out_u8_ptr[0], 200);
  EXPECT_EQ(out_u8_ptr[1], 7);
  EXPECT_EQ(out_u8_ptr[2], 7);
}

TEST(BucketPadTransformTest, BoolPredSupport) {
  utils::DefaultValue pad_val;
  pad_val.set_bool_value(true);
  ASSERT_OK_AND_ASSIGN(auto transform,
                       BucketPadTransform::Create(/*target_dimensions=*/{3},
                                                  /*axis=*/1, pad_val));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kPred),
                        xla::ifrt::Shape({1, 1}));
  bool* in_ptr = static_cast<bool*>(input.base());
  in_ptr[0] = false;

  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));
  const bool* out_ptr = static_cast<const bool*>(output.base());
  EXPECT_EQ(out_ptr[0], false);
  EXPECT_EQ(out_ptr[1], true);
  EXPECT_EQ(out_ptr[2], true);
}

TEST(BucketPadTransformTest, ZeroDimRank3AllEmptyCandidateBatch) {
  // All-empty candidate batch [B=2, C=0, M=3] -> [2, 4, 3] filled with
  // pad_value.
  utils::DefaultValue pad_val;
  pad_val.set_int_value(-7);
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8, 16}, /*axis=*/1,
                                 pad_val));

  xla_serving::HostBuffer input(xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({2, 0, 3}));
  ASSERT_OK_AND_ASSIGN(auto output, (*transform)(input));
  EXPECT_EQ(output.shape().dims(), (std::vector<int64_t>{2, 4, 3}));
  const int32_t* out_ptr = static_cast<const int32_t*>(output.base());
  for (int i = 0; i < 2 * 4 * 3; ++i) {
    EXPECT_EQ(out_ptr[i], -7) << "at index " << i;
  }

  // Trailing-axis (inner_size == 1) zero-dim input [3, 0] -> [3, 4].
  utils::DefaultValue float_pad;
  float_pad.set_float_value(2.5f);
  ASSERT_OK_AND_ASSIGN(
      auto tail_transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/-1,
                                 float_pad));
  xla_serving::HostBuffer tail_input(xla::ifrt::DType(xla::ifrt::DType::kF32),
                             xla::ifrt::Shape({3, 0}));
  ASSERT_OK_AND_ASSIGN(auto tail_out, (*tail_transform)(tail_input));
  EXPECT_EQ(tail_out.shape().dims(), (std::vector<int64_t>{3, 4}));
  const float* tail_ptr = static_cast<const float*>(tail_out.base());
  for (int i = 0; i < 12; ++i) {
    EXPECT_FLOAT_EQ(tail_ptr[i], 2.5f) << "at index " << i;
  }
}

TEST(BucketPadTransformTest, EmptyBatchOuterDimZeroSucceeds) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/1));

  // [B=0, C=0, M=3] -> [0, 4, 3]
  xla_serving::HostBuffer empty_both(xla::ifrt::DType(xla::ifrt::DType::kF32),
                             xla::ifrt::Shape({0, 0, 3}));
  ASSERT_OK_AND_ASSIGN(auto out_both, (*transform)(empty_both));
  EXPECT_EQ(out_both.shape().dims(), (std::vector<int64_t>{0, 4, 3}));
  EXPECT_EQ(out_both.shape().num_elements(), 0);

  // [B=0, C=3, M=3] -> [0, 4, 3]
  xla_serving::HostBuffer empty_batch(xla::ifrt::DType(xla::ifrt::DType::kF32),
                              xla::ifrt::Shape({0, 3, 3}));
  ASSERT_OK_AND_ASSIGN(auto out_batch, (*transform)(empty_batch));
  EXPECT_EQ(out_batch.shape().dims(), (std::vector<int64_t>{0, 4, 3}));
  EXPECT_EQ(out_batch.shape().num_elements(), 0);
}

TEST(BucketPadTransformTest, InnerDimZeroSucceeds) {
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/1));

  // [B=2, C=3, M=0] -> [2, 4, 0]
  xla_serving::HostBuffer empty_inner(xla::ifrt::DType(xla::ifrt::DType::kF32),
                              xla::ifrt::Shape({2, 3, 0}));
  ASSERT_OK_AND_ASSIGN(auto out_inner, (*transform)(empty_inner));
  EXPECT_EQ(out_inner.shape().dims(), (std::vector<int64_t>{2, 4, 0}));
  EXPECT_EQ(out_inner.shape().num_elements(), 0);

  // [B=2, C=0, M=0] -> [2, 4, 0]
  xla_serving::HostBuffer empty_pad_and_inner(xla::ifrt::DType(xla::ifrt::DType::kF32),
                                      xla::ifrt::Shape({2, 0, 0}));
  ASSERT_OK_AND_ASSIGN(auto out_both, (*transform)(empty_pad_and_inner));
  EXPECT_EQ(out_both.shape().dims(), (std::vector<int64_t>{2, 4, 0}));
  EXPECT_EQ(out_both.shape().num_elements(), 0);
}

TEST(BucketPadTransformTest, MetricNameSerializationRoundTrip) {
  utils::DefaultValue pad_val;
  pad_val.set_int_value(0);
  ASSERT_OK_AND_ASSIGN(
      auto orig,
      BucketPadTransform::Create(/*target_dimensions=*/{8, 16, 32}, /*axis=*/1,
                                 pad_val, /*metric_name=*/"candidate_items"));
  EXPECT_EQ(orig->metric_name(), "candidate_items");

  ASSERT_OK_AND_ASSIGN(auto proto_config, orig->ToProto());
  BucketPadArgs unpacked;
  ASSERT_TRUE(proto_config.detail().UnpackTo(&unpacked));
  EXPECT_EQ(unpacked.metric_name(), "candidate_items");

  ASSERT_OK_AND_ASSIGN(
      auto deserialized_base,
      TransformBase::FromProto(proto_config, /*resources=*/{}));
  auto* deserialized =
      dynamic_cast<BucketPadTransform*>(deserialized_base.get());
  ASSERT_NE(deserialized, nullptr);
  EXPECT_EQ(deserialized->metric_name(), "candidate_items");
  EXPECT_EQ(deserialized->target_dimensions(),
            (std::vector<int64_t>{8, 16, 32}));
  EXPECT_EQ(deserialized->axis(), 1);
  EXPECT_EQ(orig->DebugName(),
            "BucketPadTransform(axis=1, target_dims_count=3, "
            "metric_name=candidate_items)");

  ASSERT_OK_AND_ASSIGN(auto unnamed, BucketPadTransform::Create(
                                         /*target_dimensions=*/{8, 16, 32},
                                         /*axis=*/1));
  EXPECT_EQ(unnamed->DebugName(),
            "BucketPadTransform(axis=1, target_dims_count=3)");
}

TEST(BucketPadTransformTest, MonitoringMetricsZeroDimAndPostSelectionFailure) {
  CellReader<Histogram> pre_pad_reader(
      "/xla_serving/data/bucket_pad/pre_pad_dim");
  CellReader<int64_t> selected_bucket_reader(
      "/xla_serving/data/bucket_pad/selected_bucket_count");
  CellReader<int64_t> padding_overhead_reader(
      "/xla_serving/data/bucket_pad/padding_overhead_elements");
  CellReader<int64_t> overflow_reader(
      "/xla_serving/data/bucket_pad/overflow_error_count");

  constexpr char kMetric[] = "test_bucket_pad_edge_metrics";
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 16}, /*axis=*/1,
                                 /*pad_value=*/{}, /*metric_name=*/kMetric));

  // Zero outer/inner dims succeed, increment selected_bucket_count, and add 0
  // padding overhead elements.
  xla_serving::HostBuffer zero_outer(xla::ifrt::DType(xla::ifrt::DType::kF32),
                             xla::ifrt::Shape({0, 2, 3}));
  ASSERT_OK((*transform)(zero_outer).status());
  xla_serving::HostBuffer zero_inner(xla::ifrt::DType(xla::ifrt::DType::kF32),
                             xla::ifrt::Shape({2, 3, 0}));
  ASSERT_OK((*transform)(zero_inner).status());

  // Post-selection failure (unsupported dtype) records pre_pad_dim without
  // incrementing selected_bucket_count, padding_overhead_elements, or overflow.
  xla_serving::HostBuffer unsupported_dtype(xla::ifrt::DType(xla::ifrt::DType::kF16),
                                    xla::ifrt::Shape({1, 5, 2}));
  EXPECT_THAT((*transform)(unsupported_dtype),
              StatusIs(absl::StatusCode::kUnimplemented));

  // Post-selection failure (ShapeUtils::MakeShape bound) similarly leaves
  // bucket and overflow counters untouched.
  ASSERT_OK_AND_ASSIGN(
      xla_serving::HostBuffer oversized_zero_dim,
      xla_serving::HostBuffer::Create(xla::ifrt::DType(xla::ifrt::DType::kF32),
                              xla::ifrt::Shape({0, 1, int64_t{1} << 55})));
  EXPECT_THAT((*transform)(oversized_zero_dim),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Histogram pre_pad_hist = pre_pad_reader.Delta(kMetric);
  EXPECT_DOUBLE_EQ(pre_pad_hist.num(), 4.0);
  EXPECT_DOUBLE_EQ(pre_pad_hist.sum(), 11.0);  // 2 + 3 + 5 + 1
  EXPECT_EQ(selected_bucket_reader.Delta(kMetric, "4"), 2);
  EXPECT_EQ(selected_bucket_reader.Delta(kMetric, "16"), 0);
  EXPECT_EQ(padding_overhead_reader.Delta(kMetric, "4"), 0);
  EXPECT_EQ(padding_overhead_reader.Delta(kMetric, "16"), 0);
  EXPECT_EQ(overflow_reader.Delta(kMetric), 0);
}

TEST(BucketPadTransformTest, MonitoringMetricsRecordedWhenMetricNameSet) {
  CellReader<Histogram> pre_pad_reader(
      "/xla_serving/data/bucket_pad/pre_pad_dim");
  CellReader<int64_t> selected_bucket_reader(
      "/xla_serving/data/bucket_pad/selected_bucket_count");
  CellReader<int64_t> padding_overhead_reader(
      "/xla_serving/data/bucket_pad/padding_overhead_elements");
  CellReader<int64_t> overflow_reader(
      "/xla_serving/data/bucket_pad/overflow_error_count");

  constexpr char kMetric[] = "test_bucket_pad_metrics";
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/1,
                                 /*pad_value=*/{}, /*metric_name=*/kMetric));

  // Call 1: [2, 3, 2] -> [2, 4, 2], pre_pad_dim=3, bucket=4,
  // overhead=2*(4-3)*2=4.
  xla_serving::HostBuffer in1(xla::ifrt::DType(xla::ifrt::DType::kS32),
                      xla::ifrt::Shape({2, 3, 2}));
  ASSERT_OK((*transform)(in1).status());

  // Call 2: [2, 0, 2] -> [2, 4, 2], pre_pad_dim=0, bucket=4,
  // overhead=2*(4-0)*2=16.
  xla_serving::HostBuffer in2(xla::ifrt::DType(xla::ifrt::DType::kS32),
                      xla::ifrt::Shape({2, 0, 2}));
  ASSERT_OK((*transform)(in2).status());

  // Call 3: [1, 6, 2] -> [1, 8, 2], pre_pad_dim=6, bucket=8,
  // overhead=1*(8-6)*2=4.
  xla_serving::HostBuffer in3(xla::ifrt::DType(xla::ifrt::DType::kS32),
                      xla::ifrt::Shape({1, 6, 2}));
  ASSERT_OK((*transform)(in3).status());

  // Call 4: [1, 10, 2] -> overflow error! pre_pad_dim=10 recorded, overflow+=1.
  xla_serving::HostBuffer in_overflow(xla::ifrt::DType(xla::ifrt::DType::kS32),
                              xla::ifrt::Shape({1, 10, 2}));
  EXPECT_THAT((*transform)(in_overflow),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Histogram pre_pad_hist = pre_pad_reader.Delta(kMetric);
  EXPECT_DOUBLE_EQ(pre_pad_hist.num(), 4.0);
  EXPECT_DOUBLE_EQ(pre_pad_hist.sum(), 19.0);  // 3 + 0 + 6 + 10

  EXPECT_EQ(selected_bucket_reader.Delta(kMetric, "4"), 2);
  EXPECT_EQ(selected_bucket_reader.Delta(kMetric, "8"), 1);
  EXPECT_EQ(padding_overhead_reader.Delta(kMetric, "4"), 20);  // 4 + 16
  EXPECT_EQ(padding_overhead_reader.Delta(kMetric, "8"), 4);
  EXPECT_EQ(overflow_reader.Delta(kMetric), 1);

  // Empty metric_name must not record any metrics under "".
  ASSERT_OK_AND_ASSIGN(
      auto silent_transform,
      BucketPadTransform::Create(/*target_dimensions=*/{4, 8}, /*axis=*/1));
  ASSERT_OK((*silent_transform)(in1).status());
  EXPECT_THAT((*silent_transform)(in_overflow),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_DOUBLE_EQ(pre_pad_reader.Delta("").num(), 0.0);
  EXPECT_EQ(selected_bucket_reader.Delta("", "4"), 0);
  EXPECT_EQ(padding_overhead_reader.Delta("", "4"), 0);
  EXPECT_EQ(overflow_reader.Delta(""), 0);
}

TEST(BucketPadTransformTest, RejectsOversizedOutputShapeWithZeroDim) {
  // Non-zero product of output dims [0, 16, 2^55] exceeds the shape element
  // bound even though dim 0 is zero; ShapeUtils::MakeShape must return an
  // error instead of crashing.
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16}, /*axis=*/1));
  ASSERT_OK_AND_ASSIGN(
      xla_serving::HostBuffer input,
      xla_serving::HostBuffer::Create(
          xla::ifrt::DType(xla::ifrt::DType::kF32),
          xla::ifrt::Shape({0, 1, int64_t{1} << 55})));
  EXPECT_THAT((*transform)(input),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BucketPadTransformTest, RejectsOutputExceedingHostBufferMaxElements) {
  // Valid empty input [0, 2^31] padded on axis 0 to bucket 16 produces
  // [16, 2^31] = 2^35 elements, exceeding the HostBuffer element limit;
  // HostBuffer::Create must return an error instead of crashing.
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      BucketPadTransform::Create(/*target_dimensions=*/{16}, /*axis=*/0));
  ASSERT_OK_AND_ASSIGN(
      xla_serving::HostBuffer input,
      xla_serving::HostBuffer::Create(
          xla::ifrt::DType(xla::ifrt::DType::kF32),
          xla::ifrt::Shape({0, int64_t{1} << 31})));
  EXPECT_THAT((*transform)(input),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla_serving::data::composite::transforms
