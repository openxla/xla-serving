/* Copyright 2026 Google LLC. All Rights Reserved.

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

#include "data/kernels/fixed_host_buffer_transform.h"  // from @xla_serving

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/kernels/host_buffer_transform.h"  // from @xla_serving
#include "data/kernels/test_utils.h"  // from @xla_serving
#include "data/processor/cc/api/registry.h"  // from @xla_serving
#include "data/processor/cc/core/transform_registry.h"  // from @xla_serving
#include "data/processor/proto/transform_config.pb.h"  // from @xla_serving
#include "data/test_utils/shape.h"  // from @xla_serving
#include "data/test_utils/status_macros.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/host_buffer_matcher.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {
namespace {

using ::absl_testing::StatusIs;
using ::xla_serving::data::composite::TransformConfig;
using ::xla_serving::data::composite::core::InputConstraint;
using ::xla_serving::data::test_utils::PartialShapeOrDie;
using ::testing::HasSubstr;
using ::xla::ifrt::DType;
using ::xla::ifrt::Shape;

// Fixed 3-input, 1-output test transform exercising `StaticInputConstraints`
// and `ValidateDTypes`:
//   - input 0 ("lhs"): int32 or int64 (same dtype as "rhs" via ValidateDTypes)
//   - input 1 ("rhs"): int32 or int64, expected_shape = [?, 2]
//   - input 2 ("scale"): int32 scalar (`expected_shape = {}`)
class TestFixedTransform
    : public FixedHostBufferTransform<TestFixedTransform, 3, 1> {
 public:
  static absl::StatusOr<std::unique_ptr<TestFixedTransform>> Create() {
    return std::make_unique<TestFixedTransform>();
  }

  static std::array<InputConstraint, 3> StaticInputConstraints() {
    return {{
        {.name = "lhs", .allowed_dtypes = {DType::kS32, DType::kS64}},
        {.name = "rhs",
         .allowed_dtypes = {DType::kS32, DType::kS64},
         .expected_shape = api::PartialShape::Dimensions{api::Dim::Unknown(),
                                                         api::Dim::Static(2)}},
        {.name = "scale",
         .allowed_dtypes = {DType::kS32},
         .expected_shape = api::PartialShape::Dimensions{}},
    }};
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestFixedTransform");
    return config;
  }

 protected:
  absl::Status ValidateDTypes(
      const std::array<DType, 3>& dtypes) const override {
    if (dtypes[0] != dtypes[1]) {
      return absl::InvalidArgumentError(
          absl::StrCat("Inputs 'lhs' and 'rhs' must have the same dtype, got ",
                       dtypes[0], " and ", dtypes[1]));
    }
    return absl::OkStatus();
  }

  absl::Status PropagateSignatureImpl(
      FixedSignatureContext<3, 1>& ctx) const override {
    ctx.set_output(0, ctx.dtype(0), ctx.shape(1));
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(FixedExecuteContext<3, 1>& ctx) override {
    const xla_serving::HostBuffer& lhs = ctx.input(0);
    const xla_serving::HostBuffer& rhs = ctx.input(1);
    const int32_t scale = ctx.input(2).tensor<const int32_t, 0>()();

    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out,
                     ctx.allocate_output(0, lhs.dtype(), rhs.shape()));
    if (lhs.dtype().kind() == DType::kS32) {
      auto out_flat = out->flat<int32_t>();
      const auto rhs_flat = rhs.flat<int32_t>();
      const int32_t lhs0 = lhs.flat<int32_t>()(0);
      for (int64_t i = 0; i < rhs.shape().num_elements(); ++i) {
        out_flat(i) = (lhs0 + rhs_flat(i)) * scale;
      }
    } else {
      auto out_flat = out->flat<int64_t>();
      const auto rhs_flat = rhs.flat<int64_t>();
      const int64_t lhs0 = lhs.flat<int64_t>()(0);
      for (int64_t i = 0; i < rhs.shape().num_elements(); ++i) {
        out_flat(i) = (lhs0 + rhs_flat(i)) * scale;
      }
    }
    return absl::OkStatus();
  }

  template <typename Self = TestFixedTransform>
  static constexpr bool kCanMutatePorts =
      requires(Self& self) { self.AddInput(); } ||
      requires(Self& self) { self.AddInputList("x", 1); } ||
      requires(Self& self) { self.AddOutput(); } ||
      requires(Self& self) { self.AddOutputList("y", 1); } ||
      requires(const Self& self, const std::array<DType, 3>& dtypes) {
        self.InputListDTypes("x", dtypes);
      };
  static_assert(!kCanMutatePorts<>);
};

ND_REGISTER_TRANSFORM(TestFixedTransform, "TestFixedTransform")
    .SetInputConstraints(TestFixedTransform::StaticInputConstraints());

// 1-input, 6-output fixed transform exercising multi-output static indices.
class TestSixOutputFixedTransform
    : public FixedHostBufferTransform<TestSixOutputFixedTransform, 1, 6> {
 public:
  explicit TestSixOutputFixedTransform(bool populate_all_outputs = true)
      : populate_all_outputs_(populate_all_outputs) {}

  static absl::StatusOr<std::unique_ptr<TestSixOutputFixedTransform>> Create(
      bool populate_all_outputs = true) {
    return std::make_unique<TestSixOutputFixedTransform>(populate_all_outputs);
  }

  static std::array<InputConstraint, 1> StaticInputConstraints() {
    return {{{.name = "x", .allowed_dtypes = {DType::kS32}}}};
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestSixOutputFixedTransform");
    return config;
  }

 protected:
  absl::Status PropagateSignatureImpl(
      FixedSignatureContext<1, 6>& ctx) const override {
    const api::HostBufferSpec scalar_vec{DType(DType::kS32), Shape({1})};
    ctx.set_output(0, scalar_vec);
    ctx.set_output(1, scalar_vec);
    ctx.set_output(2, scalar_vec);
    ctx.set_output(3, scalar_vec);
    ctx.set_output(4, scalar_vec);
    if (populate_all_outputs_) {
      ctx.set_output(5, DType(DType::kS32), Shape({1}));
    }
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(FixedExecuteContext<1, 6>& ctx) override {
    const int32_t base = ctx.input(0).flat<int32_t>()(0);
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out0,
                     ctx.allocate_output(0, DType(DType::kS32), Shape({1})));
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out1,
                     ctx.allocate_output(1, DType(DType::kS32), Shape({1})));
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out2,
                     ctx.allocate_output(2, DType(DType::kS32), Shape({1})));
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out3,
                     ctx.allocate_output(3, DType(DType::kS32), Shape({1})));
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out4,
                     ctx.allocate_output(4, DType(DType::kS32), Shape({1})));
    if (populate_all_outputs_) {
      ctx.set_output(5, CreateBuffer<int32_t>({1}, {base + 5}));
    }

    out4->flat<int32_t>()(0) = base + 4;
    out3->flat<int32_t>()(0) = base + 3;
    out2->flat<int32_t>()(0) = base + 2;
    out1->flat<int32_t>()(0) = base + 1;
    out0->flat<int32_t>()(0) = base;
    return absl::OkStatus();
  }

 private:
  bool populate_all_outputs_;
};

ND_REGISTER_TRANSFORM(TestSixOutputFixedTransform,
                      "TestSixOutputFixedTransform");

// 1-input, 0-output fixed transform without `StaticInputConstraints()`
// (default unconstrained input ports).
class TestUnconstrainedZeroOutTransform
    : public FixedHostBufferTransform<TestUnconstrainedZeroOutTransform, 1, 0> {
 public:
  static absl::StatusOr<std::unique_ptr<TestUnconstrainedZeroOutTransform>>
  Create() {
    return std::make_unique<TestUnconstrainedZeroOutTransform>();
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestUnconstrainedZeroOutTransform");
    return config;
  }

 protected:
  absl::Status PropagateSignatureImpl(
      FixedSignatureContext<1, 0>& /*ctx*/) const override {
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(FixedExecuteContext<1, 0>& ctx) override {
    if (ctx.input(0).shape().num_elements() == 0) {
      return absl::InvalidArgumentError("empty input");
    }
    return absl::OkStatus();
  }
};

ND_REGISTER_TRANSFORM(TestUnconstrainedZeroOutTransform,
                      "TestUnconstrainedZeroOutTransform");

TEST(FixedHostBufferTransformTest,
     PropagatesExecutesAndWiresStaticConstraints) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestFixedTransform::Create());
  EXPECT_EQ(transform->num_inputs(), 3);
  EXPECT_EQ(transform->num_outputs(), 1);

  {
    std::vector<api::ShapeInferenceValue> bad_specs = {
        api::HostBufferSpec{DType(DType::kS32),
                            PartialShapeOrDie({api::Dim::Unknown()})},
        api::HostBufferSpec{
            DType(DType::kS64),
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(2)})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext bad_ctx{.inputs = bad_specs};
    EXPECT_THAT(transform->PropagateSignature(bad_ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("TestFixedTransform: Inputs 'lhs' and 'rhs' "
                                   "must have the same dtype")));
  }

  std::vector<api::ShapeInferenceValue> specs = {
      api::HostBufferSpec{DType(DType::kS64),
                          PartialShapeOrDie({api::Dim::Unknown()})},
      api::HostBufferSpec{
          DType(DType::kS64),
          PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(2)})},
      api::HostBufferSpec{DType(DType::kS32), Shape({})},
  };
  api::ShapeInferenceContext shape_ctx{.inputs = specs};
  ASSERT_OK(transform->PropagateSignature(shape_ctx));
  ASSERT_EQ(shape_ctx.outputs.size(), 1);
  EXPECT_EQ(shape_ctx.outputs[0].spec().dtype, DType(DType::kS64));
  EXPECT_EQ(shape_ctx.outputs[0].spec().shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(2)}));

  auto lhs = CreateBuffer<int64_t>({2}, {10, 20});
  auto rhs = CreateBuffer<int64_t>({2, 2}, {1, 2, 3, 4});
  auto scale = CreateBuffer<int32_t>({}, {3});
  ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer out, (*transform)(lhs, rhs, scale));
  EXPECT_THAT(
      out, xla_serving::HostBufferEq(CreateBuffer<int64_t>({2, 2}, {33, 36, 39, 42})));

  // StaticInputConstraints wired into HostBufferTransform validation.
  EXPECT_THAT((*transform)(CreateBuffer<float>({2}, {1, 2}), rhs, scale),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Input 'lhs' has unsupported dtype")));

  // ValidateDTypes enforced automatically in Execute and PropagateSignature.
  EXPECT_THAT(
      (*transform)(CreateBuffer<int32_t>({2}, {1, 2}), rhs, scale),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Inputs 'lhs' and 'rhs' must have the same dtype")));
}

TEST(FixedHostBufferTransformTest, MultiAndZeroOutputFixedTransforms) {
  ASSERT_OK_AND_ASSIGN(auto six_out, TestSixOutputFixedTransform::Create());
  ASSERT_OK_AND_ASSIGN(auto unset_six_out, TestSixOutputFixedTransform::Create(
                                               /*populate_all_outputs=*/false));
  ASSERT_OK_AND_ASSIGN(auto zero_out,
                       TestUnconstrainedZeroOutTransform::Create());

  // Signature propagation: 6 outputs, unpopulated output spec, and 0 outputs.
  const std::vector<api::ShapeInferenceValue> s32_specs = {
      api::HostBufferSpec{DType(DType::kS32), Shape({1})}};
  {
    api::ShapeInferenceContext shape_ctx{.inputs = s32_specs};
    ASSERT_OK(six_out->PropagateSignature(shape_ctx));
    ASSERT_EQ(shape_ctx.outputs.size(), 6);
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(shape_ctx.outputs[i].spec(),
                (api::HostBufferSpec{DType(DType::kS32), Shape({1})}));
    }
  }
  {
    api::ShapeInferenceContext shape_ctx{.inputs = s32_specs};
    EXPECT_THAT(
        unset_six_out->PropagateSignature(shape_ctx),
        StatusIs(absl::StatusCode::kInternal,
                 HasSubstr("TestSixOutputFixedTransform: did not populate "
                           "output spec 5")));
  }
  {
    const std::vector<api::ShapeInferenceValue> f32_specs = {
        api::HostBufferSpec{DType(DType::kF32), Shape({2})}};
    api::ShapeInferenceContext shape_ctx{.inputs = f32_specs};
    ASSERT_OK(zero_out->PropagateSignature(shape_ctx));
    EXPECT_TRUE(shape_ctx.outputs.empty());
  }

  // Execution: 6 outputs, unpopulated output, and 0 outputs.
  auto x = CreateBuffer<int32_t>({1}, {10});
  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs, (*six_out)({x}));
  ASSERT_EQ(outs.size(), 6);
  for (int i = 0; i < 6; ++i) {
    EXPECT_THAT(outs[i],
                xla_serving::HostBufferEq(CreateBuffer<int32_t>({1}, {10 + i})));
  }
  EXPECT_THAT(
      (*unset_six_out)({x}),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr("TestSixOutputFixedTransform: did not populate output 5")));

  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> empty_outs,
                       (*zero_out)({CreateBuffer<float>({2}, {1, 2})}));
  EXPECT_TRUE(empty_outs.empty());
  EXPECT_THAT(
      (*zero_out)({CreateBuffer<float>({0}, {})}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("empty input")));
}

}  // namespace
}  // namespace xla_serving::data::kernel
