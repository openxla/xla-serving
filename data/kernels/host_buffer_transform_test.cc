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

#include "data/kernels/host_buffer_transform.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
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

// Direct `HostBufferTransform` subclass exercising unnamed port fallback
// ("Input 0") alongside named ports.
class TestBaseTransform : public HostBufferTransform {
 public:
  static absl::StatusOr<std::unique_ptr<TestBaseTransform>> Create() {
    return std::unique_ptr<TestBaseTransform>(new TestBaseTransform());
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestBaseTransform");
    return config;
  }

 protected:
  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    ASSIGN_OR_RETURN(api::HostBufferSpec spec, ctx.get_spec(0));
    if (spec.shape.dims().front() == api::Dim::Static(0)) {
      return absl::InvalidArgumentError("input 0 must be non-empty");
    }
    return ctx.set_output(0, std::move(spec));
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    ASSIGN_OR_RETURN(const xla_serving::HostBuffer* x, ctx.input_ptr(0));
    if (x->shape().num_elements() == 0) {
      return absl::InvalidArgumentError("input 0 must be non-empty");
    }
    ASSIGN_OR_RETURN(const xla_serving::HostBuffer* addend, ctx.input_ptr(1));
    const int32_t offset = addend->tensor<const int32_t, 0>()();
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out,
                     ctx.allocate_output(0, x->dtype(), x->shape()));
    const auto x_flat = x->flat<int32_t>();
    auto out_flat = out->flat<int32_t>();
    for (int64_t i = 0; i < x->shape().num_elements(); ++i) {
      out_flat(i) = x_flat(i) + offset;
    }
    return absl::OkStatus();
  }

 private:
  TestBaseTransform() {
    AddInput(InputConstraint{
        .allowed_dtypes = {DType::kS32},
        .expected_shape = api::PartialShape::Dimensions{api::Dim::Unknown()},
    });
    AddInput(InputConstraint{
        .name = "addend",
        .allowed_dtypes = {DType::kS32},
        .expected_shape = api::PartialShape::Dimensions{},
    });
    AddOutput();
  }
};

ND_REGISTER_TRANSFORM(TestBaseTransform, "TestBaseTransform");

// Configurable `HostBufferTransform` subclass exercising `expected_shape`,
// `ValidateDTypes`, multi-output specs, 0-output ops, and unset-output
// post-condition checks.
class TestConfigurableTransform : public HostBufferTransform {
 public:
  static absl::StatusOr<std::unique_ptr<TestConfigurableTransform>> Create(
      size_t output_count = 1,
      std::vector<InputConstraint> constraints = DefaultConstraints(),
      bool populate_outputs = true) {
    return std::unique_ptr<TestConfigurableTransform>(
        new TestConfigurableTransform(output_count, std::move(constraints),
                                      populate_outputs));
  }

  static std::vector<InputConstraint> DefaultConstraints() {
    return {
        {.name = "lhs", .allowed_dtypes = {DType::kS32, DType::kS64}},
        {.name = "rhs",
         .allowed_dtypes = {DType::kS32, DType::kS64},
         .expected_shape = api::PartialShape::Dimensions{api::Dim::Unknown(),
                                                         api::Dim::Static(2)}},
        {.name = "scale",
         .allowed_dtypes = {DType::kS32},
         .expected_shape = api::PartialShape::Dimensions{}},
    };
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestConfigurableTransform");
    return config;
  }

 protected:
  absl::Status ValidateDTypes(
      absl::Span<const xla::ifrt::DType> dtypes) const override {
    if (dtypes.size() >= 2 && dtypes[0] != dtypes[1]) {
      return absl::InvalidArgumentError(
          absl::StrCat("Inputs 'lhs' and 'rhs' must have the same dtype, got ",
                       dtypes[0], " and ", dtypes[1]));
    }
    return absl::OkStatus();
  }

  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    if (!populate_outputs_) {
      return absl::OkStatus();
    }
    for (size_t i = 0; i < num_outputs(); ++i) {
      RETURN_IF_ERROR(ctx.set_output(i, DType(DType::kS32), Shape({1})));
    }
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    if (!populate_outputs_ || num_outputs() == 0) {
      return absl::OkStatus();
    }
    ASSIGN_OR_RETURN(const xla_serving::HostBuffer* first, ctx.input_ptr(0));
    std::vector<xla_serving::HostBuffer*> allocated(num_outputs(), nullptr);
    for (size_t i = 0; i < num_outputs(); ++i) {
      ASSIGN_OR_RETURN(allocated[i],
                       ctx.allocate_output(i, DType(DType::kS32), Shape({1})));
    }
    // Write in reverse order after all allocations to catch any reallocation
    // pointer invalidation past `InlinedVector<Value, 4>` inline capacity.
    const int32_t base = first->dtype().kind() == DType::kS32
                             ? first->flat<int32_t>()(0)
                             : static_cast<int32_t>(first->flat<int64_t>()(0));
    for (size_t rev = num_outputs(); rev > 0; --rev) {
      const size_t idx = rev - 1;
      allocated[idx]->flat<int32_t>()(0) = base + static_cast<int32_t>(idx);
    }
    return absl::OkStatus();
  }

 private:
  TestConfigurableTransform(size_t output_count,
                            std::vector<InputConstraint> constraints,
                            bool populate_outputs)
      : populate_outputs_(populate_outputs) {
    for (InputConstraint& constraint : constraints) {
      AddInput(std::move(constraint));
    }
    for (size_t i = 0; i < output_count; ++i) {
      AddOutput();
    }
  }

  bool populate_outputs_;
};

ND_REGISTER_TRANSFORM(TestConfigurableTransform, "TestConfigurableTransform")
    .SetInputConstraints(TestConfigurableTransform::DefaultConstraints());

// Unregistered `HostBufferTransform` subclass exercising `PropagateSignature`
// `DebugString()` fallback without `ND_REGISTER_TRANSFORM`.
class TestUnregisteredStatefulTransform : public HostBufferTransform {
 public:
  TestUnregisteredStatefulTransform() {
    AddInput(InputConstraint{
        .name = "x",
        .allowed_dtypes = {DType::kS32},
        .expected_shape = api::PartialShape::Dimensions{},
    });
    AddOutput();
  }

  int call_count() const { return call_count_; }

  absl::string_view DebugString() const override {
    return "TestUnregisteredStatefulTransform";
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    return TransformConfig();
  }

 protected:
  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    return ctx.set_output(0, DType(DType::kS32), Shape({}));
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    ++call_count_;
    ASSIGN_OR_RETURN(const xla_serving::HostBuffer* x, ctx.input_ptr(0));
    ASSIGN_OR_RETURN(xla_serving::HostBuffer * out,
                     ctx.allocate_output(0, DType(DType::kS32), Shape({})));
    out->tensor<int32_t, 0>()() = x->tensor<const int32_t, 0>()() + call_count_;
    return absl::OkStatus();
  }

 private:
  int call_count_ = 0;
};

// Unregistered `HostBufferTransform` subclass that allocates one scalar output
// per `ExecuteContext::num_outputs()`, holding the output's index.
class TestOutputCountTransform : public HostBufferTransform {
 public:
  explicit TestOutputCountTransform(size_t output_count) {
    for (size_t i = 0; i < output_count; ++i) {
      AddOutput();
    }
  }

  absl::string_view DebugString() const override {
    return "TestOutputCountTransform";
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    return TransformConfig();
  }

 protected:
  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    return absl::UnimplementedError("Not used by the tests.");
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    for (size_t i = 0; i < ctx.num_outputs(); ++i) {
      ASSIGN_OR_RETURN(xla_serving::HostBuffer * out,
                       ctx.allocate_output(i, DType(DType::kS32), Shape({})));
      out->flat<int32_t>()(0) = static_cast<int32_t>(i);
    }
    return absl::OkStatus();
  }
};

// Dynamic-arity Ragged-style transform exercising `AddInputList`, `AddInput`,
// `AddOutputList`, `AddOutput`, and `InputListDTypes`.
class TestRaggedLikeTransform : public HostBufferTransform {
 public:
  static absl::StatusOr<std::unique_ptr<TestRaggedLikeTransform>> Create(
      int num_splits) {
    return std::unique_ptr<TestRaggedLikeTransform>(
        new TestRaggedLikeTransform(num_splits));
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestRaggedLikeTransform");
    return config;
  }

 protected:
  absl::Status ValidateDTypes(absl::Span<const DType> dtypes) const override {
    if (InputListDTypes("nonexistent", dtypes).ok()) {
      return absl::InternalError("expected NotFoundError on InputListDTypes");
    }
    ASSIGN_OR_RETURN(absl::Span<const DType> split_dtypes,
                     InputListDTypes("splits", dtypes));
    for (size_t i = 1; i < split_dtypes.size(); ++i) {
      if (split_dtypes[i] != split_dtypes[0]) {
        return absl::InvalidArgumentError(
            absl::StrCat("Inputs 'splits[0]' and 'splits[", i,
                         "]' must have the same dtype, got ", split_dtypes[0],
                         " and ", split_dtypes[i]));
      }
    }
    return absl::OkStatus();
  }

  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    ASSIGN_OR_RETURN(SignatureContext::InputList splits_in,
                     ctx.input_list("splits"));
    ASSIGN_OR_RETURN(api::HostBufferSpec values_spec,
                     ctx.get_spec(values_port_));
    ASSIGN_OR_RETURN(SignatureContext::OutputList splits_out,
                     ctx.output_list("out_splits"));

    for (size_t i = 0; i < splits_in.size(); ++i) {
      RETURN_IF_ERROR(
          splits_out.set(i, splits_in.dtype(i), splits_in.shape(i)));
    }
    RETURN_IF_ERROR(ctx.set_output(out_values_port_, std::move(values_spec)));
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    ASSIGN_OR_RETURN(ExecuteContext::InputList splits_in,
                     ctx.input_list("splits"));
    ASSIGN_OR_RETURN(const xla_serving::HostBuffer* values_in,
                     ctx.input_ptr(values_port_));
    ASSIGN_OR_RETURN(ExecuteContext::OutputList splits_out,
                     ctx.output_list("out_splits"));

    if (ctx.input_ptr(ctx.num_inputs()).ok()) {
      return absl::InternalError("expected OutOfRangeError on input_ptr");
    }
    if (ctx.input_list("nonexistent").ok()) {
      return absl::InternalError("expected NotFoundError on input_list");
    }

    size_t idx = 0;
    for (const xla_serving::HostBuffer& split : splits_in) {
      RETURN_IF_ERROR(splits_out.set(idx++, split));
    }
    RETURN_IF_ERROR(ctx.set_output(out_values_port_, *values_in));
    return absl::OkStatus();
  }

 private:
  explicit TestRaggedLikeTransform(int num_splits) {
    AddInputList("splits", static_cast<size_t>(num_splits),
                 InputConstraint{
                     .allowed_dtypes = {DType::kS32, DType::kS64},
                     .expected_shape =
                         api::PartialShape::Dimensions{api::Dim::Unknown()},
                 });
    values_port_ = AddInput(InputConstraint{
        .name = "flat_values",
    });
    AddOutputList("out_splits", static_cast<size_t>(num_splits));
    out_values_port_ = AddOutput();
  }

  size_t values_port_ = 0;
  size_t out_values_port_ = 0;
};

ND_REGISTER_TRANSFORM(TestRaggedLikeTransform, "TestRaggedLikeTransform");

// Transform configured solely via `AddInputList` and `AddOutputList` (with
// configurable registration order so either builder can run last) to exercise
// `InputTypes()`, `OutputTypes()`, non-zero list offsets, and empty
// (`count == 0`) port lists without trailing `AddInput`/`AddOutput` calls.
class TestPortListTransform : public HostBufferTransform {
 public:
  static absl::StatusOr<std::unique_ptr<TestPortListTransform>> Create(
      size_t prefix_in_count, size_t suffix_in_count, size_t out_count,
      bool register_inputs_last = false) {
    return std::unique_ptr<TestPortListTransform>(new TestPortListTransform(
        prefix_in_count, suffix_in_count, out_count, register_inputs_last));
  }

  absl::StatusOr<TransformConfig> ToProto() const override {
    TransformConfig config;
    config.set_op_name("TestPortListTransform");
    return config;
  }

 protected:
  absl::Status ValidateDTypes(absl::Span<const DType> dtypes) const override {
    ASSIGN_OR_RETURN(absl::Span<const DType> prefix_dtypes,
                     InputListDTypes("prefix", dtypes));
    ASSIGN_OR_RETURN(absl::Span<const DType> suffix_dtypes,
                     InputListDTypes("suffix", dtypes));
    if (prefix_dtypes.size() != prefix_in_count_ ||
        suffix_dtypes.size() != suffix_in_count_) {
      return absl::InternalError("unexpected InputListDTypes slice size");
    }
    return absl::OkStatus();
  }

  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const override {
    ASSIGN_OR_RETURN(SignatureContext::InputList prefix,
                     ctx.input_list("prefix"));
    ASSIGN_OR_RETURN(SignatureContext::InputList suffix,
                     ctx.input_list("suffix"));
    ASSIGN_OR_RETURN(SignatureContext::OutputList out, ctx.output_list("out"));
    if (prefix.size() != prefix_in_count_ ||
        suffix.size() != suffix_in_count_ || out.size() != out_count_) {
      return absl::InternalError("unexpected signature list size");
    }
    if (out.set(out.size(), DType(DType::kS32), Shape({})).ok()) {
      return absl::InternalError("expected OutOfRangeError on OutputList::set");
    }
    for (size_t i = 0; i < out.size(); ++i) {
      RETURN_IF_ERROR(
          out.set(i, api::HostBufferSpec{DType(DType::kS32), Shape({})}));
    }
    return absl::OkStatus();
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) override {
    ASSIGN_OR_RETURN(ExecuteContext::InputList prefix,
                     ctx.input_list("prefix"));
    ASSIGN_OR_RETURN(ExecuteContext::InputList suffix,
                     ctx.input_list("suffix"));
    ASSIGN_OR_RETURN(ExecuteContext::OutputList out, ctx.output_list("out"));
    if (prefix.size() != prefix_in_count_ ||
        suffix.size() != suffix_in_count_ || out.size() != out_count_) {
      return absl::InternalError("unexpected execute list size");
    }
    if (out.set(out.size(), CreateBuffer<int32_t>({}, {0})).ok()) {
      return absl::InternalError("expected OutOfRangeError on OutputList::set");
    }
    int32_t sum = 0;
    for (const xla_serving::HostBuffer& buf : prefix) {
      sum += buf.tensor<const int32_t, 0>()();
    }
    for (size_t i = 0; i < suffix.size(); ++i) {
      sum += suffix[i].tensor<const int32_t, 0>()();
    }
    for (size_t i = 0; i < out.size(); ++i) {
      RETURN_IF_ERROR(out.set(
          i, CreateBuffer<int32_t>({}, {sum + static_cast<int32_t>(i)})));
    }
    return absl::OkStatus();
  }

 private:
  TestPortListTransform(size_t prefix_in_count, size_t suffix_in_count,
                        size_t out_count, bool register_inputs_last)
      : prefix_in_count_(prefix_in_count),
        suffix_in_count_(suffix_in_count),
        out_count_(out_count) {
    const InputConstraint scalar_s32{
        .allowed_dtypes = {DType::kS32},
        .expected_shape = api::PartialShape::Dimensions{},
    };
    if (register_inputs_last) {
      AddOutputList("out", out_count);
      AddInputList("prefix", prefix_in_count, scalar_s32);
      AddInputList("suffix", suffix_in_count, scalar_s32);
    } else {
      AddInputList("prefix", prefix_in_count, scalar_s32);
      AddInputList("suffix", suffix_in_count, scalar_s32);
      AddOutputList("out", out_count);
    }
  }

  size_t prefix_in_count_;
  size_t suffix_in_count_;
  size_t out_count_;
};

ND_REGISTER_TRANSFORM(TestPortListTransform, "TestPortListTransform");

TEST(HostBufferTransformTest,
     BaseTransformPropagatesSignatureAndFormatsUnnamedFallback) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestBaseTransform::Create());
  EXPECT_EQ(transform->InputTypes().size(), 2);
  EXPECT_EQ(transform->OutputTypes().size(), 1);

  {
    std::vector<api::ShapeInferenceValue> specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({3})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = specs};
    ASSERT_OK(transform->PropagateSignature(ctx));
    ASSERT_EQ(ctx.outputs.size(), 1);
    EXPECT_EQ(ctx.outputs[0].spec().dtype, DType(DType::kS32));
    EXPECT_EQ(ctx.outputs[0].spec().shape, api::PartialShape(Shape({3})));
  }

  {
    std::vector<api::ShapeInferenceValue> bad_dtype_specs = {
        api::HostBufferSpec{DType(DType::kF32), Shape({3})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_dtype_specs};
    EXPECT_THAT(
        transform->PropagateSignature(ctx),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            HasSubstr("TestBaseTransform: Input 0 has unsupported dtype")));
  }

  {
    std::vector<api::ShapeInferenceValue> bad_rank_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({3})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_rank_specs};
    EXPECT_THAT(
        transform->PropagateSignature(ctx),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("TestBaseTransform: Input 'addend': Shape must be "
                           "rank 0")));
  }

  // Error returned from PropagateSignatureImpl is prefixed with transform name.
  {
    std::vector<api::ShapeInferenceValue> empty_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({0})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = empty_specs};
    EXPECT_THAT(transform->PropagateSignature(ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("TestBaseTransform: input 0 must be "
                                   "non-empty")));
  }
}

TEST(HostBufferTransformTest,
     ValidatesArityTypesExpectedShapesAndDTypesInSignature) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestConfigurableTransform::Create());
  EXPECT_EQ(transform->num_inputs(), 3);
  EXPECT_EQ(transform->num_outputs(), 1);

  // Wrong input count.
  {
    std::vector<api::ShapeInferenceValue> two_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1, 2})},
    };
    api::ShapeInferenceContext ctx{.inputs = two_specs};
    EXPECT_THAT(
        transform->PropagateSignature(ctx),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            HasSubstr("TestConfigurableTransform: expects 3 inputs, got 2")));
  }

  // Non-Spec ShapeInferenceValue.
  {
    std::vector<api::ShapeInferenceValue> bad_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({2})},
        api::ShapeInferenceValue(),
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_specs};
    EXPECT_THAT(
        transform->PropagateSignature(ctx),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("expects tensor inputs; got non-tensor for input "
                           "'rhs'")));
  }

  // Per-port allowed_dtypes check.
  {
    std::vector<api::ShapeInferenceValue> bad_dtype_specs = {
        api::HostBufferSpec{DType(DType::kF32), Shape({2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1, 2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_dtype_specs};
    EXPECT_THAT(transform->PropagateSignature(ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Input 'lhs' has unsupported dtype")));
  }

  // ValidateDTypes cross-input check.
  {
    std::vector<api::ShapeInferenceValue> mismatch_specs = {
        api::HostBufferSpec{DType(DType::kS64), Shape({2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1, 2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = mismatch_specs};
    EXPECT_THAT(transform->PropagateSignature(ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("TestConfigurableTransform: Inputs 'lhs' "
                                   "and 'rhs' must have the same dtype")));
  }

  // expected_shape rank and static dimension checks.
  {
    std::vector<api::ShapeInferenceValue> bad_rank_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1, 2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_rank_specs};
    EXPECT_THAT(transform->PropagateSignature(ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Input 'scale': Shape must be rank 0")));
  }
  {
    std::vector<api::ShapeInferenceValue> bad_dim_specs = {
        api::HostBufferSpec{DType(DType::kS32), Shape({2})},
        api::HostBufferSpec{DType(DType::kS32), Shape({1, 3})},
        api::HostBufferSpec{DType(DType::kS32), Shape({})},
    };
    api::ShapeInferenceContext ctx{.inputs = bad_dim_specs};
    EXPECT_THAT(
        transform->PropagateSignature(ctx),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Input 'rhs': shape [1,3] is not compatible with "
                           "expected shape [?,2]")));
  }
}

TEST(HostBufferTransformTest, MultiZeroAndUnsetOutputSpecsBehaveCorrectly) {
  const std::vector<InputConstraint> single_s32 = {
      {.name = "x", .allowed_dtypes = {DType::kS32}}};
  std::vector<api::ShapeInferenceValue> specs = {
      api::HostBufferSpec{DType(DType::kS32), Shape({1})}};

  // 6 output specs.
  ASSERT_OK_AND_ASSIGN(auto six_out,
                       TestConfigurableTransform::Create(6, single_s32));
  {
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    ASSERT_OK(six_out->PropagateSignature(shape_ctx));
    EXPECT_EQ(shape_ctx.outputs.size(), 6);
  }

  // 0 output specs.
  ASSERT_OK_AND_ASSIGN(auto zero_out,
                       TestConfigurableTransform::Create(0, single_s32));
  {
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    ASSERT_OK(zero_out->PropagateSignature(shape_ctx));
    EXPECT_TRUE(shape_ctx.outputs.empty());
  }

  // Unpopulated output spec returns InternalError.
  ASSERT_OK_AND_ASSIGN(auto unset_out,
                       TestConfigurableTransform::Create(
                           1, single_s32, /*populate_outputs=*/false));
  {
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    EXPECT_THAT(
        unset_out->PropagateSignature(shape_ctx),
        StatusIs(absl::StatusCode::kInternal,
                 HasSubstr("TestConfigurableTransform: did not populate "
                           "output spec 0")));
  }
}

TEST(HostBufferTransformTest, ExecuteContextNumOutputsMatchesTransform) {
  TestOutputCountTransform transform(/*output_count=*/5);

  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outputs,
                       transform(absl::Span<const xla_serving::HostBuffer>()));

  ASSERT_EQ(outputs.size(), 5);
  EXPECT_THAT(outputs[4], xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {4})));
}

TEST(HostBufferTransformTest,
     UnregisteredTransformPropagatesSignatureWithoutRegistration) {
  TestUnregisteredStatefulTransform transform;
  std::vector<api::ShapeInferenceValue> specs = {
      api::HostBufferSpec{DType(DType::kS32), Shape({})}};
  api::ShapeInferenceContext shape_ctx{.inputs = specs};
  ASSERT_OK(transform.PropagateSignature(shape_ctx));
  ASSERT_EQ(shape_ctx.outputs.size(), 1);

  std::vector<api::ShapeInferenceValue> bad_specs = {
      api::HostBufferSpec{DType(DType::kF32), Shape({})}};
  api::ShapeInferenceContext bad_ctx{.inputs = bad_specs};
  EXPECT_THAT(transform.PropagateSignature(bad_ctx),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("TestUnregisteredStatefulTransform: Input "
                                 "'x' has unsupported dtype")));
}

TEST(HostBufferTransformTest, BaseTransformExecutesAndValidatesInputs) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestBaseTransform::Create());
  auto x = CreateBuffer<int32_t>({3}, {1, 2, 3});
  auto addend = CreateBuffer<int32_t>({}, {5});
  ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer out, (*transform)(x, addend));
  EXPECT_THAT(out, xla_serving::HostBufferEq(CreateBuffer<int32_t>({3}, {6, 7, 8})));

  auto float_x = CreateBuffer<float>({3}, {1.f, 2.f, 3.f});
  EXPECT_THAT(
      (*transform)(float_x, addend),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("TestBaseTransform: Input 0 has unsupported dtype")));
  auto bad_addend = CreateBuffer<int32_t>({1}, {5});
  EXPECT_THAT(
      (*transform)(x, bad_addend),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("TestBaseTransform: Input 'addend': Shape must be "
                         "rank 0")));

  // Error returned from ExecuteImpl is prefixed with transform name.
  auto empty_x = CreateBuffer<int32_t>({0}, {});
  EXPECT_THAT((*transform)(empty_x, addend),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("TestBaseTransform: input 0 must be "
                                 "non-empty")));
}

TEST(HostBufferTransformTest,
     ExecuteValidatesArityTypesExpectedShapesDTypesAndOutputs) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestConfigurableTransform::Create());
  const auto valid_lhs = CreateBuffer<int32_t>({2}, {1, 2});
  const auto valid_rhs = CreateBuffer<int32_t>({1, 2}, {3, 4});
  const auto valid_scale = CreateBuffer<int32_t>({}, {2});

  // Wrong input count.
  EXPECT_THAT(
      (*transform)(valid_lhs, valid_rhs),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("TestConfigurableTransform: expects 3 inputs, got 2")));

  // Non-HostBuffer runtime Value.
  {
    std::vector<api::Value> bad_vals(3);
    bad_vals[0].Set(valid_lhs);
    bad_vals[1].Set(int{42});
    bad_vals[2].Set(valid_scale);
    api::ExecuteContext exec_ctx{.inputs = bad_vals};
    EXPECT_THAT(
        transform->Execute(exec_ctx),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("expects tensor inputs; got non-tensor for input "
                           "'rhs'")));
  }

  // Named port dtype, ValidateDTypes, and expected_shape checks in Execute.
  EXPECT_THAT((*transform)(CreateBuffer<float>({2}, {1.f, 2.f}), valid_rhs,
                           valid_scale),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Input 'lhs' has unsupported dtype")));
  EXPECT_THAT(
      (*transform)(CreateBuffer<int64_t>({2}, {1, 2}), valid_rhs, valid_scale),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Inputs 'lhs' and 'rhs' must have the same dtype")));
  EXPECT_THAT(
      (*transform)(valid_lhs, valid_rhs, CreateBuffer<int32_t>({1}, {2})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Input 'scale': Shape must be rank 0")));
  EXPECT_THAT(
      (*transform)(valid_lhs, CreateBuffer<int32_t>({1, 3}, {1, 2, 3}),
                   valid_scale),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Input 'rhs': shape [1,3] is not compatible with "
                         "expected shape [?,2]")));

  const auto x = CreateBuffer<int32_t>({1}, {10});
  const std::vector<InputConstraint> single_s32 = {
      {.name = "x", .allowed_dtypes = {DType::kS32}}};

  // 6 outputs (> InlinedVector<Value, 4> inline capacity).
  ASSERT_OK_AND_ASSIGN(auto six_out,
                       TestConfigurableTransform::Create(6, single_s32));
  EXPECT_THAT((*six_out)(x), StatusIs(absl::StatusCode::kFailedPrecondition,
                                      HasSubstr("produces 6 outputs")));
  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs, (*six_out)({x}));
  ASSERT_EQ(outs.size(), 6);
  for (int i = 0; i < 6; ++i) {
    EXPECT_THAT(outs[i],
                xla_serving::HostBufferEq(CreateBuffer<int32_t>({1}, {10 + i})));
  }

  // 0 outputs.
  ASSERT_OK_AND_ASSIGN(auto zero_out,
                       TestConfigurableTransform::Create(0, single_s32));
  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> empty_outs,
                       (*zero_out)({x}));
  EXPECT_TRUE(empty_outs.empty());

  // Unpopulated output returns InternalError.
  ASSERT_OK_AND_ASSIGN(auto unset_out,
                       TestConfigurableTransform::Create(
                           1, single_s32, /*populate_outputs=*/false));
  EXPECT_THAT((*unset_out)(x),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("TestConfigurableTransform: did not populate "
                                 "output 0")));
}

TEST(HostBufferTransformTest,
     UnregisteredStatefulTransformExecutesAndMutatesState) {
  TestUnregisteredStatefulTransform transform;
  const auto x = CreateBuffer<int32_t>({}, {10});
  ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer first, transform(x));
  ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer second, transform(x));
  EXPECT_THAT(first, xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {11})));
  EXPECT_THAT(second, xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {12})));
  EXPECT_EQ(transform.call_count(), 2);
}

TEST(HostBufferTransformTest, DynamicPortListsSupportRaggedAndLargeArity) {
  ASSERT_OK_AND_ASSIGN(auto transform, TestRaggedLikeTransform::Create(2));
  EXPECT_EQ(transform->num_inputs(), 3);
  EXPECT_EQ(transform->num_outputs(), 3);
  EXPECT_EQ(transform->InputTypes().size(), 3);
  EXPECT_EQ(transform->OutputTypes().size(), 3);

  auto splits0 = CreateBuffer<int64_t>({3}, {0, 2, 3});
  auto splits1 = CreateBuffer<int64_t>({4}, {0, 1, 3, 5});
  auto flat_vals = CreateBuffer<float>({5}, {1.f, 2.f, 3.f, 4.f, 5.f});

  ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs,
                       (*transform)({splits0, splits1, flat_vals}));
  ASSERT_EQ(outs.size(), 3);
  EXPECT_THAT(outs[0], xla_serving::HostBufferEq(splits0));
  EXPECT_THAT(outs[1], xla_serving::HostBufferEq(splits1));
  EXPECT_THAT(outs[2], xla_serving::HostBufferEq(flat_vals));

  // Per-element `InputConstraint` errors report indexed list names
  // (`'splits[0]'`, `'splits[1]'`).
  auto float_splits1 = CreateBuffer<float>({4}, {0.f, 1.f, 3.f, 5.f});
  EXPECT_THAT((*transform)({splits0, float_splits1, flat_vals}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Input 'splits[1]' has unsupported dtype")));
  auto scalar_splits0 = CreateBuffer<int64_t>({}, {0});
  EXPECT_THAT((*transform)({scalar_splits0, splits1, flat_vals}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Input 'splits[0]': Shape must be rank 1")));

  auto bad_splits1 = CreateBuffer<int32_t>({4}, {0, 1, 3, 5});
  EXPECT_THAT((*transform)({splits0, bad_splits1, flat_vals}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have the same dtype")));

  const api::PartialShape unknown_1d = PartialShapeOrDie({api::Dim::Unknown()});
  const api::PartialShape unknown_by_4 =
      PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(4)});
  {
    std::vector<api::ShapeInferenceValue> bad_elem_dtype_specs = {
        api::HostBufferSpec{DType(DType::kS64), Shape({3})},
        api::HostBufferSpec{DType(DType::kF32), unknown_1d},
        api::HostBufferSpec{DType(DType::kF32), Shape({5})},
    };
    api::ShapeInferenceContext bad_ctx{.inputs = bad_elem_dtype_specs};
    EXPECT_THAT(transform->PropagateSignature(bad_ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Input 'splits[1]' has unsupported dtype")));
  }
  {
    std::vector<api::ShapeInferenceValue> bad_elem_rank_specs = {
        api::HostBufferSpec{DType(DType::kS64), Shape({})},
        api::HostBufferSpec{DType(DType::kS64), unknown_1d},
        api::HostBufferSpec{DType(DType::kF32), Shape({5})},
    };
    api::ShapeInferenceContext bad_ctx{.inputs = bad_elem_rank_specs};
    EXPECT_THAT(transform->PropagateSignature(bad_ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Input 'splits[0]': Shape must be rank 1")));
  }
  {
    std::vector<api::ShapeInferenceValue> bad_specs = {
        api::HostBufferSpec{DType(DType::kS64), Shape({3})},
        api::HostBufferSpec{DType(DType::kS32), unknown_1d},
        api::HostBufferSpec{DType(DType::kF32), Shape({5})},
    };
    api::ShapeInferenceContext bad_ctx{.inputs = bad_specs};
    EXPECT_THAT(transform->PropagateSignature(bad_ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("must have the same dtype")));
  }

  std::vector<api::ShapeInferenceValue> specs = {
      api::HostBufferSpec{DType(DType::kS64), Shape({3})},
      api::HostBufferSpec{DType(DType::kS64), unknown_1d},
      api::HostBufferSpec{DType(DType::kF32), unknown_by_4},
  };
  api::ShapeInferenceContext shape_ctx{.inputs = specs};
  ASSERT_OK(transform->PropagateSignature(shape_ctx));
  ASSERT_EQ(shape_ctx.outputs.size(), 3);
  EXPECT_EQ(shape_ctx.outputs[1].spec().shape, unknown_1d);
  EXPECT_EQ(shape_ctx.outputs[2].spec().shape, unknown_by_4);
}

TEST(HostBufferTransformTest, PortListsSupportEmptySlicesAndResizeTypeInfos) {
  const auto a = CreateBuffer<int32_t>({}, {10});
  const auto b = CreateBuffer<int32_t>({}, {20});
  const auto c = CreateBuffer<int32_t>({}, {30});
  const api::HostBufferSpec s32_scalar{DType(DType::kS32), Shape({})};

  // `AddInputList` called last (with `num_inputs() > num_outputs()`) must
  // resize `port_type_infos_` on its own so `InputTypes()` spans all inputs.
  {
    ASSERT_OK_AND_ASSIGN(
        auto in_last,
        TestPortListTransform::Create(
            /*prefix_in_count=*/1, /*suffix_in_count=*/2, /*out_count=*/1,
            /*register_inputs_last=*/true));
    EXPECT_EQ(in_last->InputTypes().size(), 3);
    EXPECT_EQ(in_last->OutputTypes().size(), 1);
    ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer out, (*in_last)(a, b, c));
    EXPECT_THAT(out, xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {60})));

    std::vector<api::ShapeInferenceValue> specs(3, s32_scalar);
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    ASSERT_OK(in_last->PropagateSignature(shape_ctx));
    EXPECT_EQ(shape_ctx.outputs.size(), 1);
  }

  // `AddOutputList` called last (with `num_outputs() > num_inputs()`) and a
  // trailing empty input list (`suffix` at `offset == 1, count == 0`).
  {
    ASSERT_OK_AND_ASSIGN(
        auto out_last,
        TestPortListTransform::Create(
            /*prefix_in_count=*/1, /*suffix_in_count=*/0, /*out_count=*/4,
            /*register_inputs_last=*/false));
    EXPECT_EQ(out_last->InputTypes().size(), 1);
    EXPECT_EQ(out_last->OutputTypes().size(), 4);
    ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs, (*out_last)({a}));
    ASSERT_EQ(outs.size(), 4);
    for (int i = 0; i < 4; ++i) {
      EXPECT_THAT(outs[i],
                  xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {10 + i})))
          << "at output " << i;
    }

    std::vector<api::ShapeInferenceValue> specs = {s32_scalar};
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    ASSERT_OK(out_last->PropagateSignature(shape_ctx));
    EXPECT_EQ(shape_ctx.outputs.size(), 4);
  }

  // All-empty input and output lists (`0` inputs, `0` outputs).
  {
    ASSERT_OK_AND_ASSIGN(auto all_empty,
                         TestPortListTransform::Create(0, 0, 0));
    EXPECT_EQ(all_empty->num_inputs(), 0);
    EXPECT_EQ(all_empty->num_outputs(), 0);
    EXPECT_TRUE(all_empty->InputTypes().empty());
    EXPECT_TRUE(all_empty->OutputTypes().empty());

    ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs,
                         (*all_empty)(absl::Span<const xla_serving::HostBuffer>{}));
    EXPECT_TRUE(outs.empty());

    api::ShapeInferenceContext shape_ctx;
    ASSERT_OK(all_empty->PropagateSignature(shape_ctx));
    EXPECT_TRUE(shape_ctx.outputs.empty());
  }

  // Empty input lists with non-empty output list (`0` -> `2`) and non-empty
  // input list with empty output list (`2` -> `0`).
  {
    ASSERT_OK_AND_ASSIGN(auto zero_in, TestPortListTransform::Create(0, 0, 2));
    EXPECT_TRUE(zero_in->InputTypes().empty());
    EXPECT_EQ(zero_in->OutputTypes().size(), 2);
    ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> outs,
                         (*zero_in)(absl::Span<const xla_serving::HostBuffer>{}));
    ASSERT_EQ(outs.size(), 2);
    EXPECT_THAT(outs[0], xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {0})));
    EXPECT_THAT(outs[1], xla_serving::HostBufferEq(CreateBuffer<int32_t>({}, {1})));

    ASSERT_OK_AND_ASSIGN(auto zero_out,
                         TestPortListTransform::Create(
                             /*prefix_in_count=*/2, /*suffix_in_count=*/0,
                             /*out_count=*/0, /*register_inputs_last=*/true));
    EXPECT_EQ(zero_out->InputTypes().size(), 2);
    EXPECT_TRUE(zero_out->OutputTypes().empty());
    ASSERT_OK_AND_ASSIGN(std::vector<xla_serving::HostBuffer> empty_outs,
                         (*zero_out)({a, b}));
    EXPECT_TRUE(empty_outs.empty());
  }

  // Empty input and output lists preceding single non-list ports.
  {
    ASSERT_OK_AND_ASSIGN(auto zero_splits, TestRaggedLikeTransform::Create(0));
    EXPECT_EQ(zero_splits->num_inputs(), 1);
    EXPECT_EQ(zero_splits->num_outputs(), 1);
    EXPECT_EQ(zero_splits->InputTypes().size(), 1);
    EXPECT_EQ(zero_splits->OutputTypes().size(), 1);

    const auto flat_vals = CreateBuffer<float>({2}, {1.5f, 2.5f});
    ASSERT_OK_AND_ASSIGN(xla_serving::HostBuffer out, (*zero_splits)(flat_vals));
    EXPECT_THAT(out, xla_serving::HostBufferEq(flat_vals));

    const api::PartialShape unknown_by_4 =
        PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(4)});
    std::vector<api::ShapeInferenceValue> specs = {
        api::HostBufferSpec{DType(DType::kF32), unknown_by_4}};
    api::ShapeInferenceContext shape_ctx{.inputs = specs};
    ASSERT_OK(zero_splits->PropagateSignature(shape_ctx));
    ASSERT_EQ(shape_ctx.outputs.size(), 1);
    EXPECT_EQ(shape_ctx.outputs[0].spec().shape, unknown_by_4);
  }
}

}  // namespace
}  // namespace xla_serving::data::kernel
