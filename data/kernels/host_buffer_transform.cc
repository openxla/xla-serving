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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @abseil-cpp
#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/str_join.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/processor/cc/core/transform_registry.h"  // from @xla_serving
#include "runtime/core/default_allocator.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {

using ::xla_serving::data::composite::core::InputConstraint;

namespace {

const internal::NamedPortSlice* FindNamedSlice(
    absl::Span<const internal::NamedPortSlice> slices, absl::string_view name) {
  for (const auto& slice : slices) {
    if (slice.name == name) {
      return &slice;
    }
  }
  return nullptr;
}

// Looks up a named port list registered via `AddInputList()` or
// `AddOutputList()`; `kind` names the list kind in the NotFound error.
absl::StatusOr<const internal::NamedPortSlice*> LookupSlice(
    absl::Span<const internal::NamedPortSlice> slices, absl::string_view kind,
    absl::string_view name) {
  const internal::NamedPortSlice* slice = FindNamedSlice(slices, name);
  if (slice == nullptr) {
    return absl::NotFoundError(absl::StrCat("Unknown ", kind, " '", name, "'"));
  }
  return slice;
}

// Formats an input port label for error messages ("'name'" or the port index).
// Only called on error paths so successful validation never builds strings.
std::string PortLabel(const InputConstraint& constraint, size_t index) {
  if (constraint.name.empty()) {
    return absl::StrCat(index);
  }
  return absl::StrCat("'", constraint.name, "'");
}

absl::Status CheckIndex(absl::string_view what, size_t index, size_t size) {
  if (index < size) {
    return absl::OkStatus();
  }
  return absl::OutOfRangeError(
      absl::StrCat(what, " index ", index, " out of range for size ", size));
}

absl::Status ValidateArity(size_t expected, size_t actual) {
  if (actual == expected) {
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError(
      absl::StrCat("expects ", expected, expected == 1 ? " input" : " inputs",
                   ", got ", actual));
}

// Trace-time (`api::HostBufferSpec`) and runtime (`xla_serving::HostBuffer`) accessors
// shared by `ValidatePort` and `HostBufferTransform::ValidateInputs`.
const api::HostBufferSpec* GetPort(const api::ShapeInferenceValue& input) {
  return input.IsSpec() ? &input.spec() : nullptr;
}
const xla_serving::HostBuffer* GetPort(const api::Value& input) {
  return input.IsType<xla_serving::HostBuffer>() ? &input.Get<xla_serving::HostBuffer>()
                                         : nullptr;
}
xla::ifrt::DType GetDType(const api::HostBufferSpec& port) {
  return port.dtype;
}
xla::ifrt::DType GetDType(const xla_serving::HostBuffer& port) { return port.dtype(); }
const api::PartialShape& GetShape(const api::HostBufferSpec& port) {
  return port.shape;
}
const xla::ifrt::Shape& GetShape(const xla_serving::HostBuffer& port) {
  return port.shape();
}

// Whether a trace-time (`api::Dim`) or runtime (`int64_t`) dimension can match
// `expected`. Unknown dimensions match any size.
bool IsCompatible(const api::Dim& expected, const api::Dim& dim) {
  return !expected.IsKnown() || !dim.IsKnown() || expected == dim;
}
bool IsCompatible(const api::Dim& expected, int64_t dim) {
  return !expected.IsKnown() || *expected.Value() == dim;
}

// Validates one input port's dtype, rank, and statically known dimensions
// against `constraint`.
template <typename PortT>
absl::Status ValidatePort(const InputConstraint& constraint, size_t index,
                          const PortT& port) {
  const xla::ifrt::DType dtype = GetDType(port);
  if (!constraint.allowed_dtypes.empty()) {
    if (!absl::c_linear_search(constraint.allowed_dtypes, dtype.kind()))
        [[unlikely]] {
      return absl::InvalidArgumentError(absl::StrCat(
          "Input ", PortLabel(constraint, index),
          " has unsupported dtype: ", dtype, " (allowed: ",
          absl::StrJoin(constraint.allowed_dtypes, ", ",
                        [](std::string* out, xla::ifrt::DType::Kind kind) {
                          absl::StrAppend(out, xla::ifrt::DType(kind));
                        }),
          ")"));
    }
  }
  if (!constraint.expected_shape.has_value()) {
    return absl::OkStatus();
  }
  const api::PartialShape::Dimensions& expected = *constraint.expected_shape;
  const auto& shape = GetShape(port);
  const auto dims = shape.dims();
  if (dims.size() != expected.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input ", PortLabel(constraint, index), ": Shape must be rank ",
        expected.size(), " but is rank ", dims.size()));
  }
  for (size_t d = 0; d < dims.size(); ++d) {
    if (!IsCompatible(expected[d], dims[d])) {
      return absl::InvalidArgumentError(
          absl::StrCat("Input ", PortLabel(constraint, index), ": shape ",
                       shape, " is not compatible with expected shape [",
                       absl::StrJoin(expected, ","), "]"));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status SignatureContext::OutputList::set(size_t index,
                                               xla::ifrt::DType dtype,
                                               api::PartialShape shape) {
  return set(index, api::HostBufferSpec{dtype, std::move(shape)});
}

absl::Status SignatureContext::OutputList::set(size_t index,
                                               api::HostBufferSpec spec) {
  RETURN_IF_ERROR(CheckIndex("Signature output list", index, values_.size()));
  values_[index] = std::move(spec);
  return absl::OkStatus();
}

absl::StatusOr<api::HostBufferSpec> SignatureContext::get_spec(
    size_t index) const {
  RETURN_IF_ERROR(CheckIndex("Signature input", index, ctx_.inputs.size()));
  return ctx_.inputs[index].spec();
}

absl::StatusOr<SignatureContext::InputList> SignatureContext::input_list(
    absl::string_view name) const {
  ASSIGN_OR_RETURN(const internal::NamedPortSlice* slice,
                   LookupSlice(input_slices_, "signature input list", name));
  return InputList(ctx_.inputs.subspan(slice->offset, slice->count));
}

absl::Status SignatureContext::set_output(size_t index, xla::ifrt::DType dtype,
                                          api::PartialShape shape) {
  return set_output(index, api::HostBufferSpec{dtype, std::move(shape)});
}

absl::Status SignatureContext::set_output(size_t index,
                                          api::HostBufferSpec spec) {
  RETURN_IF_ERROR(CheckIndex("Signature output", index, ctx_.outputs.size()));
  ctx_.outputs[index] = std::move(spec);
  return absl::OkStatus();
}

absl::StatusOr<SignatureContext::OutputList> SignatureContext::output_list(
    absl::string_view name) {
  ASSIGN_OR_RETURN(const internal::NamedPortSlice* slice,
                   LookupSlice(output_slices_, "signature output list", name));
  return OutputList(
      absl::MakeSpan(ctx_.outputs).subspan(slice->offset, slice->count));
}

absl::Status ExecuteContext::OutputList::set(size_t index,
                                             xla_serving::HostBuffer buffer) {
  RETURN_IF_ERROR(CheckIndex("Output list", index, values_.size()));
  values_[index].Set(std::move(buffer));
  return absl::OkStatus();
}

absl::StatusOr<const xla_serving::HostBuffer*> ExecuteContext::input_ptr(
    size_t index) const {
  RETURN_IF_ERROR(CheckIndex("Input", index, ctx_.inputs.size()));
  return &ctx_.inputs[index].Get<xla_serving::HostBuffer>();
}

absl::StatusOr<ExecuteContext::InputList> ExecuteContext::input_list(
    absl::string_view name) const {
  ASSIGN_OR_RETURN(const internal::NamedPortSlice* slice,
                   LookupSlice(input_slices_, "input list", name));
  return InputList(ctx_.inputs.subspan(slice->offset, slice->count));
}

absl::Status ExecuteContext::set_output(size_t index, xla_serving::HostBuffer buffer) {
  RETURN_IF_ERROR(CheckIndex("Output", index, ctx_.outputs.size()));
  ctx_.outputs[index].Set(std::move(buffer));
  return absl::OkStatus();
}

absl::StatusOr<xla_serving::HostBuffer*> ExecuteContext::allocate_output(
    size_t index, xla::ifrt::DType dtype, const xla::ifrt::Shape& shape) {
  RETURN_IF_ERROR(CheckIndex("Output", index, ctx_.outputs.size()));
  xla_serving::HostBuffer output(dtype, shape, xla_serving::DefaultAllocator::GetInstance());
  ctx_.outputs[index].Set(std::move(output));
  return &ctx_.outputs[index].Get<xla_serving::HostBuffer>();
}

absl::StatusOr<ExecuteContext::OutputList> ExecuteContext::output_list(
    absl::string_view name) {
  ASSIGN_OR_RETURN(const internal::NamedPortSlice* slice,
                   LookupSlice(output_slices_, "output list", name));
  return OutputList(
      absl::MakeSpan(ctx_.outputs).subspan(slice->offset, slice->count));
}

void HostBufferTransform::EnsureTypeInfoCapacity() {
  port_type_infos_.resize(std::max(input_constraints_.size(), num_outputs_),
                          api::CreateTypeInfo<xla_serving::HostBuffer>());
}

size_t HostBufferTransform::AddInput(InputConstraint constraint) {
  CHECK(!constraint.is_list)
      << "HostBufferTransform ports must be single HostBuffers "
         "(is_list == false)";
  const size_t index = input_constraints_.size();
  input_constraints_.push_back(std::move(constraint));
  EnsureTypeInfoCapacity();
  return index;
}

void HostBufferTransform::AddInputList(absl::string_view name, size_t count,
                                       InputConstraint element_constraint) {
  CHECK(!name.empty()) << "Input list name must not be empty";
  CHECK(!element_constraint.is_list)
      << "HostBufferTransform ports must be single HostBuffers "
         "(is_list == false)";
  CHECK_EQ(FindNamedSlice(input_slices_, name), nullptr)
      << "Duplicate input list name: " << name;
  const size_t offset = input_constraints_.size();
  input_slices_.push_back(internal::NamedPortSlice{
      .name = std::string(name),
      .offset = offset,
      .count = count,
  });
  input_constraints_.reserve(offset + count);
  for (size_t i = 0; i < count; ++i) {
    InputConstraint port_constraint = element_constraint;
    port_constraint.name = absl::StrCat(name, "[", i, "]");
    input_constraints_.push_back(std::move(port_constraint));
  }
  EnsureTypeInfoCapacity();
}

size_t HostBufferTransform::AddOutput() {
  const size_t index = num_outputs_++;
  EnsureTypeInfoCapacity();
  return index;
}

void HostBufferTransform::AddOutputList(absl::string_view name, size_t count) {
  CHECK(!name.empty()) << "Output list name must not be empty";
  CHECK_EQ(FindNamedSlice(output_slices_, name), nullptr)
      << "Duplicate output list name: " << name;
  const size_t offset = num_outputs_;
  output_slices_.push_back(internal::NamedPortSlice{
      .name = std::string(name),
      .offset = offset,
      .count = count,
  });
  num_outputs_ += count;
  EnsureTypeInfoCapacity();
}

absl::StatusOr<absl::Span<const xla::ifrt::DType>>
HostBufferTransform::InputListDTypes(
    absl::string_view name, absl::Span<const xla::ifrt::DType> dtypes) const {
  ASSIGN_OR_RETURN(const internal::NamedPortSlice* slice,
                   LookupSlice(input_slices_, "input list", name));
  if (slice->offset + slice->count > dtypes.size()) {
    return absl::OutOfRangeError(
        absl::StrCat("Input list '", name, "' slice [", slice->offset, ", ",
                     slice->offset + slice->count, ") out of range for ",
                     dtypes.size(), " dtypes"));
  }
  return dtypes.subspan(slice->offset, slice->count);
}

absl::Span<const api::TypeInfo> HostBufferTransform::InputTypes() const {
  return absl::MakeConstSpan(port_type_infos_)
      .subspan(0, input_constraints_.size());
}

absl::Span<const api::TypeInfo> HostBufferTransform::OutputTypes() const {
  return absl::MakeConstSpan(port_type_infos_).subspan(0, num_outputs_);
}

absl::string_view HostBufferTransform::TransformName() const {
  if (absl::StatusOr<const ::xla_serving::data::composite::core::
                         TransformFactoryHolder* absl_nonnull>
          holder = GetTransformFactoryHolder();
      holder.ok()) {
    return (*holder)->name();
  }
  return DebugString();
}

absl::Status HostBufferTransform::PrefixWithTransformName(
    const absl::Status& status) const {
  return absl::Status(status.code(),
                      absl::StrCat(TransformName(), ": ", status.message()));
}

template <typename InputT>
absl::Status HostBufferTransform::ValidateInputs(
    absl::Span<const InputT> inputs) const {
  RETURN_IF_ERROR(ValidateArity(input_constraints_.size(), inputs.size()));
  absl::InlinedVector<xla::ifrt::DType, 8> input_dtypes;
  input_dtypes.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const InputConstraint& constraint = input_constraints_[i];
    const auto* port = GetPort(inputs[i]);
    if (port == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("expects tensor inputs; got non-tensor for input ",
                       PortLabel(constraint, i)));
    }
    RETURN_IF_ERROR(ValidatePort(constraint, i, *port));
    input_dtypes.push_back(GetDType(*port));
  }
  return ValidateDTypes(input_dtypes);
}

absl::Status HostBufferTransform::PropagateSignature(
    api::ShapeInferenceContext& context) const {
  if (absl::Status status = PropagateSignatureImpl(context); !status.ok()) {
    return PrefixWithTransformName(status);
  }
  return absl::OkStatus();
}

absl::Status HostBufferTransform::PropagateSignatureImpl(
    api::ShapeInferenceContext& context) const {
  RETURN_IF_ERROR(ValidateInputs(absl::MakeConstSpan(context.inputs)));
  context.outputs.clear();
  context.outputs.resize(num_outputs_);
  SignatureContext sig_ctx(context, input_slices_, output_slices_);
  RETURN_IF_ERROR(PropagateSignatureImpl(sig_ctx));
  for (size_t j = 0; j < num_outputs_; ++j) {
    if (!context.outputs[j].IsSpec()) {
      return absl::InternalError(
          absl::StrCat("did not populate output spec ", j));
    }
  }
  return absl::OkStatus();
}

absl::Status HostBufferTransform::Execute(api::ExecuteContext& context) {
  if (absl::Status status = ValidateInputs(absl::MakeConstSpan(context.inputs));
      !status.ok()) {
    return PrefixWithTransformName(status);
  }
  context.outputs.clear();
  context.outputs.resize(num_outputs_);
  ExecuteContext exec_ctx(context, input_slices_, output_slices_);
  if (absl::Status status = ExecuteImpl(exec_ctx); !status.ok()) {
    return PrefixWithTransformName(status);
  }
  for (size_t j = 0; j < num_outputs_; ++j) {
    if (!context.outputs[j].IsType<xla_serving::HostBuffer>()) {
      return PrefixWithTransformName(
          absl::InternalError(absl::StrCat("did not populate output ", j)));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<xla_serving::HostBuffer>> HostBufferTransform::operator()(
    absl::Span<const xla_serving::HostBuffer> inputs) {
  absl::InlinedVector<api::Value, 4> values;
  values.reserve(inputs.size());
  for (const xla_serving::HostBuffer& hb : inputs) {
    values.emplace_back(hb);
  }
  api::ExecuteContext context = {.inputs = values};
  RETURN_IF_ERROR(Execute(context));
  std::vector<xla_serving::HostBuffer> outputs;
  outputs.reserve(context.outputs.size());
  for (api::Value& out : context.outputs) {
    outputs.push_back(std::move(out.Get<xla_serving::HostBuffer>()));
  }
  return outputs;
}

}  // namespace xla_serving::data::kernel
