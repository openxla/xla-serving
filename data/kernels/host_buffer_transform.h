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

#ifndef XLA_SERVING_DATA_KERNELS_HOST_BUFFER_TRANSFORM_H_
#define XLA_SERVING_DATA_KERNELS_HOST_BUFFER_TRANSFORM_H_

#include <array>
#include <concepts>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/processor/cc/core/transform_registry.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {

class HostBufferTransform;
template <size_t NumInputs, size_t NumOutputs>
class FixedSignatureContext;
template <size_t NumInputs, size_t NumOutputs>
class FixedExecuteContext;

namespace internal {
struct NamedPortSlice {
  std::string name;
  size_t offset = 0;
  size_t count = 0;
};
}  // namespace internal

// Validated signature-propagation context for
// `HostBufferTransform::PropagateSignatureImpl`.
//
// Constructed only by `HostBufferTransform` after verifying input arity,
// `IsSpec()` on every input, all `InputConstraint`s, and `ValidateDTypes()`,
// and after pre-sizing `outputs` to `num_outputs()`.
class ND_EXPORT_SYMBOL SignatureContext {
 public:
  // Read-only view over a named contiguous slice of validated `HostBufferSpec`
  // inputs during signature propagation.
  class InputList {
   public:
    size_t size() const { return values_.size(); }

    const api::HostBufferSpec& spec(size_t index) const {
      CHECK_LT(index, values_.size());
      return values_[index].spec();
    }
    const api::PartialShape& shape(size_t index) const {
      return spec(index).shape;
    }
    xla::ifrt::DType dtype(size_t index) const { return spec(index).dtype; }

   private:
    friend class SignatureContext;
    explicit InputList(absl::Span<const api::ShapeInferenceValue> values)
        : values_(values) {}

    absl::Span<const api::ShapeInferenceValue> values_;
  };

  // Mutable view over a named contiguous slice of pre-sized `HostBufferSpec`
  // outputs during signature propagation.
  class OutputList {
   public:
    size_t size() const { return values_.size(); }

    absl::Status set(size_t index, xla::ifrt::DType dtype,
                     api::PartialShape shape);
    absl::Status set(size_t index, api::HostBufferSpec spec);

   private:
    friend class SignatureContext;
    explicit OutputList(absl::Span<api::ShapeInferenceValue> values)
        : values_(values) {}

    absl::Span<api::ShapeInferenceValue> values_;
  };

  SignatureContext(const SignatureContext&) = delete;
  SignatureContext& operator=(const SignatureContext&) = delete;

  absl::StatusOr<api::HostBufferSpec> get_spec(size_t index) const;
  absl::StatusOr<InputList> input_list(absl::string_view name) const;

  absl::Status set_output(size_t index, xla::ifrt::DType dtype,
                          api::PartialShape shape);
  absl::Status set_output(size_t index, api::HostBufferSpec spec);
  absl::StatusOr<OutputList> output_list(absl::string_view name);

 private:
  friend class HostBufferTransform;
  template <size_t NumInputs, size_t NumOutputs>
  friend class FixedSignatureContext;

  SignatureContext(api::ShapeInferenceContext& shape_ctx,
                   absl::Span<const internal::NamedPortSlice> input_slices,
                   absl::Span<const internal::NamedPortSlice> output_slices)
      : ctx_(shape_ctx),
        input_slices_(input_slices),
        output_slices_(output_slices) {}

  api::ShapeInferenceContext& ctx_;
  absl::Span<const internal::NamedPortSlice> input_slices_;
  absl::Span<const internal::NamedPortSlice> output_slices_;
};

// Validated execution context for `HostBufferTransform::ExecuteImpl`.
//
// Constructed only by `HostBufferTransform` after verifying input arity,
// `IsType<xla_serving::HostBuffer>()` on every input, all `InputConstraint`s, and
// `ValidateDTypes()`, and after pre-sizing `outputs` to `num_outputs()` so
// `allocate_output` pointers never dangle on reallocation.
class ND_EXPORT_SYMBOL ExecuteContext {
 public:
  // Read-only view over a named contiguous slice of validated `HostBuffer`
  // inputs (mirroring TensorFlow's `OpInputList`, e.g. for `AddN` or Ragged
  // `nested_splits`).
  class InputList {
   public:
    // Minimal iterator yielding `const xla_serving::HostBuffer&` for range-`for`.
    class Iterator {
     public:
      explicit Iterator(absl::Span<const api::Value>::iterator it) : it_(it) {}

      const xla_serving::HostBuffer& operator*() const {
        return it_->Get<xla_serving::HostBuffer>();
      }
      Iterator& operator++() {
        ++it_;
        return *this;
      }
      friend bool operator==(Iterator, Iterator) = default;

     private:
      absl::Span<const api::Value>::iterator it_;
    };

    size_t size() const { return values_.size(); }

    const xla_serving::HostBuffer& operator[](size_t index) const {
      CHECK_LT(index, values_.size());
      return values_[index].Get<xla_serving::HostBuffer>();
    }

    Iterator begin() const { return Iterator(values_.begin()); }
    Iterator end() const { return Iterator(values_.end()); }

   private:
    friend class ExecuteContext;
    explicit InputList(absl::Span<const api::Value> values) : values_(values) {}

    absl::Span<const api::Value> values_;
  };

  // Mutable view over a named contiguous slice of pre-sized `HostBuffer`
  // outputs (mirroring TensorFlow's `OpOutputList`, e.g. for `Split` or Ragged
  // outputs).
  class OutputList {
   public:
    size_t size() const { return values_.size(); }

    absl::Status set(size_t index, xla_serving::HostBuffer buffer);

   private:
    friend class ExecuteContext;
    explicit OutputList(absl::Span<api::Value> values) : values_(values) {}

    absl::Span<api::Value> values_;
  };

  ExecuteContext(const ExecuteContext&) = delete;
  ExecuteContext& operator=(const ExecuteContext&) = delete;

  size_t num_inputs() const { return ctx_.inputs.size(); }
  // Equals the transform's `num_outputs()`: `HostBufferTransform::Execute()`
  // sizes `outputs` before calling `ExecuteImpl()`.
  size_t num_outputs() const { return ctx_.outputs.size(); }

  absl::StatusOr<const xla_serving::HostBuffer*> input_ptr(size_t index) const;
  absl::StatusOr<InputList> input_list(absl::string_view name) const;

  absl::Status set_output(size_t index, xla_serving::HostBuffer buffer);
  absl::StatusOr<xla_serving::HostBuffer*> allocate_output(
      size_t index, xla::ifrt::DType dtype, const xla::ifrt::Shape& shape);
  absl::StatusOr<OutputList> output_list(absl::string_view name);

 private:
  friend class HostBufferTransform;
  template <size_t NumInputs, size_t NumOutputs>
  friend class FixedExecuteContext;

  ExecuteContext(api::ExecuteContext& exec_ctx,
                 absl::Span<const internal::NamedPortSlice> input_slices,
                 absl::Span<const internal::NamedPortSlice> output_slices)
      : ctx_(exec_ctx),
        input_slices_(input_slices),
        output_slices_(output_slices) {}

  api::ExecuteContext& ctx_;
  absl::Span<const internal::NamedPortSlice> input_slices_;
  absl::Span<const internal::NamedPortSlice> output_slices_;
};

// Base class for transforms whose inputs and outputs are all `xla_serving::HostBuffer`
// ports (with static or graph-construction-time arity).
//
// Centralizes `InputTypes()`, `OutputTypes()`, input
// arity/`HostBuffer`/`IsSpec` checks, `InputConstraint` and `ValidateDTypes()`
// validation, pre-sized output buffers, and C++ test/benchmark `operator()`
// wrappers.
class ND_EXPORT_SYMBOL HostBufferTransform
    : public ::xla_serving::data::composite::TransformBase {
 public:
  size_t num_inputs() const { return input_constraints_.size(); }
  size_t num_outputs() const { return num_outputs_; }

  absl::Span<const api::TypeInfo> InputTypes() const final;
  absl::Span<const api::TypeInfo> OutputTypes() const final;

  absl::Status PropagateSignature(
      api::ShapeInferenceContext& context) const final;
  absl::Status Execute(api::ExecuteContext& context) final;

  // C++ convenience wrappers over `Execute()` for unit tests and benchmarks
  // (not used by graph execution or pybind; overloaded so `&T::operator()`
  // stays ill-formed for `TransformRegistrar` and `transform_pybind.h`).
  // Non-`const` because `Execute()` may mutate stateful transforms.
  absl::StatusOr<std::vector<xla_serving::HostBuffer>> operator()(
      absl::Span<const xla_serving::HostBuffer> inputs);

  template <typename... Buffers>
    requires(std::same_as<std::remove_cvref_t<Buffers>, xla_serving::HostBuffer> && ...)
  absl::StatusOr<xla_serving::HostBuffer> operator()(Buffers&&... inputs) {
    if (num_outputs_ != 1) {
      return absl::FailedPreconditionError(absl::StrCat(
          TransformName(), " produces ", num_outputs_,
          " outputs; pass a Span/initializer_list to operator() instead"));
    }
    const std::array<xla_serving::HostBuffer, sizeof...(Buffers)> args = {
        xla_serving::HostBuffer(std::forward<Buffers>(inputs))...};
    absl::StatusOr<std::vector<xla_serving::HostBuffer>> outputs =
        (*this)(absl::MakeConstSpan(args));
    if (!outputs.ok()) {
      return outputs.status();
    }
    return std::move((*outputs)[0]);
  }

 protected:
  HostBufferTransform() = default;

  // Imperative port builders for single ports and named dynamic port lists
  // (e.g. `AddN`, `Split`, Ragged `nested_splits`, `SparseConcat`).
  size_t AddInput(
      ::xla_serving::data::composite::core::InputConstraint constraint = {});
  void AddInputList(absl::string_view name, size_t count,
                    ::xla_serving::data::composite::core::InputConstraint
                        element_constraint = {});
  size_t AddOutput();
  void AddOutputList(absl::string_view name, size_t count);

  // Returns the contiguous subspan of `dtypes` corresponding to the named
  // input list registered via `AddInputList(name, ...)`.
  absl::StatusOr<absl::Span<const xla::ifrt::DType>> InputListDTypes(
      absl::string_view name, absl::Span<const xla::ifrt::DType> dtypes) const;

  // Cross-port or custom input DType validation, invoked after per-port
  // `InputConstraint` checks.
  virtual absl::Status ValidateDTypes(
      absl::Span<const xla::ifrt::DType> dtypes) const {
    return absl::OkStatus();
  }

  virtual absl::Status PropagateSignatureImpl(SignatureContext& ctx) const = 0;
  virtual absl::Status ExecuteImpl(ExecuteContext& ctx) = 0;

  // Seals `TransformBase::PropagateSignatureImpl`; subclasses implement
  // `PropagateSignatureImpl(SignatureContext&)` instead. Kept `protected` so
  // `FixedHostBufferTransform` can bring the overload set into scope via
  // `using HostBufferTransform::PropagateSignatureImpl` under
  // `-Woverloaded-virtual`.
  absl::Status PropagateSignatureImpl(
      api::ShapeInferenceContext& context) const final;

 private:
  void EnsureTypeInfoCapacity();
  absl::string_view TransformName() const;
  absl::Status PrefixWithTransformName(const absl::Status& status) const;
  // Validates arity, port types, `InputConstraint`s, and `ValidateDTypes()` for
  // trace-time (`api::ShapeInferenceValue`) or runtime (`api::Value`) inputs.
  template <typename InputT>
  absl::Status ValidateInputs(absl::Span<const InputT> inputs) const;

  size_t num_outputs_ = 0;
  std::vector<::xla_serving::data::composite::core::InputConstraint>
      input_constraints_;
  std::vector<internal::NamedPortSlice> input_slices_;
  std::vector<internal::NamedPortSlice> output_slices_;
  // `xla_serving::HostBuffer` type infos backing `InputTypes()` and `OutputTypes()`,
  // sized to `max(num_inputs(), num_outputs())`.
  std::vector<api::TypeInfo> port_type_infos_;
};

}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_HOST_BUFFER_TRANSFORM_H_
