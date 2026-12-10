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

#ifndef XLA_SERVING_DATA_KERNELS_FIXED_HOST_BUFFER_TRANSFORM_H_
#define XLA_SERVING_DATA_KERNELS_FIXED_HOST_BUFFER_TRANSFORM_H_

#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>

#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/kernels/host_buffer_transform.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {

// Compile-time bounds-checked port index for `FixedSignatureContext` and
// `FixedExecuteContext`. Passing an out-of-range constant or a runtime
// variable fails at compile time.
template <size_t Limit>
class StaticPortIndex {
 public:
  template <std::integral Int>
  consteval StaticPortIndex(Int index)  // NOLINT(google-explicit-constructor)
      : index_(Validate(index)) {}

  constexpr size_t value() const { return index_; }

 private:
  template <std::integral Int>
  static consteval size_t Validate(Int index) {
    if constexpr (std::is_signed_v<Int>) {
      if (index < 0) {
        PortIndexOutOfBounds();
      }
    }
    if (static_cast<size_t>(index) >= Limit) {
      PortIndexOutOfBounds();
    }
    return static_cast<size_t>(index);
  }

  // Intentionally non-constexpr and undefined: calling this in a consteval
  // context produces a compile-time error naming `PortIndexOutOfBounds`.
  static void PortIndexOutOfBounds();

  size_t index_;
};

// Compile-time bounds-checked signature-propagation context for fixed-arity
// transforms.
template <size_t NumInputs, size_t NumOutputs>
class FixedSignatureContext {
 public:
  FixedSignatureContext(const FixedSignatureContext&) = delete;
  FixedSignatureContext& operator=(const FixedSignatureContext&) = delete;

  const api::HostBufferSpec& spec(StaticPortIndex<NumInputs> index) const {
    DCHECK_LT(index.value(), ctx_.inputs.size());
    return ctx_.inputs[index.value()].spec();
  }

  const api::PartialShape& shape(StaticPortIndex<NumInputs> index) const {
    return spec(index).shape;
  }

  xla::ifrt::DType dtype(StaticPortIndex<NumInputs> index) const {
    return spec(index).dtype;
  }

  void set_output(StaticPortIndex<NumOutputs> index, xla::ifrt::DType dtype,
                  api::PartialShape shape) {
    set_output(index, api::HostBufferSpec{dtype, std::move(shape)});
  }

  void set_output(StaticPortIndex<NumOutputs> index, api::HostBufferSpec spec) {
    DCHECK_LT(index.value(), ctx_.outputs.size());
    ctx_.outputs[index.value()] = std::move(spec);
  }

 private:
  template <typename Derived, size_t InN, size_t OutM>
  friend class FixedHostBufferTransform;

  explicit FixedSignatureContext(SignatureContext& base) : ctx_(base.ctx_) {}

  api::ShapeInferenceContext& ctx_;
};

// Compile-time bounds-checked execution context for fixed-arity transforms.
//
// Wraps `ExecuteContext` by composition so runtime-indexed and port-list
// accessors are not exposed. `allocate_output` keeps the `absl::StatusOr`
// return type so kernels handle allocation identically on both context types.
template <size_t NumInputs, size_t NumOutputs>
class FixedExecuteContext {
 public:
  FixedExecuteContext(const FixedExecuteContext&) = delete;
  FixedExecuteContext& operator=(const FixedExecuteContext&) = delete;

  const xla_serving::HostBuffer& input(StaticPortIndex<NumInputs> index) const {
    DCHECK_LT(index.value(), base_.ctx_.inputs.size());
    return base_.ctx_.inputs[index.value()].template Get<xla_serving::HostBuffer>();
  }

  absl::StatusOr<xla_serving::HostBuffer*> allocate_output(
      StaticPortIndex<NumOutputs> index, xla::ifrt::DType dtype,
      const xla::ifrt::Shape& shape) {
    return base_.allocate_output(index.value(), dtype, shape);
  }

  void set_output(StaticPortIndex<NumOutputs> index, xla_serving::HostBuffer buffer) {
    DCHECK_LT(index.value(), base_.ctx_.outputs.size());
    base_.ctx_.outputs[index.value()].Set(std::move(buffer));
  }

 private:
  template <typename Derived, size_t InN, size_t OutM>
  friend class FixedHostBufferTransform;

  explicit FixedExecuteContext(ExecuteContext& base) : base_(base) {}

  ExecuteContext& base_;
};

// CRTP convenience base for transforms with compile-time fixed input and output
// `HostBuffer` port counts.
//
// If `Derived` defines `static ... StaticInputConstraints()`, the default
// constructor automatically wires those constraints; otherwise all `NumInputs`
// ports default to unconstrained `HostBuffer`s.
template <typename Derived, size_t NumInputs, size_t NumOutputs = 1>
class ND_EXPORT_SYMBOL FixedHostBufferTransform : public HostBufferTransform {
 protected:
  FixedHostBufferTransform() {
    if constexpr (requires { Derived::StaticInputConstraints(); }) {
      auto constraints = Derived::StaticInputConstraints();
      if constexpr (requires {
                      typename std::tuple_size<decltype(constraints)>::type;
                    }) {
        static_assert(std::tuple_size_v<decltype(constraints)> == NumInputs,
                      "StaticInputConstraints() size must equal NumInputs");
      }
      CHECK_EQ(std::size(constraints), NumInputs)
          << "FixedHostBufferTransform expects " << NumInputs
          << " input constraints, got " << std::size(constraints);
      for (auto& constraint : constraints) {
        AddInput(std::move(constraint));
      }
    } else if constexpr (NumInputs > 0) {
      for (size_t i = 0; i < NumInputs; ++i) {
        AddInput();
      }
    }
    if constexpr (NumOutputs > 0) {
      for (size_t i = 0; i < NumOutputs; ++i) {
        AddOutput();
      }
    }
  }

  // Subclasses must implement `PropagateSignatureImpl` and `ExecuteImpl`, and
  // may optionally override `ValidateDTypes`.
  virtual absl::Status ValidateDTypes(
      const std::array<xla::ifrt::DType, NumInputs>& dtypes) const {
    return absl::OkStatus();
  }

  virtual absl::Status PropagateSignatureImpl(
      FixedSignatureContext<NumInputs, NumOutputs>& ctx) const = 0;
  virtual absl::Status ExecuteImpl(
      FixedExecuteContext<NumInputs, NumOutputs>& ctx) = 0;

 private:
  template <size_t... Is>
  static std::array<xla::ifrt::DType, NumInputs> MakeDTypeArray(
      [[maybe_unused]] absl::Span<const xla::ifrt::DType> dtypes,
      std::index_sequence<Is...>) {
    if constexpr (NumInputs == 0) {
      return {};
    } else {
      return {{dtypes[Is]...}};
    }
  }

  // Overrides of `HostBufferTransform`'s virtual hooks that adapt and forward
  // to the fixed-arity overloads above.
  absl::Status ValidateDTypes(
      absl::Span<const xla::ifrt::DType> dtypes) const final {
    DCHECK_EQ(dtypes.size(), NumInputs);
    return ValidateDTypes(
        MakeDTypeArray(dtypes, std::make_index_sequence<NumInputs>{}));
  }

  absl::Status PropagateSignatureImpl(SignatureContext& ctx) const final {
    FixedSignatureContext<NumInputs, NumOutputs> fixed_ctx(ctx);
    return PropagateSignatureImpl(fixed_ctx);
  }

  absl::Status ExecuteImpl(ExecuteContext& ctx) final {
    FixedExecuteContext<NumInputs, NumOutputs> fixed_ctx(ctx);
    return ExecuteImpl(fixed_ctx);
  }

  using HostBufferTransform::AddInput;
  using HostBufferTransform::AddInputList;
  using HostBufferTransform::AddOutput;
  using HostBufferTransform::AddOutputList;
  using HostBufferTransform::InputListDTypes;
  using HostBufferTransform::PropagateSignatureImpl;
};

}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_FIXED_HOST_BUFFER_TRANSFORM_H_
