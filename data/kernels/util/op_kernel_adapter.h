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

#ifndef XLA_SERVING_DATA_KERNELS_UTIL_OP_KERNEL_ADAPTER_H_
#define XLA_SERVING_DATA_KERNELS_UTIL_OP_KERNEL_ADAPTER_H_

#include <cstddef>
#include <utility>

#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "runtime/core/default_allocator.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

// The macro is meant to simplify the conversion from TensorFlow OpKernel to
// Neptune Data Transform.
// It must be used only within the OpKernelAdapter class, and later,
// it should be rewritten as `if (!condition) { return error; }` form.
#define OP_REQUIRES(condition, error) \
  do {                                \
    if (!(condition)) return (error); \
  } while (0)

namespace xla_serving::data::kernel::migration {

// This class is meant to be used to translate the TensorFlow OpKernel API to
// the Neptune Data Transform API with less boilerplate. Later, it should be
// removed and the logic should be merged into the Transform directly.
class OpKernelAdapter {
 protected:
  explicit OpKernelAdapter() = default;

  // Delete copy and assign operators but allow move.
  OpKernelAdapter(const OpKernelAdapter&) = delete;
  OpKernelAdapter& operator=(const OpKernelAdapter&) = delete;
  OpKernelAdapter(OpKernelAdapter&&) = default;
  OpKernelAdapter& operator=(OpKernelAdapter&&) = default;
  virtual ~OpKernelAdapter() = default;

  static absl::StatusOr<xla_serving::HostBuffer*> allocate_output(
      ::xla_serving::data::composite::api::ExecuteContext& context,
      int output_index, xla::ifrt::DType dtype, const xla::ifrt::Shape& shape) {
    // Confirms that resizing `context.outputs` below never reallocates, which
    // would leave the `HostBuffer*` returned by earlier calls dangling.
    // TODO: Remove this check when OpKernelAdapter is merged into
    // TransformBase and the ExecuteContext sets the output size before any
    // output allocation.
    DCHECK_LT(static_cast<size_t>(output_index), context.outputs.capacity());
    if (context.outputs.size() <= output_index) {
      context.outputs.resize(output_index + 1);
    }
    xla_serving::HostBuffer output(dtype, shape, xla_serving::DefaultAllocator::GetInstance());
    context.outputs[output_index].Set(std::move(output));
    return &context.outputs[output_index].Get<xla_serving::HostBuffer>();
  }
};

}  // namespace xla_serving::data::kernel::migration

#endif  // XLA_SERVING_DATA_KERNELS_UTIL_OP_KERNEL_ADAPTER_H_
