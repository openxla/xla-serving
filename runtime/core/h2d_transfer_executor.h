// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef XLA_SERVING_RUNTIME_CORE_H2D_TRANSFER_EXECUTOR_H_
#define XLA_SERVING_RUNTIME_CORE_H2D_TRANSFER_EXECUTOR_H_

#include <memory>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/pjrt/pjrt_layout.h"  // from @xla
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/shape.h"  // from @xla

namespace xla_serving {

// Interface for Host-to-Device (Arena) Transfers.
// Implementations of this interface handle linear packing of HostBuffers along
// with efficient multi-slice allocation & execution to the underlying devices.
//
// NOTE: Any concrete implementation of this interface MUST be completely
// thread-safe and stateless (or internally synchronized), because
// `ExecuteTransfer` will be invoked concurrently by multiple threads from the
// inference serving thread pool.
class H2DTransferExecutor {
 public:
  // The shape and layout of the device array for a short input: a host buffer
  // that has fewer rows than the executable parameter it is passed for. See
  // `InputShapeInfo::static_shape`.
  struct StaticShape {
    // Shape of the executable parameter.
    xla::ifrt::Shape shape;
    // Layout of the executable parameter. Null means the layout that the
    // device uses for `shape` by default.
    std::shared_ptr<const xla::PjRtLayout> layout;
  };

  // Optional shape information for one input of `ExecuteTransfer`.
  struct InputShapeInfo {
    // On-device shape of the input with the device's default layout, or null
    // if it is not cached and must be computed from the input. A non-null
    // shape must match the host buffer. The caller must leave it null if
    // `static_shape` is set: the shape cached for an executable parameter
    // does not match a short input.
    std::shared_ptr<const xla::Shape> cached_on_device_shape;
    // Set for a short input: the shape and layout of its executable parameter.
    // The caller guarantees that the host buffer has the same rank as that
    // shape, at most as many rows and the same other dimensions, and that the
    // sharding of the input is on a single device.
    // The implementation must return an array of that shape and layout whose
    // first rows are the host data, or an error if it cannot. It must not
    // transfer the buffer with its own shape. It need not write the other
    // rows. They then hold whatever the device memory held before, possibly
    // the data of an earlier request, so the caller must discard everything
    // that is computed from them.
    std::optional<StaticShape> static_shape;
  };

  virtual ~H2DTransferExecutor() = default;

  // Converts the given `inputs` (HostBuffers) to XLA IFRT Arrays.
  // Returns handles to the resulting IFRT Arrays, which represent asynchronous
  // transfer operations provided by the underlying backend.
  //
  // `inputs`: The user-provided HostBuffers to transfer.
  // `input_shardings`: The exact IFRT Shardings required for these arrays.
  // `input_shape_infos`: Empty, or one entry per input.
  virtual absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings,
      absl::Span<const InputShapeInfo> input_shape_infos) const = 0;

  // Same as above, with no shape info.
  absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings) const {
    return ExecuteTransfer(inputs, input_shardings, /*input_shape_infos=*/{});
  }
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_CORE_H2D_TRANSFER_EXECUTOR_H_
