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
#include <vector>

#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/array.h"  // from @xla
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
  virtual ~H2DTransferExecutor() = default;

  // Converts the given `inputs` (HostBuffers) to XLA IFRT Arrays.
  // Returns handles to the resulting IFRT Arrays, which represent asynchronous
  // transfer operations provided by the underlying backend.
  //
  // `inputs`: The user-provided HostBuffers to transfer.
  // `input_shardings`: The exact IFRT Shardings required for these arrays.
  // `cached_on_device_shapes`: Empty, or one entry per input: the on-device
  //   shape of that input with the device's default layout, or null if it is
  //   not cached and must be computed from the input.
  virtual absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings,
      absl::Span<const std::shared_ptr<const xla::Shape>>
          cached_on_device_shapes) const = 0;

  // Same as above, with no cached shapes.
  absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings) const {
    return ExecuteTransfer(inputs, input_shardings,
                           /*cached_on_device_shapes=*/{});
  }
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_CORE_H2D_TRANSFER_EXECUTOR_H_
