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
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla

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
  // `ExecuteTransfer`.
  struct StaticShape {
    // Shape of the executable parameter.
    xla::ifrt::Shape shape;
    // Layout of the executable parameter. Null means the layout that the
    // device uses for `shape` by default.
    std::shared_ptr<const xla::PjRtLayout> layout;
  };

  virtual ~H2DTransferExecutor() = default;

  // Converts the given `inputs` (HostBuffers) to XLA IFRT Arrays.
  // Returns handles to the resulting IFRT Arrays, which represent asynchronous
  // transfer operations provided by the underlying backend.
  //
  // `inputs`: The user-provided HostBuffers to transfer.
  // `input_shardings`: The exact IFRT Shardings required for these arrays.
  // `static_shapes`: Either empty, or one entry per input. A set entry marks a
  //   short input and gives the shape and layout of its executable parameter.
  //   The caller guarantees that the host buffer has the same rank as that
  //   shape, at most as many rows and the same other dimensions, and that the
  //   sharding of the input is on a single device.
  //   The implementation must return an array of that shape and layout whose
  //   first rows are the host data, or an error if it cannot. It must not
  //   transfer the buffer with its own shape. It need not write the other
  //   rows. They then hold whatever the device memory held before, possibly
  //   the data of an earlier request, so the caller must discard everything
  //   that is computed from them.
  virtual absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings,
      absl::Span<const std::optional<StaticShape>> static_shapes) const = 0;
};

// Factory interface for creating an `H2DTransferExecutor`.
class H2DTransferExecutorFactory {
 public:
  virtual ~H2DTransferExecutorFactory() = default;

  // Creates the `H2DTransferExecutor`.
  //
  // `client`: The IFRT client used for allocation/transfer.
  // `device_list`: The devices targeted for this execution.
  // `thread_pool`: A thread pool to use for concurrent packing/conversion.
  virtual absl::StatusOr<std::unique_ptr<H2DTransferExecutor>> Create(
      xla::ifrt::Client* client,
      xla::ifrt::DeviceListRef device_list,
      tsl::thread::ThreadPool* thread_pool) = 0;
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_CORE_H2D_TRANSFER_EXECUTOR_H_
