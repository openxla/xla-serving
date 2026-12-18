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

#ifndef XLA_SERVING_RUNTIME_CORE_BATCHED_H2D_TRANSFER_EXECUTOR_H_
#define XLA_SERVING_RUNTIME_CORE_BATCHED_H2D_TRANSFER_EXECUTOR_H_

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @abseil-cpp
#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/h2d_transfer_executor.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_client.h"  // from @xla
#include "xla/shape.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla

namespace xla_serving {

// DEPRECATED: Use `ArenaH2DTransferExecutor` instead.
//
// Executor that groups and issues batched host-to-device transfers.
// This implementation groups HostBuffers targeted for the same devices and
// delegates them as a batched multi-slice allocation to the IFRT client.
class ABSL_DEPRECATED("Use ArenaH2DTransferExecutor instead.")
    BatchedH2DTransferExecutor : public H2DTransferExecutor {
 public:
  struct Options {};

  static absl::StatusOr<std::unique_ptr<H2DTransferExecutor>> Create(
      xla::ifrt::Client* client,
      tsl::thread::ThreadPool* absl_nonnull thread_pool, Options options);

  ~BatchedH2DTransferExecutor() override = default;

  using H2DTransferExecutor::ExecuteTransfer;

  // Ignores `cached_on_device_shapes`.
  absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings,
      absl::Span<const std::shared_ptr<const xla::Shape>>
          cached_on_device_shapes) const override;

 private:
  BatchedH2DTransferExecutor(xla::ifrt::PjRtCompatibleClient* client,
                             tsl::thread::ThreadPool* absl_nonnull thread_pool,
                             Options options);

  xla::ifrt::PjRtCompatibleClient* client_;  // Not owned.
  tsl::thread::ThreadPool* absl_nonnull thread_pool_;  // Not owned.
  Options options_;
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_CORE_BATCHED_H2D_TRANSFER_EXECUTOR_H_
