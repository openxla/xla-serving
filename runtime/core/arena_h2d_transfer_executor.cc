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

#include "runtime/core/arena_h2d_transfer_executor.h"  // from @xla_serving

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/memory/memory.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/h2d_transfer_executor.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/sharding_utils.h"  // from @xla_serving
#include "xla/hlo/ir/hlo_sharding.h"  // from @xla
#include "xla/pjrt/common_pjrt_client.h"  // from @xla
#include "xla/pjrt/device_event.h"  // from @xla
#include "xla/pjrt/host_memory_allocator.h"  // from @xla
#include "xla/pjrt/pjrt_client.h"  // from @xla
#include "xla/pjrt/pjrt_compiler.h"  // from @xla
#include "xla/pjrt/pjrt_layout.h"  // from @xla
#include "xla/pjrt/raw_buffer.h"  // from @xla
#include "xla/pjrt/raw_pjrt_client.h"  // from @xla
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/index.h"  // from @xla
#include "xla/python/ifrt/index_domain.h"  // from @xla
#include "xla/python/ifrt/memory.h"  // from @xla
#include "xla/python/ifrt/rtti.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_array.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_client.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_device.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_dtype.h"  // from @xla
#include "xla/python/pjrt_ifrt/xla_sharding.h"  // from @xla
#include "xla/shape.h"  // from @xla
#include "xla/shape_util.h"  // from @xla
#include "xla/tsl/concurrency/ref_count.h"  // from @xla
#include "xla/tsl/platform/errors.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "xla/xla_data.pb.h"  // from @xla

namespace xla_serving {

namespace {

constexpr int64_t AlignUp(int64_t value, size_t alignment) {
  const int64_t align = static_cast<int64_t>(alignment);
  return (value + align - 1) & ~(align - 1);
}

// Per-tensor input to `TransferEntriesToDevice`, pairing the host source view
// with its resolved on-device shape and byte size.
struct DeviceArenaEntry {
  // Canonical on-device shape with memory-space default layout populated.
  xla::Shape on_device_shape;
  // Size in bytes of `on_device_shape` in device memory (queried via
  // `CommonPjRtClient::GetOnDeviceBytesCount`).
  int64_t on_device_bytes;
  // Host source buffer providing the data pointer and optional byte strides,
  // and keeping backing host memory alive until async individual H2D transfers
  // complete.
  HostBuffer source_buffer;
};

// Checks sharding-agnostic `HostBuffer` and `MemoryKind` properties to
// determine whether `input` can use arena-backed H2D transfer instead of
// falling back to `MakeArrayFromHostBuffer`.
bool IsArenaEligibleInput(const HostBuffer& input,
                          xla::ifrt::MemoryKind memory_kind) {
  // CommonPjRtClient::Linearize and raw buffer H2D DMA only support fixed-size
  // POD element types, not tsl::tstring objects.
  if (input.dtype().kind() == xla::ifrt::DType::kString) {
    return false;
  }

  // Sub-byte types (e.g. int4) are stored unpacked as kU8 in HostBuffer
  // (dtype != storage_dtype), whereas CommonPjRtClient::Linearize expects the
  // input buffer element width to match the on-device primitive type.
  if (input.dtype() != input.storage_dtype()) {
    return false;
  }

  // Zero-element tensors have 0 on-device bytes and require no H2D DMA;
  // AllocateHostBuffer also requires size > 0.
  if (input.shape().num_elements() == 0) {
    return false;
  }

  // TODO: ArenaH2DTransferExecutor currently allocates from
  // pjrt_device->default_memory_space(), so non-default memory kinds (e.g.,
  // pinned_host) must fall back.
  if (!memory_kind.is_default()) {
    return false;
  }

  return true;
}

absl::Status ValidateInputByteStrides(const HostBuffer& input) {
  if (input.byte_strides().has_value() &&
      input.byte_strides()->size() != input.shape().dims().size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Byte strides rank (", input.byte_strides()->size(),
                     ") does not match input shape rank (",
                     input.shape().dims().size(), ")"));
  }
  return absl::OkStatus();
}

absl::StatusOr<absl::InlinedVector<int64_t, 4>> ResolveInputByteStrides(
    const HostBuffer& input) {
  TF_RETURN_IF_ERROR(ValidateInputByteStrides(input));
  if (input.byte_strides().has_value()) {
    return *input.byte_strides();
  }
  TF_ASSIGN_OR_RETURN(xla::PrimitiveType primitive_type,
                      xla::ifrt::ToPrimitiveType(input.dtype()));
  xla::Shape host_shape =
      xla::ShapeUtil::MakeShape(primitive_type, input.shape().dims());
  absl::InlinedVector<int64_t, 4> byte_strides(input.shape().dims().size());
  TF_RETURN_IF_ERROR(xla::ShapeUtil::UnpackedByteStrides(
      host_shape, absl::MakeSpan(byte_strides)));
  return byte_strides;
}

// Normalizes a single-device maximal `HloSharding` into a
// `SingleDeviceSharding` targeting its unique device.
absl::StatusOr<xla::ifrt::ShardingRef> ResolveSingleDeviceHloSharding(
    const xla::HloSharding& hlo_sharding, xla::ifrt::MemoryKind memory_kind,
    xla::ifrt::Client* client) {
  int unique_device_id = hlo_sharding.GetUniqueDevice();
  TF_ASSIGN_OR_RETURN(
      xla::ifrt::Device * target_device,
      client->LookupDevice(xla::ifrt::DeviceId(unique_device_id)));
  if (!target_device) {
    return absl::InternalError(absl::StrCat(
        "LookupDevice returned null for device id ", unique_device_id));
  }
  return xla::ifrt::SingleDeviceSharding::Create(target_device, memory_kind);
}

// Represents a single shard's target device and zero-copy host view into the
// original HostBuffer.
struct ShardTarget {
  // Target device assigned to receive this shard.
  xla::ifrt::Device* device;
  // Zero-copy view of this shard's data sharing ownership with the input
  // HostBuffer.
  HostBuffer source_buffer;
};

// Decision-only plan produced for an input eligible for arena H2D transfer.
struct H2DTransferPlan {
  // Unpadded logical shape shared by every shard in `shard_targets`.
  xla::Shape shard_shape;
  // Ordered to match the target sharding's addressable device list (1 for
  // single-device, N for replicated or partitioned).
  std::vector<ShardTarget> shard_targets;
  // The sharding to attach to the assembled PjRtArray (may be narrowed from a
  // multi-device maximal HloSharding to a SingleDeviceSharding).
  xla::ifrt::ShardingRef effective_sharding;
};

// Builds a transfer plan for an unpartitioned (single-device or replicated)
// input where the full tensor is transferred to each addressable device in
// `effective_sharding`.
absl::StatusOr<H2DTransferPlan> MakeUnpartitionedTransferPlan(
    const HostBuffer& input, xla::ifrt::ShardingRef effective_sharding) {
  TF_RETURN_IF_ERROR(ValidateInputByteStrides(input));
  absl::Span<xla::ifrt::Device* const> devices =
      effective_sharding->devices()->AddressableDeviceList()->devices();
  if (devices.empty()) {
    return absl::InvalidArgumentError(
        "Target sharding has no addressable devices.");
  }

  TF_ASSIGN_OR_RETURN(xla::PrimitiveType primitive_type,
                      xla::ifrt::ToPrimitiveType(input.dtype()));
  xla::Shape full_xla_shape =
      xla::ShapeUtil::MakeShape(primitive_type, input.shape().dims());
  std::vector<ShardTarget> shard_targets;
  shard_targets.reserve(devices.size());
  for (xla::ifrt::Device* device : devices) {
    shard_targets.push_back(ShardTarget{
        .device = device,
        .source_buffer = input,
    });
  }
  return H2DTransferPlan{
      .shard_shape = std::move(full_xla_shape),
      .shard_targets = std::move(shard_targets),
      .effective_sharding = std::move(effective_sharding),
  };
}

// Inspects partitioned/tiled sharding to determine if it qualifies for arena
// transfer and computes zero-copy pointer views for each shard without copying
// host data.
absl::StatusOr<H2DTransferPlan> GetShardedTransferPlan(
    const HostBuffer& input, const xla::ifrt::ShardingRef& sharding) {
  absl::InlinedVector<int64_t, 4> byte_strides;
  TF_ASSIGN_OR_RETURN(byte_strides, ResolveInputByteStrides(input));

  TF_ASSIGN_OR_RETURN(
      std::vector<xla::ifrt::IndexDomain> index_domains,
      sharding->IndexDomains(
          input.shape(), xla::ifrt::SingleDeviceShardSemantics::kAllShards));
  if (index_domains.size() <= 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected multiple index domains for partitioned/tiled sharding, but "
        "got ",
        index_domains.size()));
  }

  // Verify equal rank and shape across all index domains.
  const xla::ifrt::Shape& first_shard_shape = index_domains[0].shape();
  if (first_shard_shape.dims().size() != input.shape().dims().size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Rank mismatch between host buffer (", input.shape().dims().size(),
        ") and shard index domain (", first_shard_shape.dims().size(), ")"));
  }
  for (size_t k = 1; k < index_domains.size(); ++k) {
    if (index_domains[k].shape() != first_shard_shape) {
      return absl::UnimplementedError(absl::StrCat(
          "Unequal shard shapes across index domains are not supported: ",
          first_shard_shape, " vs ", index_domains[k].shape()));
    }
  }

  // Calculate partitions along each axis and verify even divisibility.
  const int rank = input.shape().dims().size();
  absl::InlinedVector<int64_t, 4> num_partitions_per_axis;
  num_partitions_per_axis.reserve(rank);
  int64_t total_num_partitions = 1;
  for (int dim = 0; dim < rank; ++dim) {
    int64_t target_size = first_shard_shape.dims()[dim];
    int64_t dim_size = input.shape().dims()[dim];
    if (target_size <= 0 || dim_size % target_size != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Only support even sharding, but input buffer dimension ", dim,
          " of size ", dim_size, " is not evenly divisible by shard size ",
          target_size));
    }
    int64_t num_partitions = dim_size / target_size;
    num_partitions_per_axis.push_back(num_partitions);
    total_num_partitions *= num_partitions;
  }

  absl::Span<xla::ifrt::Device* const> sharding_devices =
      sharding->devices()->devices();
  const int64_t num_devices = static_cast<int64_t>(sharding_devices.size());
  if (total_num_partitions <= 0 || num_devices < total_num_partitions ||
      num_devices % total_num_partitions != 0) {
    return absl::UnimplementedError(absl::StrCat(
        "Number of devices ", sharding_devices.size(),
        " not a multiple of number of partitions ", total_num_partitions));
  }
  const int64_t num_replicas = num_devices / total_num_partitions;

  // Pairs each IndexDomain with its corresponding device and tracks its
  // addressable shard index so we can sort them lexicographically by origin
  // (from major to minor dimension) to validate global tiling and map
  // addressable shards back into `AddressableDeviceList()` order.
  struct IndexDomainDevice {
    // Index domain defining the spatial sub-region and origin for this shard.
    const xla::ifrt::IndexDomain* index_domain;
    // Target device assigned to receive this shard.
    xla::ifrt::Device* device;
    // Index of `device` in `sharding->devices()->AddressableDeviceList()`, or
    // -1 if `device` is not addressable.
    int addressable_shard_index;
  };
  std::vector<IndexDomainDevice> index_domain_devices;
  index_domain_devices.reserve(index_domains.size());
  int num_addressable_devices = 0;
  for (int i = 0; i < index_domains.size(); ++i) {
    const int addressable_shard_index =
        sharding_devices[i]->IsAddressable() ? num_addressable_devices++ : -1;
    index_domain_devices.push_back(IndexDomainDevice{
        .index_domain = &index_domains[i],
        .device = sharding_devices[i],
        .addressable_shard_index = addressable_shard_index,
    });
  }
  std::sort(index_domain_devices.begin(), index_domain_devices.end(),
            [](const IndexDomainDevice& a, const IndexDomainDevice& b) {
              return std::lexicographical_compare(
                  a.index_domain->origin().elements().begin(),
                  a.index_domain->origin().elements().end(),
                  b.index_domain->origin().elements().begin(),
                  b.index_domain->origin().elements().end());
            });

  // Verify that the sorted IndexDomains form the exact Cartesian tile grid
  // covering `input.shape()` with no gaps or overlaps, and that each slice
  // appears exactly `num_replicas` times.
  for (int64_t s = 0; s < total_num_partitions; ++s) {
    const xla::ifrt::IndexDomain& slice_domain =
        *index_domain_devices[s * num_replicas].index_domain;
    const xla::ifrt::Index& slice_origin = slice_domain.origin();
    int64_t rem = s;
    for (int dim = rank - 1; dim >= 0; --dim) {
      const int64_t expected_coord =
          (rem % num_partitions_per_axis[dim]) * first_shard_shape.dims()[dim];
      rem /= num_partitions_per_axis[dim];
      if (slice_origin.elements()[dim] != expected_coord) {
        return absl::FailedPreconditionError(absl::StrCat(
            "IndexDomain ", slice_domain, " at slice ", s,
            " has unexpected origin along dimension ", dim, ": expected ",
            expected_coord, ", got ", slice_origin.elements()[dim]));
      }
    }
    for (int64_t r = 1; r < num_replicas; ++r) {
      if (index_domain_devices[s * num_replicas + r].index_domain->origin() !=
          slice_origin) {
        return absl::FailedPreconditionError(
            "Replicas of slice do not have identical index domain origins");
      }
    }
  }

  if (num_addressable_devices == 0) {
    return absl::InvalidArgumentError(
        "Target sharding has no addressable devices.");
  }

  TF_ASSIGN_OR_RETURN(xla::PrimitiveType primitive_type,
                      xla::ifrt::ToPrimitiveType(input.dtype()));
  xla::Shape shard_xla_shape =
      xla::ShapeUtil::MakeShape(primitive_type, first_shard_shape.dims());
  std::vector<ShardTarget> shard_targets(num_addressable_devices);
  uint8_t* base_ptr = static_cast<uint8_t*>(input.base());

  for (int64_t slice_idx = 0; slice_idx < total_num_partitions; ++slice_idx) {
    const xla::ifrt::Index& origin =
        index_domain_devices[slice_idx * num_replicas].index_domain->origin();
    int64_t byte_offset = 0;
    for (int d = 0; d < origin.elements().size(); ++d) {
      byte_offset += origin.elements()[d] * byte_strides[d];
    }
    HostBuffer slice_buffer(base_ptr + byte_offset, input.dtype(),
                            first_shard_shape, byte_strides, input.owner());
    for (int64_t r = 0; r < num_replicas; ++r) {
      const int64_t sorted_idx = slice_idx * num_replicas + r;
      const IndexDomainDevice& item = index_domain_devices[sorted_idx];
      if (item.addressable_shard_index < 0) {
        continue;
      }
      const bool is_last_replica = (r == num_replicas - 1);
      shard_targets[item.addressable_shard_index] = ShardTarget{
          .device = item.device,
          .source_buffer =
              is_last_replica ? std::move(slice_buffer) : slice_buffer,
      };
    }
  }

  return H2DTransferPlan{
      .shard_shape = std::move(shard_xla_shape),
      .shard_targets = std::move(shard_targets),
      .effective_sharding = sharding,
  };
}

// Allocates a host buffer of `size` bytes (`size > 0`) for `pjrt_device` using
// `host_allocator`.
absl::StatusOr<xla::HostMemoryAllocator::OwnedPtr> AllocateHostBuffer(
    xla::CommonPjRtClient* absl_nonnull common_pjrt_client,
    xla::HostMemoryAllocator* absl_nonnull host_allocator,
    xla::PjRtDevice* absl_nonnull pjrt_device, size_t size) {
  // TODO: Share in-flight host memory backpressure with the
  // default H2D path when the client has one (see
  // CommonPjRtClient::AllocateLinearizeDest), instead of always allocating
  // directly from the host allocator.
  const xla::HostMemoryAllocator::AllocateOptions alloc_options = {
      .numa_node = common_pjrt_client->raw_client()->GetNumaNode(
          pjrt_device->local_device_id()),
      .local_device_id = pjrt_device->local_device_id(),
  };
  xla::HostMemoryAllocator::OwnedPtr host_buffer =
      host_allocator->Allocate(size, alloc_options);
  if (host_buffer == nullptr) {
    // A large contiguous allocation can fail if the host allocator pool is
    // exhausted or fragmented; fail fast with a clear error rather than
    // chunking or falling back unless host fragmentation occurs in practice.
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate a ", size,
                     "-byte host buffer for host-to-device transfer."));
  }
  return host_buffer;
}

// Allocates a single device arena on `pjrt_device`, coalesces entries up to
// `individual_transfer_threshold_in_bytes` through a shared host arena into a
// single H2D transfer, transfers larger entries individually into their aligned
// slices, and returns the resulting `PjRtBuffer`s in `entries` order.
absl::StatusOr<std::vector<std::shared_ptr<xla::PjRtBuffer>>>
TransferEntriesToDevice(
    xla::CommonPjRtClient* absl_nonnull common_pjrt_client,
    xla::HostMemoryAllocator* absl_nonnull host_memory_allocator,
    size_t arena_alignment, int64_t individual_transfer_threshold_in_bytes,
    xla::PjRtDevice* absl_nonnull pjrt_device,
    std::vector<DeviceArenaEntry> entries) {
  TF_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                      pjrt_device->default_memory_space());

  std::vector<size_t> coalesced_indices;
  std::vector<size_t> individual_indices;
  coalesced_indices.reserve(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].on_device_bytes > individual_transfer_threshold_in_bytes) {
      individual_indices.push_back(i);
    } else {
      coalesced_indices.push_back(i);
    }
  }

  // Pre-compute aligned device-arena slices with coalesced entries first so
  // they form a single contiguous region starting at offset 0 (matching their
  // host-arena offsets 1:1), followed by individual entries.
  std::vector<xla::PjRtRawBufferInterface::SliceInfo> coalesced_slices;
  coalesced_slices.reserve(coalesced_indices.size());
  int64_t total_arena_size_in_bytes = 0;
  for (size_t entry_idx : coalesced_indices) {
    total_arena_size_in_bytes =
        AlignUp(total_arena_size_in_bytes, arena_alignment);
    coalesced_slices.push_back({
        .offset = total_arena_size_in_bytes,
        .size = entries[entry_idx].on_device_bytes,
    });
    total_arena_size_in_bytes += entries[entry_idx].on_device_bytes;
  }
  const int64_t coalesced_batch_size = total_arena_size_in_bytes;

  std::vector<xla::PjRtRawBufferInterface::SliceInfo> individual_slices;
  individual_slices.reserve(individual_indices.size());
  for (size_t entry_idx : individual_indices) {
    total_arena_size_in_bytes =
        AlignUp(total_arena_size_in_bytes, arena_alignment);
    individual_slices.push_back({
        .offset = total_arena_size_in_bytes,
        .size = entries[entry_idx].on_device_bytes,
    });
    total_arena_size_in_bytes += entries[entry_idx].on_device_bytes;
  }

  // Allocate a single raw buffer on the device as the destination arena.
  TF_ASSIGN_OR_RETURN(xla::PjRtRawBufferRef device_raw_buffer,
                      common_pjrt_client->AllocateRawBuffer(
                          memory_space, total_arena_size_in_bytes,
                          /*retry_on_oom=*/true,
                          /*allocate_after=*/{}));

  std::vector<std::shared_ptr<xla::PjRtBuffer>> result(entries.size());
  // 1. Coalesce entries at `coalesced_indices` through a shared host arena into
  // a single H2D transfer + MultiSlice.
  if (!coalesced_indices.empty()) {
    TF_ASSIGN_OR_RETURN(
        xla::HostMemoryAllocator::OwnedPtr host_arena,
        AllocateHostBuffer(common_pjrt_client, host_memory_allocator,
                           pjrt_device, coalesced_batch_size));
    for (size_t i = 0; i < coalesced_indices.size(); ++i) {
      const DeviceArenaEntry& entry = entries[coalesced_indices[i]];
      const xla::PjRtRawBufferInterface::SliceInfo& slice = coalesced_slices[i];
      uint8_t* arena_destination = host_arena.get() + slice.offset;
      absl::Span<const int64_t> byte_strides;
      if (entry.source_buffer.byte_strides().has_value()) {
        byte_strides = *entry.source_buffer.byte_strides();
      }
      TF_RETURN_IF_ERROR(common_pjrt_client->Linearize(
          absl::MakeSpan(arena_destination, slice.size),
          entry.source_buffer.base(), byte_strides, entry.on_device_shape,
          /*dynamic_sizes=*/{}, memory_space));
    }

    TF_ASSIGN_OR_RETURN(
        xla::PjRtDeviceEventRef copy_to_device_event,
        device_raw_buffer->CopyRawHostToDeviceAndReturnEvent(
            host_arena.get(), /*offset=*/0, coalesced_batch_size));
    copy_to_device_event.AndThen([host_arena = std::move(host_arena)]() {});

    TF_ASSIGN_OR_RETURN(std::vector<xla::PjRtRawBufferRef> raw_buffers,
                        device_raw_buffer->MultiSlice(coalesced_slices));

    for (size_t i = 0; i < coalesced_indices.size(); ++i) {
      const size_t entry_idx = coalesced_indices[i];
      TF_ASSIGN_OR_RETURN(
          std::unique_ptr<xla::PjRtBuffer> buffer,
          common_pjrt_client->DefineBuffer(
              std::move(entries[entry_idx].on_device_shape), memory_space,
              std::move(raw_buffers[i]), {copy_to_device_event}));
      result[entry_idx] = std::shared_ptr<xla::PjRtBuffer>(std::move(buffer));
    }
  }

  // 2. Transfer entries at `individual_indices` individually into their slices
  // of `device_raw_buffer` via PJRT's host-buffer linearization path.
  for (size_t i = 0; i < individual_indices.size(); ++i) {
    const size_t entry_idx = individual_indices[i];
    DeviceArenaEntry& entry = entries[entry_idx];
    const xla::PjRtRawBufferInterface::SliceInfo& transfer_slice =
        individual_slices[i];
    TF_ASSIGN_OR_RETURN(
        xla::PjRtRawBufferRef sliced_buffer,
        device_raw_buffer->Slice(transfer_slice.offset, transfer_slice.size));
    TF_ASSIGN_OR_RETURN(
        xla::PjRtDeviceEventRef copy_event,
        common_pjrt_client->LinearizeHostBufferInto(
            entry.source_buffer.base(), entry.on_device_shape.element_type(),
            entry.on_device_shape.dimensions(),
            entry.source_buffer.byte_strides(),
            xla::PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes,
            [source_buffer = entry.source_buffer]() {}, entry.on_device_shape,
            sliced_buffer));
    TF_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> buffer,
        common_pjrt_client->DefineBuffer(
            std::move(entry.on_device_shape), memory_space,
            std::move(sliced_buffer), {std::move(copy_event)}));
    result[entry_idx] = std::shared_ptr<xla::PjRtBuffer>(std::move(buffer));
  }
  return result;
}

}  // namespace

absl::StatusOr<std::unique_ptr<H2DTransferExecutor>>
ArenaH2DTransferExecutor::Create(xla::ifrt::Client* client,
                                 tsl::thread::ThreadPool* thread_pool,
                                 Options options) {
  if (client == nullptr) {
    return absl::InvalidArgumentError(
        "ArenaH2DTransferExecutor requires a non-null client.");
  }
  if (thread_pool == nullptr) {
    return absl::InvalidArgumentError(
        "ArenaH2DTransferExecutor requires a non-null thread_pool.");
  }
  if (options.individual_transfer_threshold_in_bytes <= 0) {
    return absl::InvalidArgumentError(
        "ArenaH2DTransferExecutor requires "
        "individual_transfer_threshold_in_bytes > 0.");
  }
  if (client->platform_id() == xla::CpuId()) {
    return absl::UnimplementedError(
        "ArenaH2DTransferExecutor is not supported on CPU.");
  }
  xla::ifrt::PjRtCompatibleClient* pjrt_compatible_client =
      xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleClient>(client);
  xla::CommonPjRtClient* common_pjrt_client =
      pjrt_compatible_client != nullptr
          ? dynamic_cast<xla::CommonPjRtClient*>(
                pjrt_compatible_client->pjrt_client())
          : nullptr;
  if (common_pjrt_client == nullptr) {
    return absl::UnimplementedError(absl::StrCat(
        "ArenaH2DTransferExecutor requires a CommonPjRtClient (platform: ",
        client->platform_name(), ")."));
  }
  if (common_pjrt_client->raw_client() == nullptr) {
    return absl::InternalError(absl::StrCat(
        "CommonPjRtClient has a null PjRtRawClient on platform ",
        client->platform_name(), "."));
  }
  TF_ASSIGN_OR_RETURN(
      size_t arena_alignment,
      common_pjrt_client->raw_client()->GetDeviceAddressAlignment());
  if (arena_alignment == 0 || (arena_alignment & (arena_alignment - 1)) != 0) {
    return absl::InternalError(absl::StrCat(
        "GetDeviceAddressAlignment returned invalid alignment (must be a "
        "non-zero power of two): ",
        arena_alignment));
  }
  // Checked after GetDeviceAddressAlignment so backends without arena support
  // fail with Unimplemented above rather than InternalError here.
  xla::HostMemoryAllocator* host_memory_allocator =
      common_pjrt_client->GetHostMemoryAllocator();
  if (host_memory_allocator == nullptr) {
    return absl::InternalError(absl::StrCat(
        "CommonPjRtClient has a null HostMemoryAllocator on platform ",
        client->platform_name(), "."));
  }
  return absl::WrapUnique(new ArenaH2DTransferExecutor(
      pjrt_compatible_client, common_pjrt_client, host_memory_allocator,
      arena_alignment, thread_pool, std::move(options)));
}

ArenaH2DTransferExecutor::ArenaH2DTransferExecutor(
    xla::ifrt::PjRtCompatibleClient* absl_nonnull client,
    xla::CommonPjRtClient* absl_nonnull common_pjrt_client,
    xla::HostMemoryAllocator* absl_nonnull host_memory_allocator,
    size_t arena_alignment, tsl::thread::ThreadPool* absl_nonnull thread_pool,
    Options options)
    : client_(client),
      common_pjrt_client_(common_pjrt_client),
      host_memory_allocator_(host_memory_allocator),
      arena_alignment_(arena_alignment),
      thread_pool_(thread_pool),
      options_(std::move(options)) {}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>>
ArenaH2DTransferExecutor::ExecuteTransfer(
    absl::Span<const HostBuffer> inputs,
    absl::Span<const xla::ifrt::ShardingRef> input_shardings) const {
  if (inputs.size() != input_shardings.size()) {
    return absl::InvalidArgumentError("inputs and shardings size mismatch");
  }
  if (inputs.empty()) {
    return std::vector<xla::ifrt::ArrayRef>();
  }

  struct OutputBufferIndex {
    int input_index;
    size_t shard_index;
  };
  struct DeviceBatch {
    std::vector<DeviceArenaEntry> entries;
    std::vector<OutputBufferIndex> output_indices;
  };

  std::vector<xla::ifrt::ArrayRef> results(inputs.size());
  absl::flat_hash_map<xla::PjRtDevice*, DeviceBatch> batches_by_device;
  // Per-input destination PjRtBuffer shard lists; remains empty for fallback
  // inputs.
  std::vector<xla::ifrt::PjRtArray::PjRtBuffers> arena_buffers(inputs.size());
  std::vector<xla::ifrt::ShardingRef> effective_shardings(inputs.size());
  std::vector<int> fallback_input_indices;
  fallback_input_indices.reserve(inputs.size());

  // Phase 1: Dispatch by sharding type and classify inputs into per-device
  // arena entries or fallback paths before any arena allocations or transfers
  // run.
  for (int i = 0; i < inputs.size(); ++i) {
    const xla::ifrt::ShardingRef& sharding = input_shardings[i];
    if (sharding == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Input sharding at index ", i, " is null."));
    }

    std::optional<xla::ifrt::ShardingRef> unpartitioned_sharding;
    if (const xla::ifrt::SingleDeviceSharding* ifrt_single_device_sharding =
            xla::ifrt::dyn_cast<const xla::ifrt::SingleDeviceSharding>(
                sharding.get())) {
      if (ifrt_single_device_sharding->devices()->devices().empty()) {
        return absl::InvalidArgumentError(
            "SingleDeviceSharding has no target devices.");
      }
      unpartitioned_sharding = sharding;
    } else {
      const xla::ifrt::HloSharding* ifrt_hlo_sharding =
          xla::ifrt::dyn_cast<const xla::ifrt::HloSharding>(sharding.get());
      if (ifrt_hlo_sharding == nullptr) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported sharding for H2D transfer: ", *sharding));
      }
      const xla::HloSharding& hlo_sharding =
          ifrt_hlo_sharding->xla_hlo_sharding();

      if (hlo_sharding.IsSingleDevice()) {
        TF_ASSIGN_OR_RETURN(
            unpartitioned_sharding,
            ResolveSingleDeviceHloSharding(hlo_sharding,
                                           sharding->memory_kind(), client_));
      } else if (hlo_sharding.IsReplicated()) {
        if (sharding->devices()->devices().empty()) {
          return absl::InvalidArgumentError(
              "Replicated sharding has no target devices.");
        }
        unpartitioned_sharding = sharding;
      } else if (!hlo_sharding.IsTiled()) {
        return absl::UnimplementedError(absl::StrCat(
            "Only support MAXIMAL, OTHER or REPLICATED, but got sharding : ",
            hlo_sharding.ToString()));
      }
    }

    if (!IsArenaEligibleInput(inputs[i], sharding->memory_kind())) {
      fallback_input_indices.push_back(i);
      continue;
    }

    TF_ASSIGN_OR_RETURN(
        H2DTransferPlan transfer_plan,
        unpartitioned_sharding.has_value()
            ? MakeUnpartitionedTransferPlan(inputs[i],
                                            *std::move(unpartitioned_sharding))
            : GetShardedTransferPlan(inputs[i], sharding));

    effective_shardings[i] = std::move(transfer_plan.effective_sharding);
    arena_buffers[i].resize(transfer_plan.shard_targets.size());

    for (size_t k = 0; k < transfer_plan.shard_targets.size(); ++k) {
      ShardTarget& target = transfer_plan.shard_targets[k];
      xla::ifrt::PjRtCompatibleDevice* pjrt_compatible_device =
          xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleDevice>(
              target.device);
      if (!pjrt_compatible_device || !pjrt_compatible_device->pjrt_device()) {
        return absl::InternalError("Target device is not PJRT compatible.");
      }
      xla::PjRtDevice* pjrt_device = pjrt_compatible_device->pjrt_device();
      TF_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                          pjrt_device->default_memory_space());
      TF_ASSIGN_OR_RETURN(
          xla::Shape on_device_shape,
          common_pjrt_client_->MakeDefaultShapeForMemorySpace(
              memory_space, transfer_plan.shard_shape,
              transfer_plan.shard_shape.has_layout()
                  ? &transfer_plan.shard_shape.layout()
                  : nullptr));
      TF_ASSIGN_OR_RETURN(int64_t on_device_bytes,
                          common_pjrt_client_->GetOnDeviceBytesCount(
                              memory_space, on_device_shape));

      DeviceBatch& batch = batches_by_device[pjrt_device];
      batch.entries.push_back(DeviceArenaEntry{
          .on_device_shape = std::move(on_device_shape),
          .on_device_bytes = on_device_bytes,
          .source_buffer = std::move(target.source_buffer),
      });
      batch.output_indices.push_back(
          OutputBufferIndex{.input_index = i, .shard_index = k});
    }
  }

  // Phase 2: Execute per-device arena allocations, linearization, and async
  // H2D transfers.
  for (auto& [pjrt_device, batch] : batches_by_device) {
    TF_ASSIGN_OR_RETURN(
        std::vector<std::shared_ptr<xla::PjRtBuffer>> device_buffers,
        TransferEntriesToDevice(
            common_pjrt_client_, host_memory_allocator_, arena_alignment_,
            options_.individual_transfer_threshold_in_bytes, pjrt_device,
            std::move(batch.entries)));
    for (size_t b = 0; b < device_buffers.size(); ++b) {
      const OutputBufferIndex& output_index = batch.output_indices[b];
      arena_buffers[output_index.input_index][output_index.shard_index] =
          std::move(device_buffers[b]);
    }
  }

  // Phase 3: Assemble IFRT Arrays for all arena-transferred inputs.
  for (int i = 0; i < inputs.size(); ++i) {
    if (arena_buffers[i].empty()) {
      continue;
    }
    TF_ASSIGN_OR_RETURN(
        tsl::RCReference<xla::ifrt::PjRtArray> array,
        xla::ifrt::PjRtArray::Create(
            client_, inputs[i].dtype(), inputs[i].shape(),
            effective_shardings[i], std::move(arena_buffers[i]),
            /*layout=*/std::shared_ptr<const xla::PjRtLayout>()));
    results[i] = tsl::RCReference<xla::ifrt::Array>(std::move(array));
  }

  // Phase 4: Initiate default transfers for fallback inputs (e.g. strings,
  // sub-byte types, 0-element tensors, non-default memory).
  for (int idx : fallback_input_indices) {
    TF_ASSIGN_OR_RETURN(
        results[idx],
        sharding_internal::MakeArrayFromHostBuffer(
            *client_, inputs[idx], input_shardings[idx]->devices(),
            input_shardings[idx], *thread_pool_));
  }

  return results;
}

absl::StatusOr<std::unique_ptr<H2DTransferExecutor>>
ArenaH2DTransferExecutorFactory::Create(
    xla::ifrt::Client* client, xla::ifrt::DeviceListRef device_list,
    tsl::thread::ThreadPool* thread_pool) {
  return ArenaH2DTransferExecutor::Create(client, thread_pool, options_);
}

}  // namespace xla_serving
