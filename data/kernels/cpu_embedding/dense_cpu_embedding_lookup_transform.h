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

#ifndef XLA_SERVING_DATA_KERNELS_CPU_EMBEDDING_DENSE_CPU_EMBEDDING_LOOKUP_TRANSFORM_H_
#define XLA_SERVING_DATA_KERNELS_CPU_EMBEDDING_DENSE_CPU_EMBEDDING_LOOKUP_TRANSFORM_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/cpu_embedding/cpu_embedding_resource.h"  // from @xla_serving
#include "data/kernels/cpu_embedding/dense_cpu_embedding_lookup.pb.h"  // from @xla_serving
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/processor/proto/transform_config.pb.h"  // from @xla_serving
#include "data/resource_manager/cc/resource.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving

namespace xla_serving::data::composite {

// Transform for high-performance dense CPU embedding lookup.
//
// Accepts dense ID tensors of rank >= 1 (e.g. [batch_size] or
// [batch_size, sequence_length], dtype S32 or S64) for one or more features.
// When `pad_value` is set, tokens equal to `*pad_value` are filtered out before
// CSR lookup, and rows containing only padding tokens produce an empty CSR row
// (evaluating to a zero embedding vector). When `pad_value` is `std::nullopt`,
// padding filtering is disabled and every ID (including 0) is looked up as-is.
//
// Lookups go through CpuEmbeddingEngine::ExecuteBatch(), which writes
// directly into the output tensors. Features registered with a non-zero
// max_sequence_length or backed by a custom-combiner table are rejected with
// an error status.
class DenseCpuEmbeddingLookupTransform : public TransformBase {
 public:
  static absl::StatusOr<std::unique_ptr<DenseCpuEmbeddingLookupTransform>>
  Create(std::shared_ptr<CpuEmbeddingEngineResource> resource,
         std::vector<std::string> feature_names,
         std::optional<int64_t> pad_value = 0,
         std::vector<std::string> output_feature_names = {});

  static absl::StatusOr<std::unique_ptr<DenseCpuEmbeddingLookupTransform>>
  CreateForFeature(std::shared_ptr<CpuEmbeddingEngineResource> resource,
                   std::string feature_name,
                   std::optional<int64_t> pad_value = 0);

  std::vector<std::shared_ptr<xla_serving::data::Resource>> GetAllResources()
      const override;

  absl::Status Execute(api::ExecuteContext& context) override;
  absl::Span<const api::TypeInfo> InputTypes() const override;
  absl::Span<const api::TypeInfo> OutputTypes() const override;

  absl::StatusOr<std::vector<xla_serving::HostBuffer>> operator()(
      std::vector<xla_serving::HostBuffer> dense_ids_list);

  absl::Status PropagateSignatureImpl(
      api::ShapeInferenceContext& context) const override;

  absl::StatusOr<TransformConfig> ToProto() const override;

  absl::string_view DebugString() const override { return debug_string_; }

  const std::vector<std::string>& feature_names() const {
    return feature_names_;
  }
  std::optional<int64_t> pad_value() const { return pad_value_; }

 private:
  DenseCpuEmbeddingLookupTransform(
      std::shared_ptr<CpuEmbeddingEngineResource> resource,
      std::vector<std::string> feature_names, std::optional<int64_t> pad_value,
      std::vector<std::string> output_feature_names);

  std::shared_ptr<CpuEmbeddingEngineResource> resource_;
  std::vector<std::string> feature_names_;
  std::optional<int64_t> pad_value_ = 0;
  std::vector<std::string> output_feature_names_;
  std::vector<api::TypeInfo> input_types_;
  std::vector<api::TypeInfo> output_types_;
  std::string debug_string_;
};

}  // namespace xla_serving::data::composite

#endif  // XLA_SERVING_DATA_KERNELS_CPU_EMBEDDING_DENSE_CPU_EMBEDDING_LOOKUP_TRANSFORM_H_
