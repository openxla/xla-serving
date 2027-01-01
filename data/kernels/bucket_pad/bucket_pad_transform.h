// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_H_
#define XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/call_once.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/kernels/bucket_pad/bucket_pad_transform.pb.h"  // from @xla_serving
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "data/processor/cc/api/type_info.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/processor/cc/utils/default_value.pb.h"  // from @xla_serving
#include "data/processor/proto/transform_config.pb.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/tsl/lib/monitoring/counter.h"  // from @xla
#include "xla/tsl/lib/monitoring/sampler.h"  // from @xla

namespace xla_serving::data::composite::transforms {

// A transform that dynamically pads a tensor along a specified axis to the
// smallest pre-determined bucket dimension D_fixed >= C from target_dimensions.
class BucketPadTransform : public TransformBase {
 public:
  static absl::StatusOr<std::unique_ptr<BucketPadTransform>> Create(
      std::vector<int64_t> target_dimensions, int32_t axis = -1,
      utils::DefaultValue pad_value = {}, std::string metric_name = "");

  static absl::StatusOr<std::unique_ptr<BucketPadTransform>> CreateFromProto(
      const BucketPadArgs& args);

  absl::Status Execute(api::ExecuteContext& context) override;

  absl::Status PropagateSignatureImpl(
      api::ShapeInferenceContext& context) const override;

  absl::Span<const api::TypeInfo> InputTypes() const override {
    return input_types_;
  }

  absl::Span<const api::TypeInfo> OutputTypes() const override {
    return output_types_;
  }

  absl::StatusOr<::xla_serving::data::composite::TransformConfig> ToProto()
      const override;

  absl::StatusOr<xla_serving::HostBuffer> operator()(
      const xla_serving::HostBuffer& input) const;

  std::string DebugName() const override;

  absl::Span<const int64_t> target_dimensions() const {
    return target_dimensions_;
  }
  int32_t axis() const { return axis_; }
  const utils::DefaultValue& pad_value() const { return pad_value_; }
  absl::string_view metric_name() const { return metric_name_; }

 private:
  struct MetricCells {
    tsl::monitoring::SamplerCell* pre_pad_dim = nullptr;
    tsl::monitoring::CounterCell* overflow_error = nullptr;
    std::vector<tsl::monitoring::CounterCell*> selected_bucket;
    std::vector<tsl::monitoring::CounterCell*> padding_overhead;
  };

  BucketPadTransform(std::vector<int64_t> target_dimensions, int32_t axis,
                     utils::DefaultValue pad_value,
                     std::string metric_name = "");

  const MetricCells& GetMetricCells() const;

  std::vector<int64_t> target_dimensions_;
  int32_t axis_;
  utils::DefaultValue pad_value_;
  std::string metric_name_;
  std::vector<api::TypeInfo> input_types_;
  std::vector<api::TypeInfo> output_types_;
  // Lazily initialized on first execution when `metric_name_` is non-empty so
  // export-only transforms do not register unused cells and hot-path calls
  // avoid repeated map lookups and string formatting.
  mutable absl::once_flag metric_cells_once_;
  mutable MetricCells metric_cells_;
};

}  // namespace xla_serving::data::composite::transforms

#endif  // XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_H_
