/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.
Copyright 2026 Google LLC. All Rights Reserved.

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
#ifndef XLA_SERVING_DATA_KERNELS_UTIL_STRIDED_SLICE_OP_H_
#define XLA_SERVING_DATA_KERNELS_UTIL_STRIDED_SLICE_OP_H_

#include <cstdint>

#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {

struct StridedSliceShapeSpec {
  // Begin mask canonicalized in dense form.
  int32_t begin_dense_mask;
  // End mask canonicalized in dense form.
  int32_t end_dense_mask;
  // Shrink axis mask canonicalized in dense form.
  int32_t shrink_axis_dense_mask;
  // output_to_sparse_mapping[i] represents output[i]'s corresponding dim
  // index in the begin_tensor. If
  // output_to_sparse_mapping[i] is -1, it means the dimension doesn't show up
  // in sparse_mapping.
  absl::InlinedVector<int64_t, 4UL> output_to_sparse_mapping;
  // output_to_processing_mapping is similar to output_to_sparse_mapping, but
  // for processing shape.
  absl::InlinedVector<int64_t, 4UL> output_to_processing_mapping;
  // processing_to_sparse_mapping[i] represents input_shape[i]'s corresponding
  // dim index in the begin_tensor.
  absl::InlinedVector<int64_t, 4UL> processing_to_sparse_mapping;
};

// Runs validation on the strided slice op parameters.
//
// Is a separate translation unit from the kernel so that:
// 1. The op's shape function can use it.
// 2. The code size is reduced vs templating this on the kernel's type.
//
// Note that when input_shape is not fully specified, only <final_shape> and
// <processing_shape> are valid; <is_identity>, <is_simple_slice> and other
// output parameters will not be accurate.
//
// `begin_tensor`, `end_tensor`, and `strides_tensor` are 1-D int16, int32, or
// int64 buffers of the same dtype (TF's host-memory inputs).
//
// If <begin_tensor> or <end_tensor> are nullptr, <begin> and <end> will not be
// valid. In this case, <slice_dim0> and <is_identity> will be true only if a
// determination can be made based on the information given. A best effort is
// made to set <processing_shape> and <final_shape> based on <input_shape>, but
// some dimensions of <processing_shape> and/or <final_shape> may be unknown.
// Any validation that can be done without complete information is performed.
absl::Status ValidateStridedSliceOp(
    const xla_serving::HostBuffer* begin_tensor, const xla_serving::HostBuffer* end_tensor,
    const xla_serving::HostBuffer& strides_tensor, const api::PartialShape& input_shape,
    int32_t begin_mask_spec, int32_t end_mask_spec, int32_t ellipsis_mask,
    int32_t new_axis_mask, int32_t shrink_axis_mask,
    api::PartialShape* processing_shape, api::PartialShape* final_shape,
    bool* is_identity, bool* is_simple_slice, bool* slice_dim0,
    absl::InlinedVector<int64_t, 4UL>* begin,
    absl::InlinedVector<int64_t, 4UL>* end,
    absl::InlinedVector<int64_t, 4UL>* strides,
    StridedSliceShapeSpec* shape_spec = nullptr);

// Same as above, but the inputs and outputs are fully defined
// `xla::ifrt::Shape`s, not `api::PartialShape`s.
absl::Status ValidateStridedSliceOp(
    const xla_serving::HostBuffer* begin_tensor, const xla_serving::HostBuffer* end_tensor,
    const xla_serving::HostBuffer& strides_tensor, const xla::ifrt::Shape& input_shape,
    int32_t begin_mask_spec, int32_t end_mask_spec, int32_t ellipsis_mask,
    int32_t new_axis_mask, int32_t shrink_axis_mask,
    xla::ifrt::Shape* processing_shape, xla::ifrt::Shape* final_shape,
    bool* is_identity, bool* is_simple_slice, bool* slice_dim0,
    absl::InlinedVector<int64_t, 4UL>* begin,
    absl::InlinedVector<int64_t, 4UL>* end,
    absl::InlinedVector<int64_t, 4UL>* strides,
    StridedSliceShapeSpec* shape_spec = nullptr);

// Simple class for determining if it is possible to broadcast a tensor to a
// strided slice.  Modelled after tensorflow::BCast, but with a few key
// differences:
// - the input_shape must be broadcastable to output_shape
//   (i.e. the slice shape does not grow).
// - does not allow reducing or flattening dimensions, since we cannot apply
//   these simplifications to the destination slice.
// - allows for remapping dimensions, required in order to associate the input
//   with correct dimensions in the full (unsliced) destination tensor.
class StridedSliceAssignBCast {
 public:
  using Vec = absl::InlinedVector<int64_t, 4UL>;

  StridedSliceAssignBCast(const Vec& input_shape, const Vec& output_shape);

  // Remaps broadcast, resize, and output dimensions via the provided map.
  // Negative values in the map correspond to dimensions being removed.
  // Unmapped dimensions are set to 1.
  //
  // Returns false if the remapping fails.
  bool RemapDimensions(int64_t num_dims, const Vec& dimension_map);

  bool IsValid() const { return valid_; }

  bool IsBroadcastingRequired() const { return broadcasting_required_; }

  const Vec& reshape() const { return reshape_; }

  const Vec& bcast() const { return bcast_; }

  const Vec& result_shape() const { return result_shape_; }

 private:
  bool valid_ = true;
  bool broadcasting_required_ = false;
  Vec reshape_;
  Vec bcast_;
  Vec result_shape_;
};

}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_UTIL_STRIDED_SLICE_OP_H_
