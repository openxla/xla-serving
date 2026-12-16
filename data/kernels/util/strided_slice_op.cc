/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.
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

#include "data/kernels/util/strided_slice_op.h"  // from @xla_serving

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "data/kernels/api.h"  // from @xla_serving
#include "data/kernels/bounds_check.h"  // from @xla_serving
#include "data/kernels/util/shape_utils.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {
namespace {

/// Constants
constexpr int32_t kShrinkAxis = -1, kNewAxis = -2;

// TF's `TensorShape::MaxDimensions()`.
constexpr int kMaxDimensions = 254;

// Enforces TF's `PartialTensorShape::AddDimWithStatus` rank bound;
// `api::PartialShape::Create` validates the element-count bound.
absl::Status AddDimWithStatus(api::PartialShape::Dimensions* dims,
                              api::Dim dim) {
  if (dims->size() >= kMaxDimensions) {
    return absl::InvalidArgumentError("Too many dimensions in tensor");
  }
  dims->push_back(dim);
  return absl::OkStatus();
}

std::string ShapeDebugString(const xla_serving::HostBuffer& tensor) {
  return absl::StrCat(tensor.shape());
}

// Sparse slicing specification
// if one does foo[3:5, ..., -3], this will have 3 length tensors
struct StridedSliceSparseSpec {
  int64_t dims;
  int32_t num_add_axis_after_ellipsis;
  const xla_serving::HostBuffer* begin_tensor;
  const xla_serving::HostBuffer* end_tensor;
  const xla_serving::HostBuffer& strides_tensor;
  const uint32_t begin_mask, end_mask;
  uint32_t ellipsis_mask;
  const uint32_t new_axis_mask, shrink_axis_mask;
};

// Dense slicing specification
// all ellipses and newaxis' are expanded out. So if
// foo[3:5, ..., -3] where foo is 10 dimensional,
// each inlinedVector will have 10 entries whereas the
// sparse had 3 length tensors.
struct StridedSliceDenseSpec {
  const int64_t dims;
  absl::InlinedVector<bool, 32> begin_mask;
  absl::InlinedVector<bool, 32> end_mask;
  bool begin_valid;
  bool end_valid;
  absl::InlinedVector<int64_t, 4UL>& begin;
  absl::InlinedVector<int64_t, 4UL>& end;
  absl::InlinedVector<int64_t, 4UL>& strides;
  // This vector helps construct the final shape of the slice.
  // The final tensor is reduced in rank whenever a single index e.g. foo[3]
  // is called for. The final tensor increases in rank with tf.newaxis
  // entries. If an index in this array is positive, the size of the dimension
  // is obtained from canonical end-begin. Otherwise, if it is a kNewAxis,
  // it will be 1. A shrunk dimension is skipped.
  absl::InlinedVector<int32_t, 4UL> final_shape_gather_indices;
  // This vector has the same size as final_shape_gather_indices, but it
  // remembers the sparse index that a dimension comes from, instead of dense
  // index. A -1 in this vector means there the index is not from the sparse
  // input.
  absl::InlinedVector<int32_t, 4UL> final_shape_gather_indices_sparse;
  absl::InlinedVector<int32_t, 4UL> input_shape_gather_indices_sparse;
  // The dense indexed shrink mask is which processing dimensions
  // should be shrunk. For example, if foo.shape = (10,10,10,10)
  // foo[3, ..., 5] has sparse_shrink_axis_mask of 0x5 and
  // dense_shrink_axis_mask of 0x9, yielding a final shape (10,10).
  absl::InlinedVector<bool, 32> shrink_axis_mask;
};

}  // namespace

template <class T>
static absl::Status BuildDenseSpec(const StridedSliceSparseSpec& sparse,
                                   StridedSliceDenseSpec* dense) {
  if (dense->dims < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected negative dense.dims: ", dense->dims));
  }

  if (dense->dims >= 1024) {
    // We do not expect to see tensors with rank >= 1024, it must mean that
    // there is a bug somewhere.
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected large dense.dims: ", dense->dims));
  }

  // Build expanded begin, end, strides, begin_mask, end_mask
  // to remove any ellipsis
  dense->begin.resize(dense->dims);
  dense->end.resize(dense->dims);
  dense->strides.resize(dense->dims);
  dense->input_shape_gather_indices_sparse.resize(dense->dims);
  // What indices to get the final shape from.
  dense->begin_mask.assign(dense->dims, false);
  dense->end_mask.assign(dense->dims, false);
  dense->shrink_axis_mask.assign(dense->dims, false);
  {
    int full_index = 0;

    const T* const strides_flat = sparse.strides_tensor.flat<T>().data();
    dense->begin_valid = sparse.begin_tensor != nullptr;
    dense->end_valid = sparse.end_tensor != nullptr;

    const T* const begin_flat = sparse.begin_tensor != nullptr
                                    ? sparse.begin_tensor->flat<T>().data()
                                    : nullptr;
    const T* const end_flat = sparse.end_tensor != nullptr
                                  ? sparse.end_tensor->flat<T>().data()
                                  : nullptr;

    for (int i = 0; i < sparse.dims; i++) {
      const uint32_t bit = uint32_t{1} << i;
      if ((bit & sparse.ellipsis_mask) != 0) {
        // Expand the ellipsis into the appropriate indices
        // NOTE: this only works because we guaranteed one ellipsis
        int32_t next_index = std::min(dense->dims - (sparse.dims - i) + 1 +
                                          sparse.num_add_axis_after_ellipsis,
                                      dense->dims);
        for (; full_index < next_index; full_index++) {
          // new_axis' aren't real axis so you have to skip
          dense->begin[full_index] = dense->end[full_index] = 0;
          dense->strides[full_index] = 1;
          dense->begin_mask[full_index] = true;
          dense->end_mask[full_index] = true;
          dense->final_shape_gather_indices.push_back(full_index);
          dense->final_shape_gather_indices_sparse.push_back(-1);
          dense->input_shape_gather_indices_sparse[full_index] = i;
        }
      } else if ((bit & sparse.new_axis_mask) != 0) {
        dense->final_shape_gather_indices.push_back(kNewAxis);
        dense->final_shape_gather_indices_sparse.push_back(-1);
      } else {
        if (full_index == dense->begin.size()) {
          if (dense->dims == 0) {
            return absl::InvalidArgumentError(
                "Attempting to slice scalar input.");
          }
          return absl::InvalidArgumentError(
              absl::StrCat("Index out of range using input dim ", full_index,
                           "; input has only ", dense->dims, " dims"));
        }

        // Gather slicing spec into appropriate index
        if (begin_flat != nullptr) {
          dense->begin[full_index] = internal::SubtleMustCopy<T>(begin_flat[i]);
        }
        if (end_flat != nullptr) {
          dense->end[full_index] = internal::SubtleMustCopy<T>(end_flat[i]);
        }
        dense->strides[full_index] =
            internal::SubtleMustCopy<T>(strides_flat[i]);
        if ((sparse.begin_mask & bit) != 0) {
          dense->begin_mask[full_index] = true;
        }
        if ((sparse.end_mask & bit) != 0) {
          dense->end_mask[full_index] = true;
        }
        // If shrink, record where to get the dimensionality from (i.e.
        // new_axis creates a fake 1 size dimension. Also remember shrink
        // axis (now in dense form) so we can ignore dense->end below.
        if ((sparse.shrink_axis_mask & bit) != 0) {
          dense->final_shape_gather_indices.push_back(kShrinkAxis);
          dense->final_shape_gather_indices_sparse.push_back(-1);
          dense->shrink_axis_mask[full_index] = true;
        } else {
          dense->final_shape_gather_indices.push_back(full_index);
          // Remember that where in the sparse shape the dense dim comes
          // from.
          dense->final_shape_gather_indices_sparse.push_back(i);
        }
        dense->input_shape_gather_indices_sparse[full_index] = i;
        full_index++;
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateStridedSliceOp(
    const xla_serving::HostBuffer* begin_tensor, const xla_serving::HostBuffer* end_tensor,
    const xla_serving::HostBuffer& strides_tensor, const api::PartialShape& input_shape,
    int32_t begin_mask_spec, int32_t end_mask_spec, const int32_t ellipsis_mask,
    int32_t new_axis_mask, int32_t shrink_axis_mask,
    api::PartialShape* processing_shape, api::PartialShape* final_shape,
    bool* is_identity, bool* is_simple_slice, bool* slice_dim0,
    absl::InlinedVector<int64_t, 4UL>* begin,
    absl::InlinedVector<int64_t, 4UL>* end,
    absl::InlinedVector<int64_t, 4UL>* strides,
    StridedSliceShapeSpec* shape_spec) {
  const bool strides_is_wrong =
      !(ShapeUtils::IsVector(strides_tensor.shape()) &&
        strides_tensor.shape().num_elements() < 32 /* using 32 bit masks */);
  const bool begin_is_wrong = begin_tensor != nullptr &&
                              !(ShapeUtils::IsVector(begin_tensor->shape()) &&
                                begin_tensor->shape().num_elements() ==
                                    strides_tensor.shape().num_elements());
  const bool end_is_wrong =
      end_tensor != nullptr && !(ShapeUtils::IsVector(end_tensor->shape()) &&
                                 end_tensor->shape().num_elements() ==
                                     strides_tensor.shape().num_elements());
  if (strides_is_wrong || begin_is_wrong || end_is_wrong) {
    if (begin_tensor != nullptr && end_tensor != nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected begin, end, and strides to be 1D equal size tensors, ",
          "but got shapes ", ShapeDebugString(*begin_tensor), ", ",
          ShapeDebugString(*end_tensor), ", and ",
          ShapeDebugString(strides_tensor), " instead."));
    } else {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected begin, end, and strides to be 1D equal size tensors, ",
          "but got shape ", ShapeDebugString(strides_tensor), " for strides."));
    }
  }
  if (strides_tensor.dtype().kind() != xla::ifrt::DType::kS16 &&
      strides_tensor.dtype().kind() != xla::ifrt::DType::kS32 &&
      strides_tensor.dtype().kind() != xla::ifrt::DType::kS64) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected strides to have dtype int16, int32, or int64, "
                     "but got ",
                     strides_tensor.dtype(), "."));
  }
  if (begin_tensor != nullptr &&
      begin_tensor->dtype() != strides_tensor.dtype()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected begin and strides to have the same dtype, "
        "but got ",
        begin_tensor->dtype(), " and ", strides_tensor.dtype(), "."));
  }
  if (end_tensor != nullptr && end_tensor->dtype() != strides_tensor.dtype()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected end and strides to have the same dtype, "
        "but got ",
        end_tensor->dtype(), " and ", strides_tensor.dtype(), "."));
  }

  // Use bit compares to ensure ellipsis_mask is 0 or a power of 2
  // i.e. there exists only no more than one ellipsis
  const uint32_t u_ellipsis_mask = static_cast<uint32_t>(ellipsis_mask);
  if (u_ellipsis_mask && ((u_ellipsis_mask & (u_ellipsis_mask - 1)) != 0)) {
    return absl::InvalidArgumentError(
        "Multiple ellipses in slice spec not allowed");
  }

  // Step 1: Account for ellipsis and new axis
  bool ellipsis_seen = false;

  StridedSliceSparseSpec sparse_spec = {
      strides_tensor.shape().num_elements(),
      0,
      begin_tensor,
      end_tensor,
      strides_tensor,
      static_cast<uint32_t>(begin_mask_spec),
      static_cast<uint32_t>(end_mask_spec),
      u_ellipsis_mask,
      static_cast<uint32_t>(new_axis_mask),
      static_cast<uint32_t>(shrink_axis_mask)};

  for (int32_t i = 0; i < sparse_spec.dims; i++) {
    const uint32_t bit = uint32_t{1} << i;
    if (ellipsis_seen && (bit & sparse_spec.new_axis_mask) != 0) {
      sparse_spec.num_add_axis_after_ellipsis++;
    }
    if ((bit & sparse_spec.ellipsis_mask) != 0) {
      ellipsis_seen = true;
    }
  }
  // If no ellipsis insert one at the end. `sparse_spec.dims < 32`, so bit 31
  // holds a trailing implicit ellipsis without UB or reading past the input
  // tensors in `BuildDenseSpec`.
  if (!ellipsis_seen) {
    sparse_spec.ellipsis_mask |= (uint32_t{1} << sparse_spec.dims);
    sparse_spec.dims++;  // this affects loop iteration below
  }

  // Step 2: Make a sparse spec into a full index spec
  StridedSliceDenseSpec dense_spec = {
      static_cast<int64_t>(input_shape.dims().size()),
      {} /* begin_mask */,
      {} /* end_mask */,
      false /* begin_valid */,
      false /* end_valid */,
      *begin,
      *end,
      *strides};

  if (strides_tensor.dtype().kind() == xla::ifrt::DType::kS32) {
    RETURN_IF_ERROR(BuildDenseSpec<int32_t>(sparse_spec, &dense_spec));
  } else if (strides_tensor.dtype().kind() == xla::ifrt::DType::kS64) {
    RETURN_IF_ERROR(BuildDenseSpec<int64_t>(sparse_spec, &dense_spec));
  } else if (strides_tensor.dtype().kind() == xla::ifrt::DType::kS16) {
    RETURN_IF_ERROR(BuildDenseSpec<int16_t>(sparse_spec, &dense_spec));
  } else {
    return absl::InvalidArgumentError(
        "begin, end, and strides must be int16, int32, or int64");
  }

  // Step 3: Make implicit ranges (non-zero begin_masks and end_masks) explicit
  //         and bounds check!
  *is_identity = true;
  *slice_dim0 = true;
  *is_simple_slice = true;
  api::PartialShape::Dimensions processing_dims;
  for (int i = 0; i < input_shape.dims().size(); ++i) {
    int64_t& begin_i = (*begin)[i];
    int64_t& end_i = (*end)[i];
    int64_t& stride_i = (*strides)[i];
    const std::optional<int64_t> dim_i_opt = input_shape.dims()[i].Value();
    if (stride_i == 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("strides[", i, "] must be non-zero"));
    }
    bool shrink_i = dense_spec.shrink_axis_mask[i];
    if (!dim_i_opt.has_value()) {
      RETURN_IF_ERROR(
          AddDimWithStatus(&processing_dims, shrink_i ? api::Dim::Static(1)
                                                      : api::Dim::Unknown()));
      continue;
    }
    const int64_t dim_i = *dim_i_opt;

    const std::array<bool, 2> masks = {
        {dense_spec.begin_mask[i], dense_spec.end_mask[i]}};
    const std::array<int64_t, 2> valid_range = {
        {stride_i > 0 ? 0 : -1, stride_i > 0 ? dim_i : dim_i - 1}};

    auto canonical = [stride_i, dim_i, masks, valid_range](int64_t x, int c) {
      if (masks[c]) {
        return stride_i > 0 ? valid_range[c] : valid_range[(c + 1) & 1];
      } else {
        int64_t x_fwd =
            x < 0 ? dim_i + x : x;  // make negative indices positive
        return x_fwd < valid_range[0]   ? valid_range[0]
               : x_fwd > valid_range[1] ? valid_range[1]
                                        : x_fwd;
      }
    };
    if (shrink_i && stride_i <= 0) {
      return absl::InvalidArgumentError(
          "only stride 1 allowed on non-range indexing.");
    }
    (*is_simple_slice) &= stride_i == 1;

    const bool begin_and_end_masked =
        dense_spec.begin_mask[i] && dense_spec.end_mask[i];
    if (dense_spec.begin_valid && dense_spec.end_valid) {
      if (shrink_i) {
        int64_t x_fwd = begin_i < 0 ? dim_i + begin_i : begin_i;
        begin_i = x_fwd;
        end_i = begin_i + 1;
        if (x_fwd < 0 || x_fwd >= dim_i) {
          return absl::InvalidArgumentError(absl::StrCat(
              "slice index ", begin_i, " of dimension ", i, " out of bounds."));
        }
      } else {
        begin_i = canonical(begin_i, 0);
        end_i = canonical(end_i, 1);
      }
      // Update optimization values
      bool take_all_in_dimension =
          stride_i == 1 && begin_i == 0 && end_i == dim_i;
      (*is_identity) &= take_all_in_dimension;
      (*slice_dim0) &= (i == 0 && stride_i == 1) || take_all_in_dimension;
    } else {
      (*is_identity) &= stride_i == 1 && begin_and_end_masked;
      (*slice_dim0) &= (i == 0 && stride_i == 1) || begin_and_end_masked;
    }
    // Compute the processing shape (the intermediate Eigen will produce)
    int64_t interval_length;
    bool known_interval = false;
    if (dense_spec.begin_valid && dense_spec.end_valid) {
      interval_length = end_i - begin_i;
      known_interval = true;
    } else if (shrink_i) {
      // The dimension is still known as 1 for the processing_shape, but will be
      // discarded for the final shape.
      interval_length = 1;
      known_interval = true;
    } else if (begin_and_end_masked) {
      // Even if we don't have values for begin or end, we do know that this
      // dimension covers the whole interval. If we have shape information for
      // this dimension, that tells us the interval length.
      if (dim_i >= 0) {
        if (stride_i < 0) {
          interval_length = -dim_i;
        } else {
          interval_length = dim_i;
        }
        known_interval = true;
      }
    }
    if (known_interval) {
      int64_t size_i;
      // Hold zero if the interval is degenerate, otherwise account for
      // remainder
      if (interval_length == 0 || ((interval_length < 0) != (stride_i < 0))) {
        size_i = 0;
      } else {
        size_i = interval_length / stride_i +
                 (interval_length % stride_i != 0 ? 1 : 0);
      }
      ASSIGN_OR_RETURN(api::Dim dim, api::Dim::FromSize(size_i));
      RETURN_IF_ERROR(AddDimWithStatus(&processing_dims, dim));
    } else {
      RETURN_IF_ERROR(AddDimWithStatus(&processing_dims, api::Dim::Unknown()));
    }
  }

  // Step 4: Compute the final shape
  api::PartialShape::Dimensions final_dims;
  if (shape_spec != nullptr) {
    if (dense_spec.dims > 32) {
      return absl::InvalidArgumentError(
          absl::StrCat("Too many dimensions for 32-bit strided slice mask: ",
                       dense_spec.dims));
    }
    shape_spec->output_to_sparse_mapping.clear();
    shape_spec->output_to_processing_mapping.clear();
    shape_spec->processing_to_sparse_mapping.assign(
        dense_spec.input_shape_gather_indices_sparse.begin(),
        dense_spec.input_shape_gather_indices_sparse.end());

    uint32_t begin_dense_mask = 0;
    uint32_t end_dense_mask = 0;
    uint32_t shrink_axis_dense_mask = 0;
    for (int64_t i = 0; i < dense_spec.dims; ++i) {
      const uint32_t bit = uint32_t{1} << i;
      if (dense_spec.begin_mask[i]) begin_dense_mask |= bit;
      if (dense_spec.end_mask[i]) end_dense_mask |= bit;
      if (dense_spec.shrink_axis_mask[i]) shrink_axis_dense_mask |= bit;
    }
    shape_spec->begin_dense_mask = static_cast<int32_t>(begin_dense_mask);
    shape_spec->end_dense_mask = static_cast<int32_t>(end_dense_mask);
    shape_spec->shrink_axis_dense_mask =
        static_cast<int32_t>(shrink_axis_dense_mask);
  }

  for (int64_t dense_dim = 0;
       dense_dim < dense_spec.final_shape_gather_indices.size(); ++dense_dim) {
    int64_t gather_index = dense_spec.final_shape_gather_indices[dense_dim];
    int64_t sparse_index =
        dense_spec.final_shape_gather_indices_sparse[dense_dim];
    if (gather_index >= 0) {
      RETURN_IF_ERROR(
          AddDimWithStatus(&final_dims, processing_dims[gather_index]));
      if (shape_spec != nullptr) {
        shape_spec->output_to_sparse_mapping.push_back(sparse_index);
        shape_spec->output_to_processing_mapping.push_back(gather_index);
      }
    } else if (gather_index == kNewAxis) {
      RETURN_IF_ERROR(AddDimWithStatus(&final_dims, api::Dim::Static(1)));
      if (shape_spec != nullptr) {
        shape_spec->output_to_sparse_mapping.push_back(-1);
        shape_spec->output_to_processing_mapping.push_back(-1);
      }
    }
  }

  ASSIGN_OR_RETURN(*processing_shape,
                   api::PartialShape::Create(processing_dims));
  ASSIGN_OR_RETURN(*final_shape, api::PartialShape::Create(final_dims));
  return absl::OkStatus();
}

absl::Status ValidateStridedSliceOp(
    const xla_serving::HostBuffer* begin_tensor, const xla_serving::HostBuffer* end_tensor,
    const xla_serving::HostBuffer& strides_tensor, const xla::ifrt::Shape& input_shape,
    int32_t begin_mask_spec, int32_t end_mask_spec, const int32_t ellipsis_mask,
    int32_t new_axis_mask, int32_t shrink_axis_mask,
    xla::ifrt::Shape* processing_shape, xla::ifrt::Shape* final_shape,
    bool* is_identity, bool* is_simple_slice, bool* slice_dim0,
    absl::InlinedVector<int64_t, 4UL>* begin,
    absl::InlinedVector<int64_t, 4UL>* end,
    absl::InlinedVector<int64_t, 4UL>* strides,
    StridedSliceShapeSpec* shape_spec) {
  api::PartialShape::Dimensions input_dims;
  input_dims.reserve(input_shape.dims().size());
  for (int64_t d : input_shape.dims()) {
    ASSIGN_OR_RETURN(api::Dim dim, api::Dim::FromSize(d));
    input_dims.push_back(dim);
  }
  ASSIGN_OR_RETURN(api::PartialShape partial_input_shape,
                   api::PartialShape::Create(input_dims));
  // Validate with PartialShape output
  api::PartialShape partial_processing_shape(xla::ifrt::Shape({})),
      partial_final_shape(xla::ifrt::Shape({}));
  RETURN_IF_ERROR(ValidateStridedSliceOp(
      begin_tensor, end_tensor, strides_tensor, partial_input_shape,
      begin_mask_spec, end_mask_spec, ellipsis_mask, new_axis_mask,
      shrink_axis_mask, &partial_processing_shape, &partial_final_shape,
      is_identity, is_simple_slice, slice_dim0, begin, end, strides,
      shape_spec));

  // Verify that the output shapes are fully known
  absl::StatusOr<xla::ifrt::Shape> full_processing_shape =
      partial_processing_shape.GetStatic();
  absl::StatusOr<xla::ifrt::Shape> full_final_shape =
      partial_final_shape.GetStatic();
  if (!full_processing_shape.ok() || !full_final_shape.ok()) {
    return absl::InternalError(
        absl::StrCat("ValidateStridedSliceOp returned partial shapes ",
                     partial_processing_shape.DebugString(), " and ",
                     partial_final_shape.DebugString()));
  }
  *processing_shape = *std::move(full_processing_shape);
  *final_shape = *std::move(full_final_shape);
  return absl::OkStatus();
}

StridedSliceAssignBCast::StridedSliceAssignBCast(
    const StridedSliceAssignBCast::Vec& input_shape,
    const StridedSliceAssignBCast::Vec& output_shape)
    : valid_(true),
      broadcasting_required_(false),
      reshape_(output_shape.size()),
      bcast_(output_shape.size()),
      result_shape_(output_shape) {
  // The input needs to be reshaped to have the same number of dimensions as
  // the output. This is accomplished by either prepending with ones or removing
  // leading, as necessary.
  size_t input_start = 0;
  size_t prepend_size = 0;
  if (output_shape.size() < input_shape.size()) {
    // Numpy allows assigning a larger rank array to smaller as long as
    // broadcasting would otherwise work and the prefix dimensions are all 1.
    // Though this behavior is undocumented, we allow it here for consistency.
    // See https://github.com/numpy/numpy/issues/21744 for details.
    input_start = input_shape.size() - output_shape.size();
    for (size_t i = 0; i < input_start; ++i) {
      if (input_shape[i] != 1) {
        valid_ = false;
        return;
      }
    }
  } else {
    prepend_size = output_shape.size() - input_shape.size();
  }
  std::fill_n(reshape_.begin(), prepend_size, 1);
  std::copy(input_shape.begin() + input_start, input_shape.end(),
            reshape_.begin() + prepend_size);

  // In order to broadcast, dimensions must either be equal or one.
  for (size_t i = 0; i < output_shape.size(); ++i) {
    if (reshape_[i] == output_shape[i]) {
      bcast_[i] = 1;
    } else if (reshape_[i] == 1) {
      bcast_[i] = output_shape[i];
      broadcasting_required_ = true;
    } else {
      valid_ = false;
      return;
    }
  }
}

bool StridedSliceAssignBCast::RemapDimensions(
    int64_t num_dims, const StridedSliceAssignBCast::Vec& dimension_map) {
  // Each element in the map corresponds to the original result shape, so
  // the sizes must be equal.
  if (dimension_map.size() != result_shape_.size()) {
    return false;
  }

  // Ensure all indices are within-bounds before any modifications are made -
  // otherwise we could be left in a corrupted state.
  for (size_t i = 0; i < dimension_map.size(); ++i) {
    int64_t dim = dimension_map[i];
    if (dim >= num_dims) {
      return false;
    }
  }

  Vec old_reshape = std::move(reshape_);
  Vec old_bcast = std::move(bcast_);
  Vec old_result_shape = std::move(result_shape_);
  reshape_ = Vec(num_dims);
  bcast_ = Vec(num_dims);
  result_shape_ = Vec(num_dims);
  std::fill_n(reshape_.begin(), num_dims, 1);
  std::fill_n(bcast_.begin(), num_dims, 1);
  std::fill_n(result_shape_.begin(), num_dims, 1);
  for (size_t i = 0; i < dimension_map.size(); ++i) {
    int64_t dim = dimension_map[i];
    if (dim >= 0) {
      reshape_[dim] = old_reshape[i];
      bcast_[dim] = old_bcast[i];
      result_shape_[dim] = old_result_shape[i];
    }
  }

  return true;
}

}  // namespace xla_serving::data::kernel
