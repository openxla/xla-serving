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

#ifndef XLA_SERVING_DATA_KERNELS_UTIL_OPS_UTIL_H_
#define XLA_SERVING_DATA_KERNELS_UTIL_OPS_UTIL_H_

// This file contains utilities for various operations.

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "unsupported/Eigen/CXX11/Tensor"
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel {

// Calculates broadcast starting index and size.  For SAME padding, addition
// padding could be applied to right, left, top and bottom.  Depending on the
// current index, input size, kernel size, stride, padding size, the starting
// index and size for broadcast for that dimension are different from the
// current index and kernel size.
// This is mainly used by gradient algorithms for pooling operations.
absl::Status GetBroadcastSize(int index, int in_size, int ksize, int stride,
                              int pad_size, int* bindex, int* bsize);

// Given a shape 's' of a tensor of type T. Returns true iff the
// number of bytes occupied by each dim 0 (i.e., &tensor(i + 1, ...) -
// &tensor(i, ...)) is multiple of EIGEN_MAX_ALIGN_BYTES.
template <typename T>
bool IsInnerDimsSizeAligned(absl::Span<const int64_t> dims) {
  if (dims.empty()) return false;
  const int64_t dim0_size = dims[0];
  if (dim0_size == 0) return false;
#if EIGEN_MAX_ALIGN_BYTES == 0
  return true;
#else
  size_t bytes_per_dim = sizeof(T);
  for (size_t i = 1; i < dims.size(); ++i) {
    bytes_per_dim *= static_cast<size_t>(dims[i]);
  }
  return bytes_per_dim % EIGEN_MAX_ALIGN_BYTES == 0;
#endif
}

template <typename T>
bool IsInnerDimsSizeAligned(const xla::ifrt::Shape& s) {
  if (s.dims().empty()) return false;
  const int64_t dim0_size = s.dims()[0];
  if (dim0_size == 0) return false;
#if EIGEN_MAX_ALIGN_BYTES == 0
  return true;
#else
  const int64_t bytes_per_dim0 = (s.num_elements() / dim0_size) * sizeof(T);
  return bytes_per_dim0 % EIGEN_MAX_ALIGN_BYTES == 0;
#endif
}

// Given a shape 's' of a tensor of type T and the `start` and `end` index of a
// dim 0 slice, returns true iff slice is aligned with respect to original
// tensor. Here aligned implies the address is a multiple of
// EIGEN_MAX_ALIGN_BYTES.
template <typename T>
bool IsDim0SliceAligned(absl::Span<const int64_t> dims, int64_t start,
                        int64_t end_or_size) {
  if (dims.size() == 1) {
#if EIGEN_MAX_ALIGN_BYTES == 0
    return true;
#else
    bool start_aligned = (start * sizeof(T)) % EIGEN_MAX_ALIGN_BYTES == 0;
    // End is aligned if either the explicit end index is passed and is a
    // multiple of EIGEN_MAX_ALIGN_BYTES, or the start index is aligned and
    // the size is aligned. So for convenience we can either pass start and
    // index, or start and size.
    bool end_aligned = (end_or_size * sizeof(T)) % EIGEN_MAX_ALIGN_BYTES == 0;
    return start_aligned && end_aligned;
#endif
  } else {
    return IsInnerDimsSizeAligned<T>(dims);
  }
}

template <typename T>
bool IsDim0SliceAligned(const xla::ifrt::Shape& s, int64_t start,
                        int64_t end_or_size) {
  return IsDim0SliceAligned<T>(s.dims(), start, end_or_size);
}

// Returns <suffix> sanitized to have only [a-zA-Z0-9-_].
std::string SanitizeThreadSuffix(std::string suffix);

// Helper to compute 'strides' given dimension sizes. I.e.,
// strides[i] = prod(shape.dim_size[(i+1):])
template <typename T>
absl::InlinedVector<T, 8> ComputeStride(absl::Span<const int64_t> dims) {
  const int ndims = dims.size();
  absl::InlinedVector<T, 8> strides(ndims);
  T stride = 1;
  for (int i = ndims - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= static_cast<T>(dims[i]);
  }
  return strides;
}

template <typename T>
absl::InlinedVector<T, 8> ComputeStride(const xla::ifrt::Shape& shape) {
  return ComputeStride<T>(shape.dims());
}

// Helper to compute 'strides' given an Eigen TensorDimensions
template <typename T, typename EigenDimensions>
absl::InlinedVector<T, 8> ComputeEigenStrides(const EigenDimensions& shape) {
  const int ndims = shape.rank();
  absl::InlinedVector<T, 8> strides(ndims);
  T stride = 1;
  for (int i = ndims - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= static_cast<T>(shape[i]);
  }
  return strides;
}

}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_UTIL_OPS_UTIL_H_
