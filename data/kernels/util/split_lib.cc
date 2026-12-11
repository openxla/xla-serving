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

#ifndef EIGEN_USE_THREADS
#define EIGEN_USE_THREADS
#endif

#include "data/kernels/util/split_lib.h"  // from @xla_serving

#include <complex>  // IWYU pragma: keep

#include "unsupported/Eigen/CXX11/Tensor"
#include "data/kernels/macros.h"  // from @xla_serving
#include "data/kernels/util/ttypes.h"  // from @xla_serving
#include "tsl/platform/tstring.h"  // from @tsl

namespace xla_serving::data::kernel {
namespace functor {

template <typename Device, typename T>
void SplitCustom<Device, T>::operator()(
    const Device& d, typename TTypes<T, 2>::Tensor output,
    typename TTypes<T, 2>::ConstTensor input, Eigen::DenseIndex slice_index,
    Eigen::DenseIndex slice_size) {
  Eigen::DSizes<Eigen::DenseIndex, 2> indices{0, slice_index};
  Eigen::DSizes<Eigen::DenseIndex, 2> sizes{output.dimension(0), slice_size};
  if (output.size() < 131072) {
    output = input.slice(indices, sizes);
  } else {
    output.device(d) = input.slice(indices, sizes);
  }
}

template <typename T, int NDims>
void Split<Eigen::DefaultDevice, T, NDims>::operator()(
    const Eigen::DefaultDevice& d, typename TTypes<T, NDims>::Tensor output,
    typename TTypes<T, NDims>::ConstTensor input,
    const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_indices,
    const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_sizes) {
  if (output.size() < 131072) {
    output = input.slice(slice_indices, slice_sizes);
  } else {
    output.device(d) = input.slice(slice_indices, slice_sizes);
  }
}

#define DEFINE_CPU_KERNELS(T, ...)                   \
  template struct Split<Eigen::DefaultDevice, T, 2>; \
  template struct Split<Eigen::DefaultDevice, T, 3>; \
  template struct SplitCustom<Eigen::DefaultDevice, T>;

ND_APPLY_ALL_NUMBER_CASE(DEFINE_CPU_KERNELS)
DEFINE_CPU_KERNELS(bool)
DEFINE_CPU_KERNELS(tsl::tstring)

#undef DEFINE_CPU_KERNELS

}  // namespace functor
}  // namespace xla_serving::data::kernel
