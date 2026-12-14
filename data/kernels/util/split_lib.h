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

#ifndef XLA_SERVING_DATA_KERNELS_UTIL_SPLIT_LIB_H_
#define XLA_SERVING_DATA_KERNELS_UTIL_SPLIT_LIB_H_

// CPU-only functor definitions for SplitOp.

#ifndef EIGEN_USE_THREADS
#define EIGEN_USE_THREADS
#endif

#include "unsupported/Eigen/CXX11/Tensor"
#include "data/kernels/util/ttypes.h"  // from @xla_serving

namespace xla_serving::data::kernel {
namespace functor {

template <typename Device, typename T>
struct SplitCustom {
  void operator()(const Device& d, typename TTypes<T, 2>::Tensor output,
                  typename TTypes<T, 2>::ConstTensor input,
                  Eigen::DenseIndex slice_index, Eigen::DenseIndex slice_size);
};

template <typename Device, typename T, int NDims>
struct Split {
  void operator()(const Device& d, typename TTypes<T, NDims>::Tensor output,
                  typename TTypes<T, NDims>::ConstTensor input,
                  const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_indices,
                  const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_sizes);
};

// Neptune Data uses `Eigen::DefaultDevice` as `CPUDevice` (TF specializes this
// for `Eigen::ThreadPoolDevice`).
template <typename T, int NDims>
struct Split<Eigen::DefaultDevice, T, NDims> {
  void operator()(const Eigen::DefaultDevice& d,
                  typename TTypes<T, NDims>::Tensor output,
                  typename TTypes<T, NDims>::ConstTensor input,
                  const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_indices,
                  const Eigen::DSizes<Eigen::DenseIndex, NDims>& slice_sizes);
};

}  // namespace functor
}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_UTIL_SPLIT_LIB_H_
