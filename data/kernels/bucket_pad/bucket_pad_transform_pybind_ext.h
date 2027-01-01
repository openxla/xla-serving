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

#ifndef XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_PYBIND_EXT_H_
#define XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_PYBIND_EXT_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @abseil-cpp
#include "data/kernels/bucket_pad/bucket_pad_transform.h"  // from @xla_serving
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/processor/cc/utils/default_value.pb.h"  // from @xla_serving
#include "data/processor/python/transform_pybind.h"  // from @xla_serving
#include "include/pybind11/pybind11.h"  // from @pybind11_bazel
#include "include/pybind11/stl.h"  // from @pybind11_bazel
#include "pybind11_abseil/status_casters.h"  // from @pybind11_abseil
#include "pybind11_protobuf/native_proto_caster.h"  // from @pybind11_protobuf

namespace xla_serving::data::composite {

// Custom pybind11 registration for BucketPadTransform so optional `metric_name`
// defaults to "" in Python (preserving backwards compatibility with 3-argument
// callers that omit `metric_name`), while avoiding proto default arguments at
// module import time.
template <>
inline void RegisterPybindTransformExt<transforms::BucketPadTransform>(
    pybind11::module& m, const std::string& name) {
  using T = transforms::BucketPadTransform;
  auto cls = pybind11::classh<T, TransformBase>(m, name.c_str());
  cls.def(pybind11::init([](std::vector<int64_t> target_dimensions,
                            int32_t axis, utils::DefaultValue pad_value,
                            std::string metric_name) {
            auto result =
                T::Create(std::move(target_dimensions), axis,
                          std::move(pad_value), std::move(metric_name));
            if (!result.ok()) {
              throw std::runtime_error(std::string(result.status().message()));
            }
            return (*result).release();
          }),
          pybind11::arg("target_dimensions"), pybind11::arg("axis"),
          pybind11::arg("pad_value"), pybind11::arg("metric_name") = "");
  cls.def_property_readonly("name", [name](const T&) { return name; });
  cls.def(
      "execute",
      [](T& self, api::ExecuteContext& context) {
        absl::Status status = self.Execute(context);
        if (!status.ok()) {
          throw std::runtime_error(std::string(status.message()));
        }
      },
      "Internal api: Execute the transform with an explicitly provided "
      "api::ExecuteContext.");
  cls.def("execute", &T::operator(), "Execute the transform directly.");
  cls.def("__call__", &T::operator(), "Execute the transform directly.");
}

}  // namespace xla_serving::data::composite

#endif  // XLA_SERVING_DATA_KERNELS_BUCKET_PAD_BUCKET_PAD_TRANSFORM_PYBIND_EXT_H_
