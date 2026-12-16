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

#ifndef XLA_SERVING_RUNTIME_STABLEHLO_OPTIMIZER_H_
#define XLA_SERVING_RUNTIME_STABLEHLO_OPTIMIZER_H_

#include <cstdint>
#include <vector>

#include "absl/status/status.h"  // from @abseil-cpp
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "xla/pjrt/proto/compile_options.pb.h"  // from @xla

namespace xla_serving {

// `DenseI64ArrayAttr` that a `StablehloOptimizer` may set on an argument of
// the `main` function to require that the host input be transposed with the
// given permutation (output dimension `i` is input dimension `permutation[i]`)
// before the H2D transfer. `StableHloRunner` performs the transpose on the host
// and removes the attribute before compilation.
inline constexpr char kHostTransposeAttr[] = "jsv.host_transpose";

// An interface for optimizing StableHLO models. All implementation must be
// thread-safe and stateless.
class StablehloOptimizer {
 public:
  struct Args {
    // The indices of the arguments in the module that are variables.
    std::vector<int64_t> variable_indices;
    // Indices of module arguments that stay on device (e.g. inter-stage
    // DeviceBuffer inputs) and should not have host-transfer optimizations
    // applied.
    std::vector<int64_t> skipped_input_indices;
    // Indices of module outputs that stay on device (Placement::kDevice) and
    // should not have host-transfer optimizations applied.
    std::vector<int64_t> skipped_output_indices;
    xla::CompileOptionsProto* compile_options = nullptr;
  };
  virtual ~StablehloOptimizer() = default;
  // Optimizes the StableHLO model. The input `module` must not have dynamic
  // shapes.
  virtual absl::Status Optimize(const Args& args, mlir::ModuleOp module);
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_STABLEHLO_OPTIMIZER_H_
