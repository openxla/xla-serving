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

#include "runtime/core/stablehlo.h"  // from @xla_serving

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/memory/memory.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "protos/manifest.pb.h"  // from @xla_serving
#include "runtime/core/stablehlo_utils.h"  // from @xla_serving
#include "runtime/interpreter/manifest_utils.h"  // from @xla_serving
#include "google/protobuf/message.h"
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/xla_data.pb.h"  // from @xla

namespace xla_serving {

namespace {

absl::StatusOr<StableHlo::Spec> BuildSpec(
    const xla_saved_model_manifest::Function& func) {
  TF_ASSIGN_OR_RETURN(std::vector<ArgSpec> input_spec, GetInputSpec(func));
  TF_ASSIGN_OR_RETURN(std::vector<ArgSpec> output_spec, GetOutputSpec(func));

  if (!func.body().has_stable_hlo_body()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Function should have a stable HLO body, but got ",
                     func.DebugString()));
  }

  const xla_saved_model_manifest::StableHloFunctionBody& stable_hlo_body =
      func.body().stable_hlo_body();

  return StableHlo::Spec{
      .inputs = std::move(input_spec),
      .outputs = std::move(output_spec),
      .mlir_module =
          absl::string_view(stable_hlo_body.stable_hlo().inlined_bytes()),
      .mlir_module_kept_var_idx =
          {stable_hlo_body.module_kept_var_idx().begin(),
           stable_hlo_body.module_kept_var_idx().end()},
      .target_platforms = {stable_hlo_body.lowering_platforms().begin(),
                           stable_hlo_body.lowering_platforms().end()},
      .num_input_aliased_output =
          static_cast<int>(stable_hlo_body.num_input_aliased_output()),
  };
}

// Returns the upper bound of user input `input_idx` in the shape bucket that
// `arg_spec` is from: the size of its leading dimension if that dimension is
// marked as an upper bound, and `std::nullopt` otherwise. The size must be
// known.
absl::StatusOr<std::optional<int64_t>> GetUpperBound(const ArgSpec& arg_spec,
                                                     int input_idx) {
  if (!arg_spec.leading_dim_is_upper_bound) {
    return std::nullopt;
  }
  if (arg_spec.shape.empty() || !arg_spec.shape[0].has_value()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "User input #", input_idx,
        " is marked as an upper-bound input, but it has no leading dimension "
        "of a known size: ",
        arg_spec.DebugString()));
  }
  return arg_spec.shape[0];
}

// Returns `upper_bound` as text for an error message.
std::string UpperBoundToString(std::optional<int64_t> upper_bound) {
  return upper_bound.has_value() ? absl::StrCat(*upper_bound) : "none";
}

}  // namespace

absl::StatusOr<std::unique_ptr<StableHlo>> StableHlo::Create(
    absl::Span<const xla_saved_model_manifest::Function* const> funcs) {
  if (funcs.empty()) {
    return absl::InvalidArgumentError(
        "`funcs` should have at least one element");
  }
  std::vector<Spec> specs;
  specs.reserve(funcs.size());
  for (const auto& func : funcs) {
    TF_ASSIGN_OR_RETURN(Spec spec, BuildSpec(*func));
    specs.emplace_back(std::move(spec));
  }
  return absl::WrapUnique(new StableHlo(std::move(specs)));
}

absl::StatusOr<std::unique_ptr<StableHlo>> StableHlo::Create(
    std::vector<Spec> specs) {
  if (specs.empty()) {
    return absl::InvalidArgumentError(
        "`specs` should have at least one element");
  }
  return absl::WrapUnique(new StableHlo(std::move(specs)));
}

absl::StatusOr<std::vector<std::optional<int64_t>>> GetUserInputUpperBounds(
    const StableHlo& stablehlo, int num_weights, int num_user_inputs) {
  // TODO: Support shape buckets with different upper bounds.
  // Until then, an input must have the same upper bound in every bucket:
  // `upper_bounds` holds the upper bounds of bucket 0, and the other buckets
  // are only compared with them.
  std::vector<std::optional<int64_t>> upper_bounds;
  upper_bounds.reserve(num_user_inputs);
  for (int bucket = 0; bucket < stablehlo.specs().size(); ++bucket) {
    const StableHlo::Spec& spec = stablehlo.specs()[bucket];
    for (int i = 0; i < num_user_inputs; ++i) {
      TF_ASSIGN_OR_RETURN(std::optional<int64_t> upper_bound,
                          GetUpperBound(spec.inputs[num_weights + i], i));
      if (bucket == 0) {
        upper_bounds.push_back(upper_bound);
        continue;
      }
      if (upper_bound != upper_bounds[i]) {
        return absl::UnimplementedError(absl::StrCat(
            "User input #", i,
            " has different upper bounds in different shape buckets, which is "
            "not supported yet: ",
            UpperBoundToString(upper_bounds[i]), " in bucket #0 and ",
            UpperBoundToString(upper_bound), " in bucket #", bucket));
      }
    }
  }
  return upper_bounds;
}

}  // namespace xla_serving
