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

#include "runtime/libs/ifrt/executable_build_utils.h"  // from @xla_serving

#include <memory>
#include <string>
#include <utility>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "runtime/libs/ifrt/persistent_compilation_cache/ifrt_persistent_compilation_cache.h"  // from @xla_serving
#include "xla/debug_options_flags.h"  // from @xla
#include "xla/pjrt/pjrt_compiler.h"  // from @xla
#include "xla/pjrt/pjrt_executable.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/executable.h"  // from @xla
#include "xla/python/ifrt/hlo/hlo_program.h"  // from @xla
#include "xla/python/ifrt/program.h"  // from @xla
#include "xla/python/pjrt_ifrt/xla_compiler.h"  // from @xla
#include "xla/service/compilation_environments.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/xla_data.pb.h"  // from @xla

namespace xla_serving {

namespace {

xla::CompileOptions GetDefaultCompileOptions(
    const BuildIfrtExecutableOptions& options) {
  xla::CompileOptions xla_compile_options;
  if (options.compilation_environments) {
    *xla_compile_options.executable_build_options.mutable_comp_envs() =
        *options.compilation_environments;
  }
  xla_compile_options.executable_build_options.set_num_replicas(
      options.num_replicas);
  xla_compile_options.executable_build_options.set_num_partitions(
      options.num_cores_per_replica);
  xla_compile_options.executable_build_options.set_use_spmd_partitioning(true);
  *xla_compile_options.executable_build_options.mutable_debug_options() =
      xla::GetDebugOptionsFromFlags();
  xla_compile_options.parameter_is_tupled_arguments = false;
  xla_compile_options.compile_portable_executable =
      options.compile_portable_executable;
  if (xla_compile_options.compile_portable_executable) {
    xla_compile_options.executable_build_options.clear_device_assignment();
  } else {
    xla_compile_options.executable_build_options.set_device_assignment(
        *options.device_assignment);
  }
  return xla_compile_options;
}

bool IsDensePinnedModule(mlir::ModuleOp module) {
  auto frontend_attrs =
      module->getAttrOfType<mlir::DictionaryAttr>("mhlo.frontend_attributes");
  if (!frontend_attrs) {
    return false;
  }
  auto compute_type =
      frontend_attrs.getAs<mlir::StringAttr>("_xla_compute_type");
  return compute_type && compute_type.getValue() == "dense";
}

// Disables TensorCore-launched SparseCore auto-offload passes when a module is
// explicitly pinned to TensorCore (`_xla_compute_type="dense"`), avoiding
// `CORE_TYPE_TC` synchronization hazards under `mpmd`.
void DisableTpuSparseCoreAutoOffload(xla::CompileOptions& options) {
  static constexpr absl::string_view kAutoOffloadFlags[] = {
      "xla_tpu_enable_concurrent_sparse_core_offloading",
      "xla_tpu_enable_offloading_copy_to_sparsecore",
      "xla_tpu_enable_offloading_dynamic_padding_to_sparsecore",
      "xla_tpu_enable_offloading_scatter_to_sparsecore",
      "xla_tpu_enable_offloading_slice_to_sparsecore",
      "xla_tpu_enable_sparse_core_collective_offload_2d_all_gather",
      "xla_tpu_enable_sparse_core_collective_offload_3d_all_gather",
      "xla_tpu_enable_sparse_core_collective_offload_all_gather",
      "xla_tpu_enable_sparse_core_collective_offload_all_reduce",
      "xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter",
      "xla_tpu_enable_sparse_core_collective_offload_ragged_all_to_all",
      "xla_tpu_enable_sparse_core_collective_offload_reduce_scatter",
      "xla_tpu_offload_gather_to_sparsecore",
  };
  for (absl::string_view flag_name : kAutoOffloadFlags) {
    bool already_set = false;
    for (const auto& [existing_key, unused_value] :
         options.env_option_overrides) {
      if (existing_key == flag_name) {
        already_set = true;
        break;
      }
    }
    if (!already_set) {
      options.env_option_overrides.emplace_back(std::string(flag_name), false);
    }
  }
}

}  // namespace

absl::StatusOr<xla::ifrt::LoadedExecutableRef> BuildIfrtExecutable(
    mlir::ModuleOp stablehlo_module, const BuildIfrtExecutableOptions& options,
    std::shared_ptr<xla::ifrt::Client> ifrt_client,
    IfrtPersistentCompilationCache* persistent_compilation_cache) {
  xla::CompileOptions xla_compile_options;
  if (options.compile_options == nullptr) {
    xla_compile_options = GetDefaultCompileOptions(options);
  } else {
// Some CompilationEnvironment protos used by libtpu are not compiled into the
// binary, so we need to clear them when compiling on GCE.
// TODO: Support compilation environment protos on GCE.
#ifdef XLA_SERVING_ON_GCE
    if (options.compile_options->has_executable_build_options() &&
        options.compile_options->executable_build_options().has_comp_envs()) {
      options.compile_options->mutable_executable_build_options()
          ->clear_comp_envs();
    }
#endif
    TF_ASSIGN_OR_RETURN(xla_compile_options, xla::CompileOptions::FromProto(
                                                 *options.compile_options));
    // TODO: Remove these overrides once the compile options are
    // fully supported.
    xla_compile_options.executable_build_options.set_num_replicas(
        options.num_replicas);
    xla_compile_options.executable_build_options.set_num_partitions(
        options.num_cores_per_replica);
    xla_compile_options.executable_build_options.set_use_spmd_partitioning(
        true);
    xla_compile_options.parameter_is_tupled_arguments = false;
    if (options.device_assignment.has_value()) {
      xla_compile_options.executable_build_options.set_device_assignment(
          *options.device_assignment);
    } else {
      xla_compile_options.executable_build_options.clear_device_assignment();
      xla_compile_options.compile_portable_executable = true;
    }
  }
  if (ifrt_client->platform_id() == xla::TpuId() &&
      IsDensePinnedModule(stablehlo_module)) {
    DisableTpuSparseCoreAutoOffload(xla_compile_options);
  }
  TF_ASSIGN_OR_RETURN(xla::ifrt::DeviceListRef devices,
                      xla::ifrt::GetDeviceListFromXlaCompileOptions(
                          ifrt_client.get(), xla_compile_options));

  auto hlo_program = std::make_unique<xla::ifrt::HloProgram>(stablehlo_module);

  auto execute_compile_and_load =
      [&](std::unique_ptr<xla::ifrt::Program> program,
          std::unique_ptr<xla::ifrt::CompileOptions> options)
      -> absl::StatusOr<xla::ifrt::LoadedExecutableRef> {
    return ifrt_client->GetDefaultCompiler()
        ->CompileAndLoad(std::move(program), std::move(options))
        .Await();
  };

  if (persistent_compilation_cache == nullptr ||
      ifrt_client->platform_id() == xla::CpuId()) {
    return execute_compile_and_load(
        std::move(hlo_program), std::make_unique<xla::ifrt::XlaCompileOptions>(
                                    xla_compile_options, devices));
  }

  return persistent_compilation_cache->LookupLoadedExecutableOrCreate(
      std::move(hlo_program), devices, xla_compile_options, ifrt_client.get(),
      std::move(execute_compile_and_load));
}

std::string GetProgramFingerprintWithTimestamp(
    absl_nonnull xla::ifrt::LoadedExecutableRef ifrt_executable,
    absl::Time now) {
  std::string program_fingerprint = std::string(kMissingProgramFingerprint);
  const auto now_timestamp = absl::ToUnixMicros(now);
  if (const auto canonical_program_fingerprint = ifrt_executable->Fingerprint();
      canonical_program_fingerprint.ok() &&
      canonical_program_fingerprint->has_value()) {
    program_fingerprint = canonical_program_fingerprint->value();
  }
  return absl::StrCat(program_fingerprint,
                      kProgramFingerprintAndTimestampDelimiter, now_timestamp);
}

}  // namespace xla_serving
