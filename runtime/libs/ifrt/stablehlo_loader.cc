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

#include "runtime/libs/ifrt/stablehlo_loader.h"  // from @xla_serving

#include <algorithm>
#include <string>

#include "absl/base/no_destructor.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "llvm/include/llvm/Support/ThreadPool.h"  // from @llvm-project
#include "llvm/include/llvm/Support/Threading.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/Extensions/AllExtensions.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Shape/IR/Shape.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinDialect.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"  // from @llvm-project
#include "stablehlo/dialect/ChloOps.h"  // from @stablehlo
#include "stablehlo/dialect/Register.h"  // from @stablehlo
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "xla/pjrt/mlir_to_hlo.h"  // from @xla
#include "xla/tsl/platform/env.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla

namespace xla_serving {
namespace {

llvm::DefaultThreadPool& GetSharedStableHloThreadPool() {
  static absl::NoDestructor<llvm::DefaultThreadPool> thread_pool([] {
    // Cap worker threads so high-core-count hosts do not over-allocate threads.
    constexpr unsigned kMaxThreads = 16;
    const unsigned hw = llvm::hardware_concurrency().compute_thread_count();
    const unsigned num_threads = std::clamp(hw, 1u, kMaxThreads);
    return llvm::hardware_concurrency(num_threads);
  }());
  return *thread_pool;
}

}  // namespace

StableHloLoader::StableHloLoader() {
  context_.setThreadPool(GetSharedStableHloThreadPool());
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> StableHloLoader::Load(
    absl::string_view stablehlo_str) {
  // Load a superset of dialects; we should check at serialization time that
  // we only include allowable dialects.
  context_.loadDialect<mlir::func::FuncDialect>();
  context_.loadDialect<mlir::stablehlo::StablehloDialect>();
  context_.loadDialect<mlir::chlo::ChloDialect>();
  // Register dialect extensions.
  mlir::DialectRegistry registry;
  registry.insert<mlir::BuiltinDialect>();
  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::tensor::TensorDialect>();
  registry.insert<mlir::shape::ShapeDialect>();
  mlir::func::registerAllExtensions(registry);
  mlir::stablehlo::registerAllDialects(registry);

  context_.appendDialectRegistry(registry);

  TF_ASSIGN_OR_RETURN(auto module,
                      xla::ParseMlirModuleString(stablehlo_str, context_));

  context_.loadAllAvailableDialects();
  return module;
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> StableHloLoader::LoadFromFile(
    absl::string_view mlir_path) {
  std::string stablehlo_str;
  CHECK_OK(tsl::ReadFileToString(tsl::Env::Default(), std::string(mlir_path),
                                   &stablehlo_str));

  return Load(stablehlo_str);
}

}  // namespace xla_serving
