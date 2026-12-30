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

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "xla/tsl/platform/resource_loader.h"
#include "gtest/gtest.h"
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "llvm/include/llvm/Support/ThreadPool.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Threading.h"  // from @llvm-project
#include "xla/tsl/platform/env.h"  // from @xla
#include "xla/tsl/platform/errors.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla

namespace xla_serving {
namespace {
absl::StatusOr<std::string> GetStableHloString(absl::string_view mlir_path) {
  std::string content;
  TF_RETURN_IF_ERROR(tsl::ReadFileToString(
      tsl::Env::Default(), std::string(mlir_path), &content));
  return content;
}

TEST(StableHloLoaderTest, Load) {
  const std::string kMlirPath = tsl::GetDataDependencyFilepath(
      "runtime/libs/ifrt/testdata/simple.serializedmlir");

  TF_ASSERT_OK_AND_ASSIGN(std::string stablehlo_str,
                          GetStableHloString(kMlirPath));

  StableHloLoader loader;
  auto module = loader.Load(stablehlo_str).value();
  ASSERT_TRUE(module);
  ASSERT_EQ(module->getName()->str(), "jit_jax_model_fn");
}

TEST(StableHloLoaderTest, ConcurrentLoadsShareBoundedThreadPool) {
  const std::string kMlirPath = tsl::GetDataDependencyFilepath(
      "runtime/libs/ifrt/testdata/simple.serializedmlir");
  TF_ASSERT_OK_AND_ASSIGN(std::string stablehlo_str,
                          GetStableHloString(kMlirPath));
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 4;
  constexpr int kParallelTasksPerLoad = 16;
  std::vector<std::unique_ptr<tsl::Thread>> threads;
  std::vector<llvm::ThreadPoolInterface*> pools(kNumThreads, nullptr);
  std::vector<unsigned> max_concurrencies(kNumThreads, 0);
  std::atomic<int> parallel_tasks_executed{0};
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(tsl::Env::Default()->StartThread(
        tsl::ThreadOptions(), "stablehlo_loader_test", [&, i] {
          for (int iter = 0; iter < kIterations; ++iter) {
            StableHloLoader loader;
            auto module = loader.Load(stablehlo_str);
            EXPECT_TRUE(module.ok()) << module.status();
            if (!module.ok()) return;
            EXPECT_TRUE(*module);
            if (!*module) return;
            EXPECT_EQ((*module)->getName()->str(), "jit_jax_model_fn");
            mlir::MLIRContext* ctx = (*module)->getContext();
            EXPECT_TRUE(ctx->isMultithreadingEnabled());
            if (!ctx->isMultithreadingEnabled()) return;
            llvm::ThreadPoolInterface* pool = &ctx->getThreadPool();
            if (pools[i] == nullptr) {
              pools[i] = pool;
              max_concurrencies[i] = pool->getMaxConcurrency();
            } else {
              EXPECT_EQ(pool, pools[i]);
            }
            mlir::parallelFor(ctx, 0, kParallelTasksPerLoad, [&](std::size_t) {
              parallel_tasks_executed.fetch_add(1, std::memory_order_relaxed);
            });
          }
        }));
  }
  threads.clear();  // Joins all worker threads.
  EXPECT_EQ(parallel_tasks_executed.load(),
            kNumThreads * kIterations * kParallelTasksPerLoad);
  ASSERT_NE(pools[0], nullptr);
  for (int i = 0; i < kNumThreads; ++i) {
    EXPECT_NE(pools[i], nullptr);
    EXPECT_EQ(pools[i], pools[0]);
    EXPECT_GE(max_concurrencies[i], 1u);
    EXPECT_LE(max_concurrencies[i], 16u);
  }
}

TEST(StableHloLoaderTest, PeerDestructionAndInvalidInputPreserveSharedPool) {
  const std::string kMlirPath = tsl::GetDataDependencyFilepath(
      "runtime/libs/ifrt/testdata/simple.serializedmlir");
  TF_ASSERT_OK_AND_ASSIGN(std::string stablehlo_str,
                          GetStableHloString(kMlirPath));

  StableHloLoader loader_b;
  llvm::ThreadPoolInterface* shared_pool = nullptr;
  {
    StableHloLoader loader_a;
    TF_ASSERT_OK_AND_ASSIGN(auto module_a, loader_a.LoadFromFile(kMlirPath));
    ASSERT_TRUE(module_a);
    EXPECT_EQ(module_a->getName()->str(), "jit_jax_model_fn");
    mlir::MLIRContext* ctx_a = module_a->getContext();
    ASSERT_TRUE(ctx_a->isMultithreadingEnabled());
    shared_pool = &ctx_a->getThreadPool();
    EXPECT_GE(shared_pool->getMaxConcurrency(), 1u);
    EXPECT_LE(shared_pool->getMaxConcurrency(), 16u);

    std::atomic<int> tasks_a{0};
    mlir::parallelFor(ctx_a, 0, 8, [&](std::size_t) {
      tasks_a.fetch_add(1, std::memory_order_relaxed);
    });
    EXPECT_EQ(tasks_a.load(), 8);
  }  // Destroys module_a then loader_a while loader_b remains alive.

  // Invalid input should fail cleanly without corrupting loader_b or the pool.
  EXPECT_FALSE(loader_b.Load("not valid mlir").ok());

  // Subsequent sequential loads on loader_b should succeed on the same pool.
  TF_ASSERT_OK_AND_ASSIGN(auto module_b1, loader_b.LoadFromFile(kMlirPath));
  ASSERT_TRUE(module_b1);
  EXPECT_EQ(module_b1->getName()->str(), "jit_jax_model_fn");
  mlir::MLIRContext* ctx_b = module_b1->getContext();
  ASSERT_TRUE(ctx_b->isMultithreadingEnabled());
  EXPECT_EQ(&ctx_b->getThreadPool(), shared_pool);

  TF_ASSERT_OK_AND_ASSIGN(auto module_b2, loader_b.Load(stablehlo_str));
  ASSERT_TRUE(module_b2);
  EXPECT_EQ(module_b2->getName()->str(), "jit_jax_model_fn");
  EXPECT_EQ(&module_b2->getContext()->getThreadPool(), shared_pool);

  std::atomic<int> tasks_b{0};
  mlir::parallelFor(ctx_b, 0, 8, [&](std::size_t) {
    tasks_b.fetch_add(1, std::memory_order_relaxed);
  });
  EXPECT_EQ(tasks_b.load(), 8);
}
}  // namespace
}  // namespace xla_serving
