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

#ifndef XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_ORBAX_CALLBACK_GRPC_SERVER_H_
#define XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_ORBAX_CALLBACK_GRPC_SERVER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/base/thread_annotations.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/container/flat_hash_set.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "include/grpcpp/server_context.h"  // from @grpc
#include "include/grpcpp/support/server_callback.h"  // from @grpc
#include "protos/grpc/get_model_metadata.pb.h"  // from @xla_serving
#include "protos/grpc/model_server_config.pb.h"  // from @xla_serving
#include "protos/grpc/predict.pb.h"  // from @xla_serving
#include "protos/grpc/prediction_service.grpc.pb.h"  // from @xla_serving
#include "runtime/core/allocator.h"  // from @xla_serving
#include "runtime/core/value.h"  // from @xla_serving
#include "runtime/interpreter/interpreter.h"  // from @xla_serving
#include "runtime/interpreter/run_options.h"  // from @xla_serving
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla

namespace xla_serving {
namespace serving {

struct OrbaxCallbackGrpcServerOptions {
#if ENABLE_TF == 1
  bool enable_lazy_loading = true;
  bool lazy_loading_use_graph_executor = true;
  bool enable_mlrt = true;
  bool allow_xla_cpu = true;
  bool hoist_invariant_ops = true;
  bool sink_in_invariant_ops = true;
  int64_t cost_threshold = 10000;
#endif
  bool warmup_server = false;
  bool warmup_all_batch_sizes = false;
  int thread_pool_num_threads = 0;
  // CPU only. If true, uses the NanoRt IFRT client instead of the PjRt CPU
  // client.
  bool use_nanort_cpu_client = true;
  // Only used when `use_nanort_cpu_client` is true. If true, NanoRt uses the
  // server's computation (intra-op) thread pool for intra-op parallelism, so
  // no extra compute threads are created. Otherwise NanoRt uses its own
  // process-wide intra-op thread pool.
  bool nanort_share_computation_thread_pool = true;
  // GPU only. If true, routes interpreter host buffer allocations through
  // `PjRtHostAllocator` backed by the PjRt GPU client's built-in pinned host
  // memory allocator to skip H2D/D2H staging buffers.
  bool gpu_use_pjrt_host_allocator = false;
  // TPU only. If true, enables premapped buffer in the PjRt TPU client.
  bool tpu_use_premapped_buffer = false;
  // TPU only. Size in bytes of the premapped buffer for the PjRt TPU client
  // when `tpu_use_premapped_buffer` is true. Defaults to 2 GiB.
  size_t tpu_premapped_buffer_size = 2 * (1ULL << 30);
  // TPU only. Number of premapped partitions per device for the PjRt TPU client
  // when `tpu_use_premapped_buffer` is true.
  int tpu_num_premapped_partitions_per_device = 1;
  // Selects which AOT compiled executables to load from the manifest. Required
  // to serve a bundle produced by `xsm-cli recompile`.
  std::string target_topology_label;
};

class OrbaxCallbackGrpcServer final

    : public xla_serving::serving::PredictionService::CallbackService {
 public:
  class ModelEntry {
   public:
    ModelEntry(ModelConfig requested_config, int64_t serving_version,
               std::unique_ptr<xla_serving::Interpreter> interpreter);

    ModelEntry(const ModelEntry&) = delete;
    ModelEntry& operator=(const ModelEntry&) = delete;

    const ModelConfig& requested_config() const { return requested_config_; }
    const std::string& name() const { return requested_config_.name(); }
    const std::string& base_path() const {
      return requested_config_.base_path();
    }
    int64_t serving_version() const { return serving_version_; }
    xla_serving::Interpreter& interpreter() const { return *interpreter_; }

   private:
    const ModelConfig requested_config_;
    const int64_t serving_version_;
    const std::unique_ptr<xla_serving::Interpreter> interpreter_;
  };

  OrbaxCallbackGrpcServer(OrbaxCallbackGrpcServer&& other) = delete;
  OrbaxCallbackGrpcServer& operator=(OrbaxCallbackGrpcServer&& other) = delete;

  OrbaxCallbackGrpcServer(const OrbaxCallbackGrpcServer&) = delete;
  OrbaxCallbackGrpcServer& operator=(const OrbaxCallbackGrpcServer&) = delete;

  // Creates an OrbaxCallbackGrpcServer from a ModelServerConfig.
  static absl::StatusOr<std::unique_ptr<OrbaxCallbackGrpcServer>> Create(
      const ModelServerConfig& config,
      const OrbaxCallbackGrpcServerOptions& options =
          OrbaxCallbackGrpcServerOptions());

  // Creates an OrbaxCallbackGrpcServer for a single model
  // (backward-compatible).
  static absl::StatusOr<std::unique_ptr<OrbaxCallbackGrpcServer>> Create(
      absl::string_view model_name, absl::string_view model_path,
      const OrbaxCallbackGrpcServerOptions& options =
          OrbaxCallbackGrpcServerOptions());

  // Creates an OrbaxCallbackGrpcServer with pre-built model entries for unit
  // tests without initializing an IFRT client or thread pools. All entries in
  // `models` must be non-null.
  static std::unique_ptr<OrbaxCallbackGrpcServer> CreateForTesting(
      absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>> models);

  // Dynamically reloads models to match `config` using a two-pass per-model
  // swap strategy.
  //
  // Validates `config` up front before mutating any state. Models whose full
  // `ModelConfig` proto is unchanged (normalizing omitted `version` to the
  // currently serving version) are reused without reloading. Pass 1 loads,
  // optionally warms up, and immediately swaps each added or updated model
  // off the serving lock (dropping the retired `ModelEntry` off-lock to
  // target best-effort N + 1 accelerator memory residency). When `version` is
  // explicitly specified, updating an existing model's config requires a new
  // version distinct from the currently serving version; when `version` is
  // omitted, config updates auto-increment `current_version + 1`. Pass 2 erases
  // removed models only after Pass 1 succeeds. On a Pass 1 failure,
  // already-swapped models remain live on their new versions while failed and
  // removed models stay on their existing versions for automatic retry.
  absl::Status ReloadConfig(const ModelServerConfig& config);
  // Handles the GetModelMetadata RPC.
  grpc::ServerUnaryReactor* GetModelMetadata(
      grpc::CallbackServerContext* context,
      const xla_serving::serving::GetModelMetadataRequest* request,
      xla_serving::serving::GetModelMetadataResponse* response) override;

  // Handles the Predict RPC.
  grpc::ServerUnaryReactor* Predict(
      grpc::CallbackServerContext* context,
      const xla_serving::serving::PredictRequest* request,
      xla_serving::serving::PredictResponse* response) override;

 private:
  using ModelMap =
      absl::flat_hash_map<std::string, std::shared_ptr<ModelEntry>>;
  static constexpr int kThreadPoolNumThreads = 16;

  // Encapsulates the live model map, its two-lock concurrency contract, and
  // off-thread `ModelEntry` teardown.
  //
  // Serving RPCs call `Lookup()` which acquires only `models_mutex_` briefly
  // (~20-50 ns). All post-construction mutations (`Swap`, `EraseExcept`) and
  // reload snapshots (`Snapshot`) statically require holding `reload_mutex_` so
  // at most one reload runs at a time and snapshots remain valid across
  // off-lock model loading and warmup.
  class ModelRegistry final {
   public:
    struct SnapshotEntry {
      ModelConfig requested_config;
      int64_t serving_version = 0;
    };

    explicit ModelRegistry(
        absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>>
            initial_models);

    ModelRegistry(const ModelRegistry&) = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;

    // Serving path lookup: acquires only `models_mutex_` briefly and never
    // touches `reload_mutex_`. Returns `nullptr` if not found (or if
    // `requested_name` is empty and multiple models are loaded).
    absl_nullable std::shared_ptr<ModelEntry> Lookup(
        absl::string_view requested_name)
        ABSL_LOCKS_EXCLUDED(reload_mutex_, models_mutex_);

    // Wraps `entry` with a custom deleter that posts deletion onto
    // `model_cleanup_thread_pool_` so retired models are never destroyed inline
    // on `SharedBatchScheduler` worker threads.
    absl_nonnull std::shared_ptr<ModelEntry> MakeModelEntry(
        absl_nonnull std::unique_ptr<ModelEntry> entry);

    absl::Mutex& reload_mutex() ABSL_LOCK_RETURNED(reload_mutex_) {
      return reload_mutex_;
    }

    absl::flat_hash_map<std::string, SnapshotEntry> Snapshot()
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(reload_mutex_)
        ABSL_LOCKS_EXCLUDED(models_mutex_);

    void Swap(absl_nonnull std::shared_ptr<ModelEntry> entry)
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(reload_mutex_)
        ABSL_LOCKS_EXCLUDED(models_mutex_);

    void EraseExcept(
        const absl::flat_hash_set<absl::string_view>& desired_names)
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(reload_mutex_)
        ABSL_LOCKS_EXCLUDED(models_mutex_);

   private:
    // Lock ordering: whenever both locks are acquired, `reload_mutex_` must be
    // acquired before `models_mutex_` (never the reverse).
    absl::Mutex reload_mutex_;
    absl::Mutex models_mutex_;
    // Declared immediately before `models_` so `~ModelRegistry` destroys
    // `models_` first, then joins the cleanup thread to drain all deferred
    // `ModelEntry` deletions.
    std::unique_ptr<tsl::thread::ThreadPool> model_cleanup_thread_pool_;
    ModelMap models_ ABSL_GUARDED_BY(models_mutex_);
  };

  // All entries in `models` must be non-null.
  OrbaxCallbackGrpcServer(
      absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>> models,
      std::shared_ptr<xla::ifrt::Client> client,
      std::unique_ptr<tsl::thread::ThreadPool> execute_worker_thread_pool,
      std::unique_ptr<tsl::thread::ThreadPool> computation_thread_pool,
      std::unique_ptr<tsl::thread::ThreadPool> checkpoint_loader_thread_pool,
      std::unique_ptr<xla_serving::Allocator> host_allocator,
      OrbaxCallbackGrpcServerOptions options, std::string orbax_platform);

  // `client_` must be declared before the thread pools so that it is destroyed
  // after them. Weight loading (`LoadOrbaxCheckpointTask`) runs asynchronously
  // on `checkpoint_loader_thread_pool_` with a raw pointer to the client and
  // may still be in flight when the server is destroyed; the pool destructor
  // waits for it, so the client must still be alive at that point. The NanoRt
  // client may hold a pointer to `computation_thread_pool_` as its intra-op
  // pool; that is safe because it does not use the pool once all executions
  // have finished.
  std::shared_ptr<xla::ifrt::Client> client_;
  // Declared after `client_` and before `model_registry_` so interpreters stop
  // using `host_allocator_` before it is destroyed, and `host_allocator_` is
  // destroyed while `client_` is still alive.
  std::unique_ptr<xla_serving::Allocator> host_allocator_;
  std::unique_ptr<tsl::thread::ThreadPool> execute_worker_thread_pool_;
  std::unique_ptr<tsl::thread::ThreadPool> computation_thread_pool_;
  std::unique_ptr<tsl::thread::ThreadPool> checkpoint_loader_thread_pool_;
  OrbaxCallbackGrpcServerOptions options_;
  std::string orbax_platform_;
  // Declared last so `~OrbaxCallbackGrpcServer` destroys `model_registry_`
  // first (draining all deferred `ModelEntry` deletions on the cleanup thread)
  // before tearing down the worker pools, `host_allocator_`, and `client_`.
  ModelRegistry model_registry_;

  absl::Status ReloadConfigInternal(const ModelServerConfig& config);

  absl::StatusOr<std::shared_ptr<ModelEntry>> LoadModel(
      const ModelConfig& model_config, int64_t model_version);

  absl::Status Warmup(const ModelEntry& model_entry,
                      bool warmup_all_batch_sizes = false);

  absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>>
  RunPredictInternal(const ModelEntry& model_entry,
                     const xla_serving::serving::PredictRequest& request,
                     absl::string_view pipeline_name,
                     const xla_serving::RunOptions& run_options);
};

}  // namespace serving
}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_ORBAX_CALLBACK_GRPC_SERVER_H_
