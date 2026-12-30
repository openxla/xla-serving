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

#include "runtime/serving/gcp/server/orbax_callback_grpc_server.h"  // from @xla_serving

#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/cleanup/cleanup.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/container/flat_hash_set.h"  // from @abseil-cpp
#include "absl/flags/flag.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/memory/memory.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/time/clock.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "include/grpcpp/server_context.h"  // from @grpc
#include "include/grpcpp/support/server_callback.h"  // from @grpc
#include "include/grpcpp/support/status.h"  // from @grpc
#include "protos/grpc/host_buffer.pb.h"  // from @xla_serving
#include "protos/grpc/model.pb.h"  // from @xla_serving
#include "protos/grpc/prediction_log.pb.h"  // from @xla_serving
#include "protos/grpc/prediction_service.pb.h"  // from @xla_serving
#include "runtime/core/allocator.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/pjrt_host_allocator.h"  // from @xla_serving
#include "runtime/core/value.h"  // from @xla_serving
#include "runtime/interpreter/interpreter.h"  // from @xla_serving
#include "runtime/interpreter/run_options.h"  // from @xla_serving
#include "runtime/kernel/batching/warmup.h"  // from @xla_serving
#include "runtime/kernel/kernel_io_data_type.h"  // from @xla_serving
#include "google/protobuf/io/zero_copy_stream_impl_lite.h"
#include "google/protobuf/util/delimited_message_util.h"
#include "google/protobuf/util/message_differencer.h"
#include "xla/tsl/lib/monitoring/counter.h"  // from @xla
#include "xla/tsl/lib/monitoring/sampler.h"  // from @xla
#include "xla/tsl/platform/file_system.h"  // from @xla
#include "tsl/platform/cpu_info.h"  // from @tsl
#if ENABLE_TF == 1
#include "runtime/tensorflow/tf_compatible_interpreter_create_options.h"  // from @xla_serving
#include "runtime/tensorflow/utils/tf_to_host_buffer.h"  // from @xla_serving
#include "tensorflow/core/framework/tensor.h"  // from @org_tensorflow
#include "tensorflow/core/tfrt/runtime/runtime.h"  // from @org_tensorflow
#include "tensorflow/core/tfrt/runtime/work_queue_interface.h"  // from @org_tensorflow
#include "tensorflow/core/tfrt/saved_model/saved_model.h"  // from @org_tensorflow
#include "include/tfrt/host_context/concurrent_work_queue.h"  // from @tf_runtime
#else
#include "runtime/interpreter/interpreter_create_options.h"  // from @xla_serving
#endif
#include "protos/grpc/model_server_config.pb.h"  // from @xla_serving
#include "runtime/serving/gcp/server/flags.h"  // from @xla_serving
#include "runtime/serving/gcp/server/grpc_status_utils.h"  // from @xla_serving
#include "runtime/serving/gcp/server/ifrt_client_creator.h"  // from @xla_serving
#include "xla/pjrt/pjrt_api.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/tsl/concurrency/future.h"  // from @xla
#include "xla/tsl/platform/env.h"  // from @xla
#include "xla/tsl/platform/errors.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "tsl/profiler/lib/traceme.h"  // from @tsl
// clang-format off
#if defined(PLATFORM_CLOUD_TPU)
#include "xla/python/profiler_utils.h"  // from @xla
#endif
// clang-format on

namespace xla_serving {
namespace serving {

namespace {

static constexpr char kDefaultServingSignatureDefKey[] = "serving_default";
static constexpr char kWarmupRequestsRelativePath[] =
    "assets.extra/xla_serving_warmup_requests";

inline constexpr std::initializer_list<double> kRequestLatencyBuckets = {
    0,       0.1,     0.2,     0.3,     0.4,     0.5,     0.55,    0.61,
    0.67,    0.73,    0.81,    0.89,    0.97,    1.07,    1.18,    1.30,
    1.43,    1.57,    1.73,    1.90,    2.09,    2.30,    2.53,    2.78,
    3.06,    3.36,    3.70,    4.07,    4.48,    4.92,    5.42,    5.96,
    6.55,    7.21,    7.93,    8.72,    9.60,    10.56,   11.61,   12.77,
    14.05,   15.46,   17.0,    18.7,    20.57,   22.63,   24.89,   27.38,
    30.12,   33.13,   36.45,   40.09,   44.10,   48.51,   53.36,   58.70,
    64,      90,      120,     160,     200,     300,     500,     800,
    1100,    1500,    2000,    2500,    3000,    3500,    4000,    4500,
    5000,    5500,    6000,    6500,    7000,    7500,    8000,    8500,
    9000,    9500,    10000,   11000,   12000,   13000,   14000,   15000,
    16000,   17000,   18000,   19000,   20000,   25000,   30000,   35000,
    40000,   50000,   60000,   90000,   120000,  150000,  180000,  220000,
    260000,  320000,  380000,  450000,  540000,  640000,  760000,  900000,
    1100000, 1300000, 1550000, 1800000, 2160000, 2600000, 3100000, 3800000};

auto* const request_count_metric = tsl::monitoring::Counter<3>::New(
    "/xla_serving/external/request_count",
    "Counts requests broken down by model_name, rpc_method, and status.",
    "model_name", "rpc_method", "status");

auto* const request_latency_metric = tsl::monitoring::Sampler<3>::New(
    {"/xla_serving/external/request_latencies",
     "Request latencies for processed requests in milliseconds.", "model_name",
     "rpc_method", "status"},
    tsl::monitoring::Buckets::Explicit(kRequestLatencyBuckets));

auto* const reload_count_metric = tsl::monitoring::Counter<1>::New(
    "/xla_serving/external/model_reload_count",
    "Counts model config reload attempts broken down by status.", "status");

auto* const reload_latency_metric = tsl::monitoring::Sampler<1>::New(
    {"/xla_serving/external/model_reload_latencies",
     "Latencies for model config reload attempts in milliseconds.", "status"},
    tsl::monitoring::Buckets::Explicit(kRequestLatencyBuckets));

absl::Status ValidateModelServerConfig(const ModelServerConfig& config) {
  if (!config.has_model_config_list() ||
      config.model_config_list().configs().empty()) {
    return absl::InvalidArgumentError(
        "ModelServerConfig must contain a non-empty model_config_list.");
  }
  absl::flat_hash_set<absl::string_view> seen_names;
  for (const auto& model_config : config.model_config_list().configs()) {
    if (model_config.name().empty()) {
      return absl::InvalidArgumentError("ModelConfig name must not be empty.");
    }
    if (model_config.base_path().empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("ModelConfig base_path must not be empty for model '",
                       model_config.name(), "'."));
    }
    if (model_config.has_version() && model_config.version() < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("ModelConfig version must be non-negative for model '",
                       model_config.name(), "', got ", model_config.version(),
                       "."));
    }
    if (!seen_names.insert(model_config.name()).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate model name '", model_config.name(),
                       "' in ModelServerConfig."));
    }
  }
  return absl::OkStatus();
}

bool IsModelConfigUnchanged(const ModelConfig& current_config,
                            int64_t current_version,
                            const ModelConfig& incoming_config) {
  ModelConfig current_normalized = current_config;
  current_normalized.set_version(current_version);
  ModelConfig incoming_normalized = incoming_config;
  if (!incoming_normalized.has_version()) {
    incoming_normalized.set_version(current_version);
  }
  return google::protobuf::util::MessageDifferencer::Equals(current_normalized,
                                                  incoming_normalized);
}

#if ENABLE_TF == 1
tensorflow::tfrt_stub::SavedModel::Options GetSavedModelOptions(
    const OrbaxCallbackGrpcServerOptions& server_options) {
  static tensorflow::tfrt_stub::Runtime* default_runtime =
      tensorflow::tfrt_stub::Runtime::Create(
          tensorflow::tfrt_stub::WrapDefaultWorkQueue(
              tfrt::CreateMultiThreadedWorkQueue(8, 8)))
          .release();
  CHECK(default_runtime);
  tensorflow::tfrt_stub::SavedModel::Options options(default_runtime);
  options.enable_lazy_loading = server_options.enable_lazy_loading;
  options.lazy_loading_use_graph_executor =
      server_options.lazy_loading_use_graph_executor;
  options.graph_execution_options.enable_mlrt = server_options.enable_mlrt;
  options.graph_execution_options.compile_options.allow_xla_cpu =
      server_options.allow_xla_cpu;
  options.graph_execution_options.compile_options.hoist_invariant_ops =
      server_options.hoist_invariant_ops;
  options.graph_execution_options.compile_options.sink_in_invariant_ops =
      server_options.sink_in_invariant_ops;
  options.graph_execution_options.compile_options.cost_threshold =
      server_options.cost_threshold;
  return options;
}

#endif

absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>> PrepareInputs(
    const xla_serving::serving::PredictRequest& request,
    absl::string_view pipeline_name, xla_serving::Interpreter* interpreter,
    xla_serving::Allocator* host_allocator) {
  TF_ASSIGN_OR_RETURN(xla_serving::KernelIODataType input_data_type,
                      interpreter->GetModelInputDataType(pipeline_name));
  bool input_expects_tensor =
      (input_data_type == xla_serving::KernelIODataType::kTensor);

  absl::flat_hash_map<std::string, xla_serving::Value> input_with_names;
  if (input_expects_tensor) {
#if ENABLE_TF == 1
    input_with_names.reserve(request.inputs().size());
    for (const auto& [name, host_buffer_proto] : request.inputs()) {
      TF_ASSIGN_OR_RETURN(xla_serving::HostBuffer host_buffer,
                          xla_serving::HostBuffer::FromProto(host_buffer_proto));
      TF_ASSIGN_OR_RETURN(tensorflow::Tensor tensor, ToTFTensor(host_buffer));
      input_with_names[name] = xla_serving::Value(std::move(tensor));
    }
    return input_with_names;
#else
    return absl::UnimplementedError(
        "TensorFlow tensor inputs require building the server with "
        "--define=ENABLE_TF=1.");
#endif
  }

  input_with_names.reserve(request.inputs().size());
  for (const auto& [name, host_buffer_proto] : request.inputs()) {
    TF_ASSIGN_OR_RETURN(
        xla_serving::HostBuffer host_buffer,
        xla_serving::HostBuffer::FromProto(host_buffer_proto, host_allocator));
    input_with_names[name] = xla_serving::Value(std::move(host_buffer));
  }
  return input_with_names;
}

absl::Status ConvertOutputsToResponse(
    absl::flat_hash_map<std::string, xla_serving::Value> output_with_names,
    bool output_is_tensor, absl::string_view pipeline_name,
    absl::string_view model_name, xla_serving::serving::PredictResponse* response) {
  tsl::profiler::TraceMe traceme_serialization("ConvertOutputs");
  if (output_is_tensor) {
#if ENABLE_TF == 1
    for (auto& [name, value] : output_with_names) {
      TF_ASSIGN_OR_RETURN(xla_serving::HostBuffer host_buffer,
                          ToHostBuffer(value.Get<tensorflow::Tensor>()));
      (*response->mutable_outputs())[name] =
          HostBuffer::ToHostBufferProto(host_buffer);
    }
#else
    return absl::UnimplementedError(
        "TensorFlow tensor outputs require building the server with "
        "--define=ENABLE_TF=1.");
#endif
  } else {
    for (const auto& [name, value] : output_with_names) {
      (*response->mutable_outputs())[name] =
          HostBuffer::ToHostBufferProto(value.Get<xla_serving::HostBuffer>());
    }
  }

  response->mutable_model_spec()->set_name(std::string(model_name));
  response->mutable_model_spec()->set_signature_name(
      std::string(pipeline_name));
  return absl::OkStatus();
}

std::string ToPjrtPlatform(absl::string_view orbax_platform) {
  if (orbax_platform == "cuda" || orbax_platform == "rocm") {
    return "gpu";
  }
  return std::string(orbax_platform);
}

}  // namespace

OrbaxCallbackGrpcServer::ModelEntry::ModelEntry(
    ModelConfig requested_config, int64_t serving_version,
    std::unique_ptr<xla_serving::Interpreter> interpreter)
    : requested_config_(std::move(requested_config)),
      serving_version_(serving_version),
      interpreter_(std::move(interpreter)) {
  CHECK(interpreter_ != nullptr);
}

OrbaxCallbackGrpcServer::ModelRegistry::ModelRegistry(
    absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>>
        initial_models)
    : model_cleanup_thread_pool_(std::make_unique<tsl::thread::ThreadPool>(
          tsl::Env::Default(), tsl::ThreadOptions(),
          "OrbaxModelCleanupThreadPool", /*num_threads=*/1)) {
  absl::MutexLock lock(models_mutex_);
  models_.reserve(initial_models.size());
  for (auto& [name, entry] : initial_models) {
    CHECK(entry != nullptr);
    CHECK_EQ(name, entry->name());
    models_[name] = MakeModelEntry(std::move(entry));
  }
}

absl_nullable std::shared_ptr<OrbaxCallbackGrpcServer::ModelEntry>
OrbaxCallbackGrpcServer::ModelRegistry::Lookup(
    absl::string_view requested_name) {
  absl::MutexLock lock(models_mutex_);
  if (requested_name.empty()) {
    return models_.size() == 1 ? models_.begin()->second : nullptr;
  }
  auto it = models_.find(requested_name);
  return it != models_.end() ? it->second : nullptr;
}

absl_nonnull std::shared_ptr<OrbaxCallbackGrpcServer::ModelEntry>
OrbaxCallbackGrpcServer::ModelRegistry::MakeModelEntry(
    absl_nonnull std::unique_ptr<ModelEntry> entry) {
  CHECK(entry != nullptr);
  tsl::thread::ThreadPool* cleanup_pool = model_cleanup_thread_pool_.get();
  // Defer deletion onto `model_cleanup_thread_pool_` so the last in-flight
  // `Predict` callback never destroys `Interpreter` / `BatchRunnerOp` inline
  // on a `SharedBatchScheduler` batch thread (which would self-deadlock in
  // `Queue::CloseAndWaitUntilEmpty`).
  return std::shared_ptr<ModelEntry>(
      entry.release(), [cleanup_pool](ModelEntry* ptr) {
        cleanup_pool->Schedule([ptr]() { delete ptr; });
      });
}

absl::flat_hash_map<std::string,
                    OrbaxCallbackGrpcServer::ModelRegistry::SnapshotEntry>
OrbaxCallbackGrpcServer::ModelRegistry::Snapshot() {
  absl::flat_hash_map<std::string, SnapshotEntry> snapshots;
  absl::MutexLock lock(models_mutex_);
  snapshots.reserve(models_.size());
  for (const auto& [name, entry] : models_) {
    snapshots[name] = {entry->requested_config(), entry->serving_version()};
  }
  return snapshots;
}

void OrbaxCallbackGrpcServer::ModelRegistry::Swap(
    absl_nonnull std::shared_ptr<ModelEntry> entry) {
  CHECK(entry != nullptr);
  std::string name = entry->name();
  std::shared_ptr<ModelEntry> old_entry;
  {
    absl::MutexLock lock(models_mutex_);
    old_entry = std::exchange(models_[std::move(name)], std::move(entry));
  }
}

void OrbaxCallbackGrpcServer::ModelRegistry::EraseExcept(
    const absl::flat_hash_set<absl::string_view>& desired_names) {
  std::vector<std::shared_ptr<ModelEntry>> removed;
  {
    absl::MutexLock lock(models_mutex_);
    for (auto it = models_.begin(); it != models_.end();) {
      if (!desired_names.contains(it->first)) {
        removed.push_back(std::move(it->second));
        models_.erase(it++);
      } else {
        ++it;
      }
    }
  }
}

OrbaxCallbackGrpcServer::OrbaxCallbackGrpcServer(
    absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>> models,
    std::shared_ptr<xla::ifrt::Client> client,
    std::unique_ptr<tsl::thread::ThreadPool> execute_worker_thread_pool,
    std::unique_ptr<tsl::thread::ThreadPool> computation_thread_pool,
    std::unique_ptr<tsl::thread::ThreadPool> checkpoint_loader_thread_pool,
    std::unique_ptr<xla_serving::Allocator> host_allocator,
    OrbaxCallbackGrpcServerOptions options, std::string orbax_platform)
    : client_(std::move(client)),
      host_allocator_(std::move(host_allocator)),
      execute_worker_thread_pool_(std::move(execute_worker_thread_pool)),
      computation_thread_pool_(std::move(computation_thread_pool)),
      checkpoint_loader_thread_pool_(std::move(checkpoint_loader_thread_pool)),
      options_(std::move(options)),
      orbax_platform_(std::move(orbax_platform)),
      model_registry_(std::move(models)) {}

std::unique_ptr<OrbaxCallbackGrpcServer>
OrbaxCallbackGrpcServer::CreateForTesting(
    absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>> models) {
  return absl::WrapUnique(new OrbaxCallbackGrpcServer(
      std::move(models), /*client=*/nullptr,
      /*execute_worker_thread_pool=*/nullptr,
      /*computation_thread_pool=*/nullptr,
      /*checkpoint_loader_thread_pool=*/nullptr, /*host_allocator=*/nullptr,
      OrbaxCallbackGrpcServerOptions(), /*orbax_platform=*/""));
}

absl::StatusOr<std::shared_ptr<OrbaxCallbackGrpcServer::ModelEntry>>
OrbaxCallbackGrpcServer::LoadModel(const ModelConfig& model_config,
                                   int64_t model_version) {
  CHECK(client_ != nullptr);
  CHECK(!orbax_platform_.empty());

#if ENABLE_TF == 1
  auto create_options =
      std::make_unique<xla_serving::TfCompatibleInterpreterCreateOptions>();
  create_options->tfrt_options.saved_model_options =
      GetSavedModelOptions(options_);
#else
  auto create_options = std::make_unique<xla_serving::InterpreterCreateOptions>();
#endif
  create_options->checkpoint_loader_thread_pool =
      checkpoint_loader_thread_pool_.get();
  create_options->model_name = model_config.name();
  create_options->model_version = model_version;
  create_options->model_path = model_config.base_path();
  create_options->execute_worker_thread_pool =
      execute_worker_thread_pool_.get();
  create_options->ifrt_client = client_;
  create_options->computation_thread_pool = computation_thread_pool_.get();
  create_options->platform_name = orbax_platform_;
  create_options->target_topology_label = options_.target_topology_label;
  if (host_allocator_ != nullptr) {
    create_options->allocator = host_allocator_.get();
    create_options->use_allocator_for_d2h_dest =
        (ToPjrtPlatform(orbax_platform_) == "gpu" &&
         options_.gpu_use_pjrt_host_allocator);
  }

  std::unique_ptr<xla_serving::Interpreter> interpreter;
  TF_ASSIGN_OR_RETURN(interpreter,
                      xla_serving::Interpreter::Create(std::move(create_options)));

  auto entry = std::make_unique<ModelEntry>(model_config, model_version,
                                            std::move(interpreter));
  return model_registry_.MakeModelEntry(std::move(entry));
}

absl::StatusOr<std::unique_ptr<OrbaxCallbackGrpcServer>>
OrbaxCallbackGrpcServer::Create(const ModelServerConfig& config,
                                const OrbaxCallbackGrpcServerOptions& options) {
  TF_RETURN_IF_ERROR(ValidateModelServerConfig(config));

  std::string orbax_platform = absl::GetFlag(FLAGS_orbax_grpc_server_platform);
  LOG(INFO) << "Creating Orbax Server for Orbax platform: " << orbax_platform;
  std::string pjrt_platform = ToPjrtPlatform(orbax_platform);

  LOG(INFO) << "Checking PJRT plugin initialization for PJRT platform: '"
            << pjrt_platform << "'";
  TF_ASSIGN_OR_RETURN(bool is_pjrt_plugin_initialized,
                      pjrt::IsPjrtPluginInitialized(pjrt_platform));
  if (!is_pjrt_plugin_initialized) {
    LOG(INFO) << absl::StrCat("PJRT plugin not initialized for PJRT platform '",
                              pjrt_platform, "'. Initializing.");
    TF_RETURN_IF_ERROR(pjrt::InitializePjrtPlugin(pjrt_platform));
  }
  LOG(INFO) << "PJRT plugin initialized for PJRT platform: '" << pjrt_platform
            << "'. Getting client.";
  #if defined(PLATFORM_CLOUD_TPU)
    // Registers libtpu's tracer, so that XProf captures from --xprof_port
    // include TPU events. The internal build gets its tracers elsewhere.
    // Each call adds a tracer to a process-wide registry, so register once.
    TF_ASSIGN_OR_RETURN(const PJRT_Api* pjrt_api,
                        pjrt::PjrtApi(pjrt_platform));
    [[maybe_unused]] static bool profiler_registered = [pjrt_api] {
      xla::RegisterProfiler(pjrt_api);
      return true;
    }();
  #endif

  // `client` is declared before the thread pools so that, like the class
  // members, the pools are destroyed (and drained) before the client. The pools
  // are created before the client is assigned because the NanoRt client may use
  // `computation_thread_pool` as its intra-op pool.
  std::shared_ptr<xla::ifrt::Client> client;
  int thread_pool_num_threads = options.thread_pool_num_threads > 0
                                    ? options.thread_pool_num_threads
                                    : tsl::port::MaxParallelism();
  auto execute_worker_thread_pool = std::make_unique<tsl::thread::ThreadPool>(
      tsl::Env::Default(), tsl::ThreadOptions(), "OrbaxExecutionThreadPool",
      thread_pool_num_threads);
  auto computation_thread_pool = std::make_unique<tsl::thread::ThreadPool>(
      tsl::Env::Default(), tsl::ThreadOptions(), "OrbaxComputationThreadPool",
      thread_pool_num_threads);
  auto checkpoint_loader_thread_pool =
      std::make_unique<tsl::thread::ThreadPool>(
          tsl::Env::Default(), tsl::ThreadOptions(),
          "OrbaxCheckpointLoaderThreadPool", kThreadPoolNumThreads);

  IfrtClientOptions ifrt_client_options;
  ifrt_client_options.cpu.use_nanort = options.use_nanort_cpu_client;
  if (options.use_nanort_cpu_client &&
      options.nanort_share_computation_thread_pool) {
    LOG(INFO) << "NanoRt IFRT client will use the computation thread pool as "
                 "the intra-op thread pool.";
    ifrt_client_options.cpu.nanort_intra_op_threadpool =
        computation_thread_pool->AsEigenThreadPool();
  }
  ifrt_client_options.tpu.use_premapped_buffer =
      options.tpu_use_premapped_buffer;
  ifrt_client_options.tpu.premapped_buffer_size =
      options.tpu_premapped_buffer_size;
  ifrt_client_options.tpu.num_premapped_partitions_per_device =
      options.tpu_num_premapped_partitions_per_device;
  TF_ASSIGN_OR_RETURN(client,
                      GetIfrtClient(pjrt_platform, ifrt_client_options));
  // `cuda` and `rocm` share the `gpu` PJRT platform, so only the client knows.
  if (pjrt_platform == "gpu" && client->platform_name() != orbax_platform) {
    return absl::InvalidArgumentError(absl::StrCat(
        "--orbax_grpc_server_platform=", orbax_platform,
        " but this binary was built for '", client->platform_name(), "'."));
  }
  LOG(INFO) << "Orbax Server initialized for Orbax platform: " << orbax_platform
            << " (Device count: " << client->device_count() << ")";

  std::unique_ptr<xla_serving::Allocator> host_allocator;
  if (pjrt_platform == "gpu" && options.gpu_use_pjrt_host_allocator) {
    TF_ASSIGN_OR_RETURN(host_allocator,
                        xla_serving::PjRtHostAllocator::Create(client.get()));
  } else if (pjrt_platform == "tpu" && options.tpu_use_premapped_buffer) {
    absl::StatusOr<std::unique_ptr<xla_serving::PjRtHostAllocator>> host_allocator_or =
        xla_serving::PjRtHostAllocator::Create(client.get());
    if (host_allocator_or.ok()) {
      host_allocator = std::move(*host_allocator_or);
    } else if (absl::IsFailedPrecondition(host_allocator_or.status())) {
      LOG(WARNING) << "TPU PjRtClient does not expose a HostMemoryAllocator; "
                      "falling back to DefaultAllocator: "
                   << host_allocator_or.status();
    } else {
      return host_allocator_or.status();
    }
  }

  auto server = absl::WrapUnique(new OrbaxCallbackGrpcServer(
      absl::flat_hash_map<std::string, std::unique_ptr<ModelEntry>>(),
      std::move(client), std::move(execute_worker_thread_pool),
      std::move(computation_thread_pool),
      std::move(checkpoint_loader_thread_pool), std::move(host_allocator),
      options, std::move(orbax_platform)));

  ModelMap initial_models;
  initial_models.reserve(config.model_config_list().configs_size());
  for (const auto& model_config : config.model_config_list().configs()) {
    int64_t model_version =
        model_config.has_version() ? model_config.version() : 0;
    // TODO: Support loading and warming up models concurrently.
    TF_ASSIGN_OR_RETURN(std::shared_ptr<ModelEntry> entry,
                        server->LoadModel(model_config, model_version));
    initial_models[model_config.name()] = std::move(entry);
  }

  if (options.warmup_server) {
    for (const auto& model_config : config.model_config_list().configs()) {
      auto it = initial_models.find(model_config.name());
      if (it != initial_models.end()) {
        TF_RETURN_IF_ERROR(
            server->Warmup(*it->second, options.warmup_all_batch_sizes));
      }
    }
  }

  {
    absl::MutexLock reload_lock(server->model_registry_.reload_mutex());
    for (auto& [name, entry] : initial_models) {
      server->model_registry_.Swap(std::move(entry));
    }
  }
  return server;
}

absl::Status OrbaxCallbackGrpcServer::ReloadConfig(
    const ModelServerConfig& config) {
  absl::Time start_time = absl::Now();
  absl::Status status = ReloadConfigInternal(config);
  double latency_ms = absl::ToDoubleMilliseconds(absl::Now() - start_time);
  std::string status_str = absl::StatusCodeToString(status.code());
  reload_count_metric->GetCell(status_str)->IncrementBy(1);
  reload_latency_metric->GetCell(status_str)->Add(latency_ms);
  return status;
}

absl::Status OrbaxCallbackGrpcServer::ReloadConfigInternal(
    const ModelServerConfig& config) {
  TF_RETURN_IF_ERROR(ValidateModelServerConfig(config));
  absl::MutexLock reload_lock(model_registry_.reload_mutex());

  absl::flat_hash_map<std::string, ModelRegistry::SnapshotEntry>
      current_snapshots = model_registry_.Snapshot();

  // Validate version update constraints and build the Pass 1 load plan up front
  // before mutating any model in `model_registry_`.
  struct LoadPlan {
    const ModelConfig* config = nullptr;
    int64_t target_version = 0;
  };
  std::vector<LoadPlan> models_to_load;
  absl::flat_hash_set<absl::string_view> desired_names;
  desired_names.reserve(config.model_config_list().configs_size());
  for (const auto& model_config : config.model_config_list().configs()) {
    desired_names.insert(model_config.name());
    auto it = current_snapshots.find(model_config.name());
    if (it == current_snapshots.end()) {
      int64_t target_version =
          model_config.has_version() ? model_config.version() : 0;
      models_to_load.push_back({&model_config, target_version});
      continue;
    }
    if (IsModelConfigUnchanged(it->second.requested_config,
                               it->second.serving_version, model_config)) {
      continue;
    }
    if (model_config.has_version() &&
        model_config.version() == it->second.serving_version) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Updating config for model '", model_config.name(),
          "' requires a new version distinct from the currently serving "
          "version (",
          it->second.serving_version, ")."));
    }
    if (!model_config.has_version() &&
        it->second.serving_version == std::numeric_limits<int64_t>::max()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Cannot auto-increment version for model '", model_config.name(),
          "' beyond max int64; specify an explicit version."));
    }
    int64_t target_version = model_config.has_version()
                                 ? model_config.version()
                                 : it->second.serving_version + 1;
    models_to_load.push_back({&model_config, target_version});
  }

  // Pass 1: Load, optionally warm up, and swap each added or updated model
  // immediately so retired entries can drain and free accelerator memory
  // asynchronously before subsequent models load.
  for (const LoadPlan& plan : models_to_load) {
    const ModelConfig& model_config = *plan.config;
    LOG(INFO) << "Loading model '" << model_config.name() << "' (version "
              << plan.target_version << ") from " << model_config.base_path();
    TF_ASSIGN_OR_RETURN(std::shared_ptr<ModelEntry> entry,
                        LoadModel(model_config, plan.target_version));
    if (options_.warmup_server) {
      TF_RETURN_IF_ERROR(Warmup(*entry, options_.warmup_all_batch_sizes));
    }

    model_registry_.Swap(std::move(entry));
  }

  // Pass 2: Erase removed models only after Pass 1 succeeds so the server is
  // never briefly empty on a sole-model rename.
  bool has_removals = false;
  for (const auto& [name, _] : current_snapshots) {
    if (!desired_names.contains(name)) {
      has_removals = true;
      break;
    }
  }
  if (has_removals) {
    model_registry_.EraseExcept(desired_names);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<OrbaxCallbackGrpcServer>>
OrbaxCallbackGrpcServer::Create(absl::string_view model_name,
                                absl::string_view model_path,
                                const OrbaxCallbackGrpcServerOptions& options) {
  ModelServerConfig config;
  auto* model_config = config.mutable_model_config_list()->add_configs();
  model_config->set_name(std::string(model_name));
  model_config->set_base_path(std::string(model_path));
  return Create(config, options);
}

grpc::ServerUnaryReactor* OrbaxCallbackGrpcServer::Predict(
    grpc::CallbackServerContext* context,
    const xla_serving::serving::PredictRequest* request,
    xla_serving::serving::PredictResponse* response) {
  VLOG(4) << "Received PredictRequest: " << request->DebugString();
  grpc::ServerUnaryReactor* reactor = context->DefaultReactor();

  absl::Time start_time = absl::Now();

  std::shared_ptr<ModelEntry> model_entry =
      model_registry_.Lookup(request->model_spec().name());

  if (model_entry == nullptr && request->model_spec().name().empty()) {
    absl::Status status = absl::InvalidArgumentError(
        "Model name not specified in request, and server has multiple "
        "models loaded.");
    double latency_ms = absl::ToDoubleMilliseconds(absl::Now() - start_time);
    std::string status_str = absl::StatusCodeToString(status.code());
    request_count_metric->GetCell("", "Predict", status_str)->IncrementBy(1);
    request_latency_metric->GetCell("", "Predict", status_str)
        ->Add(latency_ms);
    reactor->Finish(ToGrpcStatus(status));
    return reactor;
  }

  std::string model_name(model_entry != nullptr ? model_entry->name()
                                                : request->model_spec().name());

  auto record_metrics = [start_time, model_name](const absl::Status& status) {
    double latency_ms = absl::ToDoubleMilliseconds(absl::Now() - start_time);
    std::string status_str = absl::StatusCodeToString(status.code());
    request_count_metric->GetCell(model_name, "Predict", status_str)
        ->IncrementBy(1);
    request_latency_metric->GetCell(model_name, "Predict", status_str)
        ->Add(latency_ms);
  };

  auto finish_sync = [&](const absl::Status& status,
                         std::shared_ptr<ModelEntry>& entry) {
    record_metrics(status);
    entry.reset();
    reactor->Finish(ToGrpcStatus(status));
    return reactor;
  };

  if (model_entry == nullptr) {
    return finish_sync(
        absl::NotFoundError(absl::StrCat("Model not found: '", model_name,
                                         "'")),
        model_entry);
  }

  absl::string_view pipeline_name =
      request->model_spec().signature_name().empty()
          ? absl::string_view(kDefaultServingSignatureDefKey)
          : absl::string_view(request->model_spec().signature_name());
  VLOG(1) << "Using pipeline name: '" << pipeline_name << "'";

  absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>>
      input_with_names = PrepareInputs(
          *request, pipeline_name, &model_entry->interpreter(),
          host_allocator_.get());
  if (!input_with_names.ok()) {
    return finish_sync(input_with_names.status(), model_entry);
  }

  absl::StatusOr<xla_serving::KernelIODataType> output_data_type =
      model_entry->interpreter().GetModelOutputDataType(pipeline_name);
  if (!output_data_type.ok()) {
    return finish_sync(output_data_type.status(), model_entry);
  }
  bool output_is_tensor = (*output_data_type == xla_serving::KernelIODataType::kTensor);
#if ENABLE_TF == 1
  // Tensor outputs are converted via ToHostBuffer after execution.
#else
  if (output_is_tensor) {
    return finish_sync(
        absl::UnimplementedError(
            "TensorFlow tensor outputs require building the server with "
            "--define=ENABLE_TF=1."),
        model_entry);
  }
#endif

  xla_serving::RunOptions run_options;
  if (context->deadline() != std::chrono::system_clock::time_point::max()) {
    run_options.deadline = absl::FromChrono(context->deadline());
  }

  tsl::Future<absl::flat_hash_map<std::string, xla_serving::Value>> future =
      model_entry->interpreter().RunAsyncWithMapReturn(
          pipeline_name, /*positional_inputs=*/{}, std::move(*input_with_names),
          run_options);

  // Capture `model_entry` by value so the underlying Interpreter stays alive
  // until async execution completes. Release `model_entry` before
  // `reactor->Finish` so any deferred deletion is scheduled onto
  // `model_cleanup_thread_pool_` before server shutdown unblocks
  // `grpc::Server::Wait()`.
  future.OnReady(
      [model_entry = std::move(model_entry), reactor, response, record_metrics,
       output_is_tensor, model_name,
       pipeline_name = std::string(pipeline_name)](
          absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>>
              output_with_names) mutable {
        absl::Status final_status;
        if (!output_with_names.ok()) {
          final_status = output_with_names.status();
        } else {
          final_status = ConvertOutputsToResponse(
              std::move(*output_with_names), output_is_tensor, pipeline_name,
              model_name, response);
        }
        record_metrics(final_status);
        model_entry.reset();
        reactor->Finish(ToGrpcStatus(final_status));
      });

  return reactor;
}

absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>>
OrbaxCallbackGrpcServer::RunPredictInternal(
    const ModelEntry& model_entry, const xla_serving::serving::PredictRequest& request,
    absl::string_view pipeline_name, const xla_serving::RunOptions& run_options) {
  TF_ASSIGN_OR_RETURN(
      auto input_with_names,
      PrepareInputs(request, pipeline_name, &model_entry.interpreter(),
                    host_allocator_.get()));

  return model_entry.interpreter().RunWithMapReturn(
      pipeline_name, /*positional_inputs=*/{}, input_with_names, run_options);
}

absl::Status OrbaxCallbackGrpcServer::Warmup(const ModelEntry& model_entry,
                                             bool warmup_all_batch_sizes) {
  std::string warmup_path =
      absl::StrCat(model_entry.base_path(), "/", kWarmupRequestsRelativePath);
  tsl::Env* env = tsl::Env::Default();
  TF_RETURN_IF_ERROR(env->FileExists(warmup_path));

  LOG(INFO) << "Running warmup for model '" << model_entry.name() << "' from "
            << warmup_path;

  auto per_model_data =
      std::make_unique<xla_serving::WarmupStateRegistry::PerModelData>(
          xla_serving::WarmupStateRegistry::PerModelData{
              .warmup_all_batch_sizes = warmup_all_batch_sizes});
  TF_ASSIGN_OR_RETURN(
      xla_serving::WarmupStateRegistry::Handle warmup_handle,
      xla_serving::GetGlobalWarmupStateRegistry().Register(
          {model_entry.name(), model_entry.serving_version()},
          std::move(per_model_data)));

  std::unique_ptr<tsl::RandomAccessFile> file;
  TF_RETURN_IF_ERROR(env->NewRandomAccessFile(warmup_path, &file));
  uint64_t file_size;
  TF_RETURN_IF_ERROR(env->GetFileSize(warmup_path, &file_size));
  std::string file_content;
  file_content.resize(file_size);

  absl::string_view result;
  TF_RETURN_IF_ERROR(
      file->Read(0, result, absl::MakeSpan(&file_content[0], file_size)));
  if (result.size() < file_size) {
    return absl::DataLossError("Truncated read of warmup file");
  }

  google::protobuf::io::ArrayInputStream array_input(result.data(), result.size());

  xla_serving::RunOptions run_options;  // Default options, no deadline.
  bool clean_eof = false;
  xla_serving::serving::PredictionLog prediction_log;
  // TODO: Evaluate if parallelizing the warmup can speed up
  // server startup.
  while (google::protobuf::util::ParseDelimitedFromZeroCopyStream(
      &prediction_log, &array_input, &clean_eof)) {
    if (!prediction_log.has_predict_log()) {
      LOG(WARNING) << "PredictionLog does not have predict_log, skipping.";
      continue;
    }
    const xla_serving::serving::PredictRequest& request =
        prediction_log.predict_log().request();
    absl::string_view pipeline_name =
        request.model_spec().signature_name().empty()
            ? absl::string_view(kDefaultServingSignatureDefKey)
            : absl::string_view(request.model_spec().signature_name());
    absl::StatusOr<absl::flat_hash_map<std::string, xla_serving::Value>> warmup_status =
        RunPredictInternal(model_entry, request, pipeline_name, run_options);
    if (!warmup_status.ok()) {
      LOG(ERROR) << "Warmup failed for model '" << model_entry.name()
                 << "' pipeline '" << pipeline_name
                 << "': " << warmup_status.status();
      return warmup_status.status();
    }
    prediction_log.Clear();
  }

  if (!clean_eof) {
    return absl::DataLossError(
        "Failed to parse warmup file (truncated or corrupt)");
  }

  LOG(INFO) << "Warmup completed successfully for model '" << model_entry.name()
            << "'.";
  return absl::OkStatus();
}

grpc::ServerUnaryReactor* OrbaxCallbackGrpcServer::GetModelMetadata(
    grpc::CallbackServerContext* context,
    const xla_serving::serving::GetModelMetadataRequest* request,
    xla_serving::serving::GetModelMetadataResponse* response) {
  VLOG(4) << "Received GetModelMetadataRequest: " << request->DebugString();
  grpc::ServerUnaryReactor* reactor = context->DefaultReactor();

  absl::Time start_time = absl::Now();
  absl::Status status = absl::OkStatus();

  std::shared_ptr<ModelEntry> model_entry =
      model_registry_.Lookup(request->model_spec().name());
  std::string target_model_name(
      model_entry != nullptr ? model_entry->name()
                             : request->model_spec().name());

  auto record_metrics_on_exit = absl::MakeCleanup([&]() {
    double latency_ms = absl::ToDoubleMilliseconds(absl::Now() - start_time);
    std::string status_str = absl::StatusCodeToString(status.code());
    request_count_metric
        ->GetCell(target_model_name, "GetModelMetadata", status_str)
        ->IncrementBy(1);
    request_latency_metric
        ->GetCell(target_model_name, "GetModelMetadata", status_str)
        ->Add(latency_ms);
  });

  if (model_entry == nullptr) {
    status = absl::NotFoundError(
        absl::StrCat("Model not found or model name mismatch: [",
                     request->model_spec().name(), "]"));
    reactor->Finish(ToGrpcStatus(status));
    return reactor;
  }

  absl::string_view signature_name =
      request->model_spec().signature_name().empty()
          ? absl::string_view(kDefaultServingSignatureDefKey)
          : absl::string_view(request->model_spec().signature_name());

  auto pipeline_or =
      model_entry->interpreter().GetPipelineProto(signature_name);
  model_entry.reset();
  if (!pipeline_or.ok()) {
    status = pipeline_or.status();
    reactor->Finish(ToGrpcStatus(pipeline_or.status()));
    return reactor;
  }
  const auto& pipeline = pipeline_or.value();

  response->mutable_model_spec()->CopyFrom(request->model_spec());
  if (response->model_spec().name().empty()) {
    response->mutable_model_spec()->set_name(target_model_name);
  }

  for (const auto& field : request->metadata_field()) {
    if (field == "signature_def") {
      xla_serving::serving::SignatureDefMap signature_def_map;
      auto& sig_def =
          (*signature_def_map
                .mutable_signature_def())[std::string(signature_name)];
      *sig_def.mutable_signature() = pipeline.signature();
      if (pipeline.has_named_signature()) {
        *sig_def.mutable_named_signature() = pipeline.named_signature();
      }

      google::protobuf::Any any;
      any.PackFrom(signature_def_map);
      (*response->mutable_metadata())["signature_def"] = any;
    }
  }

  reactor->Finish(grpc::Status::OK);
  return reactor;
}

}  // namespace serving
}  // namespace xla_serving
