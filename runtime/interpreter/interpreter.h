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

#ifndef XLA_SERVING_RUNTIME_INTERPRETER_INTERPRETER_H_
#define XLA_SERVING_RUNTIME_INTERPRETER_INTERPRETER_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/call_once.h"  // from @abseil-cpp
#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/base/thread_annotations.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "protos/manifest.pb.h"  // from @xla_serving
#include "protos/orchestration.pb.h"  // from @xla_serving
#include "runtime/core/flat_signature.h"  // from @xla_serving
#include "runtime/core/h2d_transfer_executor.h"  // from @xla_serving
#include "runtime/core/ifrt_loaded_variable_registry.h"  // from @xla_serving
#include "runtime/core/stablehlo.h"  // from @xla_serving
#include "runtime/core/value.h"  // from @xla_serving
#include "runtime/data_loader/data_loader.h"  // from @xla_serving
#include "runtime/interpreter/interpreter_create_options.h"  // from @xla_serving
#include "runtime/interpreter/manifest_utils.h"  // from @xla_serving
#include "runtime/interpreter/optional_function_handler_factory.h"  // from @xla_serving
#include "runtime/interpreter/run_options.h"  // from @xla_serving
#include "runtime/kernel/kernel.h"  // from @xla_serving
#include "runtime/kernel/kernel_io_data_type.h"  // from @xla_serving
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/executable.h"  // from @xla
#include "xla/tsl/concurrency/future.h"  // from @xla
#include "xla/tsl/lib/monitoring/counter.h"  // from @xla
#include "xla/tsl/platform/file_system.h"  // from @xla

namespace xla_serving {

using KernelGraph = std::vector<std::unique_ptr<Kernel>>;

class InterpreterPeer;

// The entry point to run the Orbax model.
class Interpreter {
 public:
  // Loads the model from the given `model_path` and creates an interpreter.
  //
  // Args:
  //   create_options: The options to create the model.
  static absl::StatusOr<std::unique_ptr<Interpreter>> Create(
      std::unique_ptr<InterpreterCreateOptions> create_options);

  virtual ~Interpreter() = default;

  // Returns the names of the pipelines in the model.
  virtual std::vector<std::string> GetPipelineNames() const;

  // Returns the signature of the given pipeline, or an error if the pipeline
  // name is invalid.
  // Note: each flat signature returned by this method either contains names for
  // all tensors (when `named_signature` is available) or does not contain
  // names for any tensors (when `named_signature` is not available).
  virtual absl::StatusOr<FunctionFlatSignature> GetPipelineSignature(
      absl::string_view pipeline_name) const;

  // Returns the pipeline proto for the given pipeline name.
  virtual absl::StatusOr<xla_saved_model_orchestration::Pipeline>
  GetPipelineProto(absl::string_view pipeline_name) const;

  // Runs a pipeline in the model with the given inputs. `pipeline_name` is the
  // name of the pipeline to run. `positional_inputs` is a list of positional
  // inputs. `keyword_inputs` is a map of keyword inputs. They will be merged
  // together and passed to the model. `keyword_inputs` can only be used for
  // input arguments that have names available.
  //
  // The returned `Value`s are ordered based on the tree flattening order of the
  // model's output signature. For example, if the model's output signature is a
  // tuple of tensors, the returned `Value`s follow the same order as the tuple.
  // If the model's output signature is a dict of tensors, the returned `Value`s
  // are ordered by the keys of the dict.
  //
  // This method runs in the caller's thread instead of the internal worker
  // pool. This is primarily for (advanced) users who manages their own
  // threadpool and want to run the model in the same thread as the caller.
  virtual absl::StatusOr<std::vector<Value>> Run(
      absl::string_view pipeline_name,
      absl::Span<const Value> positional_inputs,
      const absl::flat_hash_map<std::string, Value>& keyword_inputs = {},
      RunOptions run_options = RunOptions());

  // Same as `Run`, but returns a map of output values. Unlike `Run`, this
  // version can only be used when the model's output names are available.
  virtual absl::StatusOr<absl::flat_hash_map<std::string, Value>>
  RunWithMapReturn(
      absl::string_view pipeline_name,
      absl::Span<const Value> positional_inputs,
      const absl::flat_hash_map<std::string, Value>& keyword_inputs,
      RunOptions run_options = RunOptions());

  // Runs a pipeline in the model asynchronously in the internal worker pool.
  // See `Run` for the definition of `pipeline_name`, `positional_inputs`, and
  // `keyword_inputs`. A user may choose to use this API if they needs to
  // support extremely high QPS and cannot afford to have a large number of
  // outstanding threads running the model synchronously. The input values are
  // assumed to be either reference counted or simply copyable such that copy of
  // `Value` can keep the input values alive.
  virtual tsl::Future<std::vector<Value>> RunAsync(
      absl::string_view pipeline_name,
      absl::Span<const Value> positional_inputs,
      const absl::flat_hash_map<std::string, Value>& keyword_inputs = {},
      RunOptions run_options = RunOptions());

  // Same as `RunAsync`, but returns a map of output values. Unlike `RunAsync`,
  // this version can only be used when the model's output names are available.
  virtual tsl::Future<absl::flat_hash_map<std::string, Value>>
  RunAsyncWithMapReturn(
      absl::string_view pipeline_name,
      absl::Span<const Value> positional_inputs,
      const absl::flat_hash_map<std::string, Value>& keyword_inputs,
      RunOptions run_options = RunOptions());

  // Runs `RunWithMapReturn` as a single task on the internal worker pool and
  // returns a future of its result. See `Run` for the definition of the
  // arguments.
  //
  // Unlike `RunAsyncWithMapReturn`, which schedules each kernel of the
  // pipeline as its own worker task, this runs the whole pipeline
  // synchronously within one task, as `Run` does on the caller's thread. That
  // avoids a thread hop per kernel, and supports every pipeline that
  // `RunWithMapReturn` supports, including keyword-arguments based ones. The
  // task holds its worker thread until the run completes.
  //
  // The inputs are copied into the task; `Value` copies keep the underlying
  // buffers alive. The interpreter must outlive the returned future.
  tsl::Future<absl::flat_hash_map<std::string, Value>> RunWithMapReturnOnWorker(
      absl::string_view pipeline_name,
      absl::Span<const Value> positional_inputs,
      absl::flat_hash_map<std::string, Value> keyword_inputs,
      RunOptions run_options = RunOptions());

  // TODO: Allow the user to specify the data type.
  // Returns the accepted data type of the model input. This is determined by
  // the first computation function.
  virtual absl::StatusOr<KernelIODataType> GetModelInputDataType(
      absl::string_view pipeline_name) const;

  // TODO: Allow the user to specify the data type.
  // Returns the data type of the model output. This is determined by the last
  // computation function.
  virtual absl::StatusOr<KernelIODataType> GetModelOutputDataType(
      absl::string_view pipeline_name) const;

  // Marks the interpreter to fully initialized. All kernels in the graph will
  // be fully initialized after this is called. After this is called,
  // time-consuming tasks not suitable for the production environment will be
  // disallowed.
  virtual absl::Status MarkFullyInitialized();

  std::string GetModelName() const { return create_options_->model_name; }

 protected:
  explicit Interpreter(
      std::unique_ptr<InterpreterCreateOptions> create_options);
  const InterpreterCreateOptions* create_options() const {
    return create_options_.get();
  }

  const IfrtLoadedVariableRegistry& ifrt_loaded_variable_registry() const {
    return ifrt_loaded_variable_registry_;
  }
  IfrtLoadedVariableRegistry& ifrt_loaded_variable_registry() {
    return ifrt_loaded_variable_registry_;
  }

  // Loads the model. This will load all the pipelines in the manifest unless
  // lazy loading is enabled.
  absl::Status Load();

 private:
  // TODO: Remove this peer class once XLA Serving fully supports
  // graph-based orchestration and tests can use the public API.
  friend class InterpreterPeer;

  // Loads the graphs of all registered pipelines.
  absl::Status LoadGraphs();

  struct GraphBundle {
    // TODO: Remove this constructor once we upgrade oss to
    // C++ 20.
    GraphBundle(std::string name, xla_saved_model_orchestration::Pipeline p,
                FunctionFlatSignature sig)
        : pipeline_name(std::move(name)),
          pipeline(std::move(p)),
          signature(std::move(sig)) {}

    // For logging and debugging.
    std::string pipeline_name;
    xla_saved_model_orchestration::Pipeline pipeline;
    FunctionFlatSignature signature;
    // Populated at most once via `absl::call_once(graph_once, ...)` by
    // `LoadGraphs()`, `GetOrCreateGraph()`, or `MarkFullyInitialized()`, and
    // read without locking afterwards.
    absl::once_flag graph_once;
    absl::StatusOr<KernelGraph> graph;
    // Whether the graph is executed based on keyword arguments.
    bool keyword_arguments_execution = false;

    // The component producing a component output.
    struct OutputProducer {
      // The component's function name.
      std::string component;
      // Whether more than one component has an output of this name.
      bool ambiguous = false;
      // Whether the component's StableHLO function was exported for input
      // aliasing, which pre-allocated device arrays require.
      bool uses_input_aliasing = false;
    };
    // The producer of each component output, keyed by output name, for
    // resolving the names in `RunOptions::preallocated_output_arrays` and
    // `RunOptions::preallocated_output_host_buffers`. Computed once when the
    // pipeline is registered, and only for a keyword-arguments based pipeline:
    // no other kind names its component outputs. Never modified afterwards.
    absl::flat_hash_map<std::string, OutputProducer> output_producers;
  };

  // Returns the graph bundle of the given pipeline.
  absl::StatusOr<GraphBundle* absl_nonnull> GetGraphBundle(
      absl::string_view pipeline_name);

  // Allows const access to the graph bundle of the given pipeline. This is
  // useful for methods that need to access the graph bundle but do not need to
  // modify it.
  absl::StatusOr<const GraphBundle* absl_nonnull> GetGraphBundle(
      absl::string_view pipeline_name) const;

  // Builds `GraphBundle::output_producers` for `pipeline`.
  absl::flat_hash_map<std::string, GraphBundle::OutputProducer>
  ResolveOutputProducers(
      const xla_saved_model_orchestration::Pipeline& pipeline) const;

  // Checks the pre-allocated outputs in `run_options` against the pipeline of
  // `graph_bundle`, before anything runs.
  static absl::Status ValidatePreallocatedOutputs(
      const GraphBundle& graph_bundle, const RunOptions& run_options);

  // Returns the graph of the given graph bundle. If the graph is not loaded
  // yet, it will be loaded.
  absl::StatusOr<const KernelGraph* absl_nonnull> GetOrCreateGraph(
      GraphBundle& graph_bundle);

  // Loads the graph from the given pipeline.
  absl::StatusOr<KernelGraph> LoadGraph(
      const xla_saved_model_orchestration::Pipeline& pipeline);


  // Loads host function (preprocessors, postprocessors, CPU SHLOs) and
  // returns the loaded kernel runner op.
  absl::StatusOr<std::unique_ptr<Kernel>> LoadOnHostFunction(
      const xla_saved_model_orchestration::Component& component,
      int component_index, int total_components, bool keyword_arguments_based);

  // Loads the graph from the given pipeline using the components from the
  // pipeline proto.
  absl::StatusOr<KernelGraph> LoadGraphFromComponentProto(
      const xla_saved_model_orchestration::Pipeline& pipeline);

  // Loads a StableHloRunnerOp kernel based on the model function name. Weights
  // are resolved from `Function.weights_name` in the manifest first, falling
  // back to `legacy_weights_name` for models exported before `weights_name`
  // moved from `orchestration.proto` to `manifest.proto`.
  // TODO: Remove the `platform_name` parameter once XLA Serving
  // supports running processors on TPU. Currently, when models are exported
  // using older binaries without specifying a platform name, existing models
  // still assume lowering to CPU. However, XLA Serving can execute this
  // StableHLO on TPU even when targeting the CPU platform. If a customer
  // intends to run on TPU, `StableHloRunnerOp` is called directly with an IFRT
  // client that supports TPU. Without the `platform_name` parameter, the new
  // `host_ifrt_client` would incorrectly route execution to CPU, which fails
  // for TPU workloads.
  absl::StatusOr<std::unique_ptr<Kernel>> LoadStableHloRunnerOp(
      absl::string_view model_function_name,
      absl::string_view legacy_weights_name = "",
      const xla_saved_model_orchestration::NamedTensorTypeList* named_inputs =
          nullptr,
      const xla_saved_model_orchestration::NamedTensorTypeList* named_outputs =
          nullptr,
      const std::string& platform_name = "",
      H2DTransferExecutor* absl_nullable h2d_transfer_executor = nullptr,
      absl::Span<const int> device_input_indices = {},
      bool use_output_arena = false);

  // Loads the weights from the model.
  // Args:
  // - weight_set_name: the name for a set of weights.
  // - stablehlo_funcs: the StableHLO function(s) to load the weights for.
  // - assigned_devices: the assigned devices for the weights.
  absl::StatusOr<DataLoader::LoadResult> LoadWeights(
      absl::string_view weight_set_name,
      absl::Span<const xla_saved_model_manifest::Function* const> stablehlo_funcs,
      const AssignedDevices& assigned_devices,
      std::shared_ptr<xla::ifrt::Client> ifrt_client);

  struct AotLoadResult {
    // True if a compatible AOT executable was successfully found and loaded.
    bool aot_match_found = false;
    // Shared device topology mapping applied across all buckets.
    std::shared_ptr<const AssignedDevices> shared_assigned_devices;
    // Names of successfully loaded weights from the variable registry.
    std::vector<std::string> loaded_weight_names;
    // Deserialized IFRT loaded executables, strictly ordered by function
    // bucket.
    std::vector<xla::ifrt::LoadedExecutableRef> executables;
    // Synthesized StableHlo instance.
    std::shared_ptr<StableHlo> aot_stablehlo;
    // Backing memory regions for the deserialized AOT payload binaries.
    std::vector<std::shared_ptr<tsl::ReadOnlyMemoryRegion>> aot_memory_regions;
    // Error status captured during the last failed AOT loading attempt.
    absl::Status last_deserialization_error;
  };

  // Loads the model runner kernel for a component, attempting AOT loading first
  // and falling back to JIT compilation if configured.
  absl::StatusOr<std::unique_ptr<Kernel>> LoadModelRunnerOp(
      const xla_saved_model_orchestration::Component& component,
      const xla_saved_model_orchestration::NamedTensorTypeList* named_inputs =
          nullptr,
      const xla_saved_model_orchestration::NamedTensorTypeList* named_outputs =
          nullptr,
      absl::Span<const int> device_input_indices = {});

  // Loads an AOT compiled executable for the given component and StableHLO
  // functions.
  absl::StatusOr<AotLoadResult> LoadAotExecutable(
      const xla_saved_model_orchestration::Component& component,
      absl::Span<const xla_saved_model_manifest::Function* const> stablehlo_funcs,
      absl::string_view target_topology_label);

  // Creates a StableHloRunnerOp kernel from an AOT load result and named
  // signature tensors.
  absl::StatusOr<std::unique_ptr<Kernel>> LoadAotRunnerOp(
      AotLoadResult aot_result,
      const xla_saved_model_orchestration::NamedTensorTypeList* named_inputs =
          nullptr,
      const xla_saved_model_orchestration::NamedTensorTypeList* named_outputs =
          nullptr);

  // Loads weights for the given functions or registers and returns the loaded
  // weight names.
  absl::StatusOr<std::vector<std::string>> GetOrLoadWeightNames(
      absl::string_view weights_name,
      absl::Span<const xla_saved_model_manifest::Function* const> stablehlo_funcs,
      const AssignedDevices& assigned_devices,
      std::shared_ptr<xla::ifrt::Client> ifrt_client);

  // Converts the inputs to a vector of `Value`s by merging the positional and
  // keyword inputs.
  static absl::StatusOr<std::vector<Value>> ConvertToVectorInputs(
      const GraphBundle& graph_bundle,
      absl::Span<const Value> positional_inputs,
      const absl::flat_hash_map<std::string, Value>& keyword_inputs);

  // Returns the `/orbax/serving/request_count` cell for synchronous `Run`
  // calls finishing with `code`. Caches the `kOk` cell via `absl::call_once`
  // on the first success so steady-state requests avoid `GetCell()`'s
  // process-global mutex, label formatting, and hash lookup (without
  // exporting a zero-valued OK stream before then).
  tsl::monitoring::CounterCell* absl_nonnull GetSyncRequestCountCell(
      absl::StatusCode code);

  xla_saved_model_manifest::Manifest manifest_;
  absl::flat_hash_map<std::string,
                      const xla_saved_model_manifest::TopLevelObject*>
      manifest_objects_;
  // Routes optional functions to the correct handler based on function
  // type. OptionalFunctionHandlers for each key are unique per
  // Interpreter instance.
  OptionalFunctionHandlerRouter optional_function_handler_router_;
  // WARNING: Destruction order matters here. `create_options_` contains the
  // `ifrt_client`, which must outlive the `PageableIfrtArray`s held inside
  // `ifrt_loaded_variable_registry_`. Therefore, `create_options_` must be
  // declared before `ifrt_loaded_variable_registry_` so it is destroyed after
  // it.
  std::unique_ptr<InterpreterCreateOptions> create_options_;
  IfrtLoadedVariableRegistry ifrt_loaded_variable_registry_;

  // TODO: Maybe put `weight_sets_` into
  // `ifrt_loaded_variable_registry_` to simplify usage.
  //
  // Maps a weight set name (key from the manifest's top-level object map) to a
  // list of weight names. Typically, a weight set corresponds to the weights of
  // a JAX model. JAX models across different pipelines may share the same set
  // of weights. In the future, we might have multiple weight sets in the
  // manifest, and each pipeline containing a JAX model has its own independent
  // set of weights.
  mutable absl::Mutex weight_sets_mutex_;
  absl::flat_hash_map<std::string, std::vector<std::string>> weight_sets_
      ABSL_GUARDED_BY(weight_sets_mutex_);
  // The key is the pipeline name in the manifest. The value type needs to be
  // pointer because `GraphBundle` is not copyable nor movable.
  absl::flat_hash_map<std::string, std::unique_ptr<GraphBundle>> graph_bundles_;
  int32_t GenerateNextRequestId();

  std::atomic<int32_t> request_id_counter_{1};
  std::optional<int64_t> callback_id_;
  // Lazily initialized `/orbax/serving/request_count` cell for `kOk` sync
  // `Run` calls; see `GetSyncRequestCountCell`.
  absl::once_flag sync_ok_request_cell_once_;
  tsl::monitoring::CounterCell* sync_ok_request_cell_ = nullptr;
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_INTERPRETER_INTERPRETER_H_
