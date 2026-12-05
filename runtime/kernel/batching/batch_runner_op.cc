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

#include "runtime/kernel/batching/batch_runner_op.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/functional/any_invocable.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/batching/shared_batch_scheduler.h"  // from @xla_serving
#include "runtime/core/flat_signature.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/value.h"  // from @xla_serving
#include "runtime/core/value_utils.h"  // from @xla_serving
#include "runtime/interpreter/context.h"  // from @xla_serving
#include "runtime/interpreter/linear_graph_execute.h"  // from @xla_serving
#include "runtime/kernel/batching/batch_resource_base.h"  // from @xla_serving
#include "runtime/kernel/batching/warmup.h"  // from @xla_serving
#include "runtime/kernel/kernel.h"  // from @xla_serving
#include "runtime/kernel/kernel_builder_context.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/tsl/concurrency/future.h"  // from @xla
#include "xla/tsl/platform/errors.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "tsl/platform/random.h"  // from @tsl
#include "tsl/platform/refcount.h"  // from @tsl
#include "tsl/profiler/lib/connected_traceme.h"  // from @tsl
#include "tsl/profiler/lib/context_types.h"  // from @tsl
#include "tsl/profiler/lib/traceme.h"  // from @tsl
#include "tsl/profiler/lib/traceme_encode.h"  // from @tsl

namespace xla_serving {

void XlaServingBatchResource::ProcessFuncBatchImpl(
    const BatchResourceBase::BatchTask& propagated_task,
    std::vector<int32_t> batch_request_ids, absl::Span<const HostBuffer> inputs,
    std::vector<HostBuffer>* combined_outputs,
    std::function<void(const absl::Status&)> done) const {
  Kernel::ExecuteContext context;

  context.metadata = propagated_task.context->metadata;
  tsl::profiler::TraceMeConsumer trace_me(
      [&]() {
        return tsl::profiler::TraceMeEncode(
            "OrbaxServing::ProcessFuncBatchImpl",
            {{"model_id", absl::StrCat(context.metadata.model_name, ":",
                                       context.metadata.model_version)}});
      },
      tsl::profiler::ContextType::kJaxServingExecutor,
      context.metadata.trace_id);
  // `PackAsValues` takes `std::vector`, so we need to make a copy of the
  // inputs. Here copying HostBuffer is cheap because it only copy the reference
  // of the underlying buffer.
  // TODO: Consider make `PackAsValues` also take `absl::Span`.
  std::vector<HostBuffer> inputs_copy(inputs.begin(), inputs.end());
  std::vector<Value> inputs_copy_values =
      internal::PackAsValues(std::move(inputs_copy));
  // Here we assume that all input in `inputs` have batch dimension, which means
  // that we currently don't support captured inputs. If we want to support
  // captured inputs, it will need to be a separate field than `inputs`.
  context.inputs = inputs_copy_values;
  absl::StatusOr<std::vector<Value>> outputs = absl::InvalidArgumentError(
      "No batched kernel found. batched_graph_ is empty.");

  absl::Cleanup cleanup = [&]() { done(outputs.status()); };
  // Returns early if there is no batched kernel. The execution status will be
  // error because of the above error status.
  if (batched_graph_.empty()) return;

  RunContext run_context = propagated_task.context->run_context;
  if (!batch_request_ids.empty()) {
    run_context.request_ids = std::move(batch_request_ids);
  }

  const bool use_keyword_graph =
      keyword_arguments_based_ && batched_graph_.size() > 1 &&
      batch_input_signature_ != nullptr &&
      batch_input_signature_->IsAllSpecWithName();
  if (use_keyword_graph) {
    absl::StatusOr<absl::flat_hash_map<std::string, Value>> keyword_inputs =
        batch_input_signature_->UnflattenToMap(inputs_copy_values);
    if (!keyword_inputs.ok()) {
      outputs = keyword_inputs.status();
      return;
    }

    const size_t num_stages = batched_graph_.size();
    struct StageTicketState {
      uint64_t ticket = 0;
      bool ticket_claimed = false;
      bool current_stage_locked = false;
      size_t next_stage = 0;
    };
    StageTicketState ticket_state;

    // Advances every stage lock in [from_stage, to_stage) in strictly ascending
    // stage order so skipped hook-free stages stay in sync across success and
    // error paths.
    auto advance_stages = [this, &ticket_state](size_t from_stage,
                                                size_t to_stage) {
      for (size_t stage = from_stage; stage < to_stage; ++stage) {
        StageLock& lock = *stage_locks_[stage];
        absl::MutexLock l(lock.mu);
        lock.AwaitTurnLocked(ticket_state.ticket);
        ++lock.next_turn;
      }
    };

    // Ensures any claimed turn is always advanced across remaining stages if
    // execution fails (e.g., during H2D before `before_device_enqueue`),
    // preventing downstream waiters from deadlocking while preserving FIFO
    // stage order.
    absl::Cleanup ticket_cleanup = [this, &ticket_state, num_stages,
                                    advance_stages]() {
      if (!ticket_state.ticket_claimed) {
        return;
      }
      if (ticket_state.current_stage_locked &&
          ticket_state.next_stage < num_stages) {
        StageLock& lock = *stage_locks_[ticket_state.next_stage];
        absl::MutexLock l(lock.mu);
        ticket_state.current_stage_locked = false;
        ++ticket_state.next_stage;
        ++lock.next_turn;
      }
      advance_stages(ticket_state.next_stage, num_stages);
      ticket_state.next_stage = num_stages;
    };

    std::vector<LinearGraphStageHooks> stage_hooks;
    stage_hooks.reserve(num_stages);
    for (size_t s = 0; s < num_stages; ++s) {
      stage_hooks.push_back(LinearGraphStageHooks{
          .before_device_enqueue =
              [this, &ticket_state, s, advance_stages]() {
                if (ticket_state.current_stage_locked ||
                    (ticket_state.ticket_claimed &&
                     ticket_state.next_stage > s)) {
                  return;
                }
                if (!ticket_state.ticket_claimed) {
                  absl::MutexLock tl(ticket_mu_);
                  ticket_state.ticket = next_ticket_++;
                  ticket_state.ticket_claimed = true;
                  ticket_state.next_stage = 0;
                }
                if (ticket_state.next_stage < s) {
                  advance_stages(ticket_state.next_stage, s);
                  ticket_state.next_stage = s;
                }
                StageLock& lock = *stage_locks_[s];
                absl::MutexLock l(lock.mu);
                lock.AwaitTurnLocked(ticket_state.ticket);
                ticket_state.current_stage_locked = true;
              },
          .on_device_enqueued =
              [this, &ticket_state, s]() {
                if (!ticket_state.ticket_claimed ||
                    !ticket_state.current_stage_locked ||
                    ticket_state.next_stage != s) {
                  return;
                }
                StageLock& lock = *stage_locks_[s];
                absl::MutexLock l(lock.mu);
                ticket_state.current_stage_locked = false;
                ticket_state.next_stage = s + 1;
                ++lock.next_turn;
              },
      });
    }

    std::vector<Value> unnamed_outputs;
    absl::StatusOr<absl::flat_hash_map<std::string, Value>> keyword_outputs =
        ExecuteLinearGraphWithKeywordArgs(
            std::move(run_context), *keyword_inputs, batched_graph_,
            context.metadata.model_name, context.metadata.model_version,
            stage_hooks, &unnamed_outputs);
    if (!keyword_outputs.ok()) {
      outputs = keyword_outputs.status();
      return;
    }
    std::vector<Value> flat_outputs;
    if (batch_output_signature_ != nullptr &&
        batch_output_signature_->IsAllSpecWithName()) {
      absl::Status fill_status =
          batch_output_signature_->FillArgs(flat_outputs, *keyword_outputs);
      if (!fill_status.ok()) {
        outputs = std::move(fill_status);
        return;
      }
    } else {
      flat_outputs = std::move(unnamed_outputs);
    }
    for (size_t i = 0; i < flat_outputs.size(); ++i) {
      if (!flat_outputs[i].IsType<HostBuffer>()) {
        outputs = absl::InternalError(absl::StrCat(
            "BatchRunnerOp output #", i, " must be a HostBuffer."));
        return;
      }
    }
    outputs = std::move(flat_outputs);
  } else {
    outputs = ExecuteLinearGraph(run_context, context.inputs, batched_graph_,
                                 context.metadata.model_name,
                                 context.metadata.model_version);
    if (!outputs.ok()) {
      return;
    }
  }
  combined_outputs->reserve(outputs->size());
  for (const auto& output : *outputs) {
    combined_outputs->push_back(output.Get<HostBuffer>());
  }
}

absl::StatusOr<absl::Span<const Value>>
XlaServingBatchResource::GetInputsToBatch(
    Kernel::ExecuteContext* context) const {
  absl::Span<const Value> positional_inputs = context->inputs;
  if (positional_inputs.empty()) {
    return absl::InvalidArgumentError("Batching inputs cannot be empty.");
  }
  const std::optional<int> expected_num_inputs =
      batch_input_signature_ != nullptr
          ? std::make_optional(
                static_cast<int>(batch_input_signature_->specs().size()))
          : (!batched_graph_.empty()
                 ? std::make_optional(batched_graph_.front()->GetNumInputs())
                 : std::nullopt);
  if (expected_num_inputs.has_value() &&
      positional_inputs.size() != static_cast<size_t>(*expected_num_inputs)) {
    return absl::InvalidArgumentError(
        absl::StrCat("BatchRunnerOp expected ", *expected_num_inputs,
                     " inputs, but got ", positional_inputs.size(), "."));
  }
  return positional_inputs;
}

std::string BatchRunnerOp::Name() const { return "BatchRunnerOp"; }

absl::StatusOr<std::unique_ptr<Kernel>> BatchRunnerOp::Create(
    const KernelBuilderContext& context) {
  // TODO: Implement this once we understand how the batching
  // config will be passed to here.
  return absl::UnimplementedError(
      "Not implemented yet. Use `CreateBatchRunnerOp` instead.");
}

tsl::Future<> BatchRunnerOp::RunAsyncInternal(ExecuteContext& context) {
  tsl::profiler::TraceMeProducer trace_me(
      [&]() {
        return tsl::profiler::TraceMeEncode(
            "OrbaxServing::BatchRunnerOp",
            {{"model_id", absl::StrCat(context.metadata.model_name, ":",
                                       context.metadata.model_version)}});
      },
      tsl::profiler::ContextType::kJaxServingExecutor);
  context.metadata.trace_id = trace_me.GetContextId();

  const FlatSignature* input_sig = input_signature();
  const absl::Span<const xla::ifrt::DType> kernel_input_dtypes =
      GetInputDTypes();
  const bool check_sig_dtypes =
      input_sig != nullptr &&
      input_sig->specs().size() == context.inputs.size();
  const bool check_kernel_dtypes =
      !check_sig_dtypes && kernel_input_dtypes.size() == context.inputs.size();
  for (size_t i = 0; i < context.inputs.size(); ++i) {
    auto label_fn = [i] { return absl::StrCat("Batching input ", i); };
    absl::Status input_status;
    if (check_sig_dtypes) {
      input_status = ValidateBufferValueDType(
          context.inputs[i], input_sig->specs()[i].spec.dtype, label_fn);
    } else if (check_kernel_dtypes) {
      input_status = ValidateBufferValueDType(
          context.inputs[i], kernel_input_dtypes[i], label_fn);
    } else {
      input_status =
          ValidateBufferValueInitialized(context.inputs[i], label_fn);
    }
    if (!input_status.ok()) {
      return tsl::Future<>(std::move(input_status));
    }
  }

  auto [promise, future] = tsl::MakePromise<>();
  auto create_batch_task_fn = []() {
    auto batch_task = std::make_unique<BatchResourceBase::BatchTask>();
    return batch_task;
  };
  absl::AnyInvocable<void(absl::Status)> done_callback =
      [promise = std::move(promise)](absl::Status status) mutable {
        promise.Set(status);
      };

  uint64_t guid = tsl::random::New64();
  // We pass the `batcher_queue_name` because the underlying scheduler use this
  // name to fine a batching queue. Since we are using one scheduler per batch
  // kernel, this may not be necessary.
  // TODO: Revisit this to see if we should just have single batch
  // queue per batch scheduler.
  absl::Status status;
  if (ShouldWarmupAllBatchSizes(context.metadata.model_name,
                                context.metadata.model_version)) {
    status = batch_resource_->RegisterInputsForAllBatchSizes(
        guid, &context, GetNumOutputs(), /*batcher_queue_name=*/"batch_queue",
        create_batch_task_fn, std::move(done_callback));
  } else {
    status = batch_resource_->RegisterInput(
        guid, &context, GetNumOutputs(), /*batcher_queue_name=*/"batch_queue",
        create_batch_task_fn, std::move(done_callback));
  }
  if (!status.ok()) {
    future = tsl::Future<>(status);
  }
  return future;
}

absl::Status BatchRunnerOp::MarkFullyInitialized() {
  for (auto& kernel : batch_resource_->batched_graph()) {
    TF_RETURN_IF_ERROR(kernel->MarkFullyInitialized());
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Kernel>> CreateBatchRunnerOp(
    std::vector<std::unique_ptr<Kernel>> kernels,
    const BatchRunnerOpOptions& options, tsl::thread::ThreadPool* thread_pool) {
  if (kernels.empty()) {
    return absl::InvalidArgumentError("At least one kernel is required.");
  }
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options scheduler_options;

  scheduler_options.num_batch_threads = options.num_batch_threads;
  scheduler_options.scheduler_scope = options.scheduler_config.scheduler_scope;
  scheduler_options.queue_selection_policy =
      options.scheduler_config.queue_selection_policy;

  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_RETURN_IF_ERROR(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      scheduler_options, &batcher));
  BatchResourceBase::QueueOptions queue_options =
      XlaServingBatchResource::GetBatcherQueueOptions(
          scheduler_options.num_batch_threads, options.max_batch_size,
          options.batch_timeout_micros, options.max_enqueued_batches,
          options.allowed_batch_sizes, options.enable_large_batch_splitting,
          options.disable_padding, options.pad_variable_length_inputs,
          options.batch_padding_policy,
          options.low_priority_max_batch_size,
          options.low_priority_batch_timeout_micros,
          options.low_priority_max_enqueued_batches,
          options.low_priority_allowed_batch_sizes,
          options.mixed_priority_batching_policy,
          options.priority_batching_policy,
          options.priority_aware_batching_options, thread_pool,
          options.allocator, options.ragged_inputs);

  std::unique_ptr<FlatSignature> input_signature;
  std::shared_ptr<const FlatSignature> batch_input_signature;
  if (!options.input_signature.empty()) {
    input_signature = std::make_unique<FlatSignature>(options.input_signature);
    if (options.keyword_arguments_based && kernels.size() > 1) {
      batch_input_signature =
          std::make_shared<const FlatSignature>(options.input_signature);
    }
  }
  std::unique_ptr<FlatSignature> output_signature;
  std::shared_ptr<const FlatSignature> batch_output_signature;
  if (!options.output_signature.empty()) {
    output_signature =
        std::make_unique<FlatSignature>(options.output_signature);
    if (options.keyword_arguments_based && kernels.size() > 1) {
      batch_output_signature =
          std::make_shared<const FlatSignature>(options.output_signature);
    }
  }
  tsl::core::RefCountPtr<XlaServingBatchResource> batch_resource(
      new XlaServingBatchResource(
          std::move(kernels), batcher, queue_options,
          options.allowed_batch_sizes, thread_pool, options.ragged_inputs,
          options.keyword_arguments_based, std::move(batch_input_signature),
          std::move(batch_output_signature)));
  return std::make_unique<BatchRunnerOp>(std::move(batch_resource),
                                         std::move(input_signature),
                                         std::move(output_signature));
}

}  // namespace xla_serving
