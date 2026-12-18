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

#ifndef XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_MODEL_CONFIG_POLLER_H_
#define XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_MODEL_CONFIG_POLLER_H_

#include <memory>
#include <string>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/base/thread_annotations.h"  // from @abseil-cpp
#include "absl/functional/any_invocable.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/synchronization/notification.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "protos/grpc/model_server_config.pb.h"  // from @xla_serving
#include "xla/tsl/platform/env.h"  // from @xla

namespace xla_serving {
namespace serving {

// Periodically polls a ModelServerConfig textproto file and invokes a reload
// callback whenever the raw file contents change.
//
// Stops and joins the background polling thread automatically on destruction.
class ModelConfigPoller final {
 public:
  using ReloadCallback =
      absl::AnyInvocable<absl::Status(const ModelServerConfig&)>;

  // Starts a background polling thread if `poll_interval >
  // absl::ZeroDuration()`. Passing a non-positive `poll_interval` disables the
  // background thread so callers (such as unit tests) can drive polling
  // deterministically via `PollOnce()`.
  ModelConfigPoller(std::string config_file_path, absl::Duration poll_interval,
                    std::string initial_config_content,
                    ReloadCallback reload_callback,
                    tsl::Env* absl_nonnull env = tsl::Env::Default());

  ModelConfigPoller(const ModelConfigPoller&) = delete;
  ModelConfigPoller& operator=(const ModelConfigPoller&) = delete;
  ModelConfigPoller(ModelConfigPoller&&) = delete;
  ModelConfigPoller& operator=(ModelConfigPoller&&) = delete;

  ~ModelConfigPoller();

  // Executes a single poll iteration: reads `config_file_path_`, skips if raw
  // content matches `last_applied_content_`, parses textproto, and invokes
  // `reload_callback_`. Only updates `last_applied_content_` when reload
  // succeeds so transient errors are automatically retried on subsequent polls.
  //
  // Thread-safe; concurrent calls and background polling iterations are
  // serialized by `poll_mutex_`.
  absl::Status PollOnce() ABSL_LOCKS_EXCLUDED(poll_mutex_);

 private:
  void RunLoop() ABSL_LOCKS_EXCLUDED(poll_mutex_);

  const std::string config_file_path_;
  const absl::Duration poll_interval_;
  tsl::Env* const absl_nonnull env_;
  absl::Mutex poll_mutex_;
  std::string last_applied_content_ ABSL_GUARDED_BY(poll_mutex_);
  ReloadCallback reload_callback_ ABSL_GUARDED_BY(poll_mutex_);
  absl::Notification stop_polling_;
  std::unique_ptr<tsl::Thread> poll_thread_;
};

}  // namespace serving
}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_SERVING_GCP_SERVER_MODEL_CONFIG_POLLER_H_
