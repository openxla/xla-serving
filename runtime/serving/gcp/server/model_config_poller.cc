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

#include "runtime/serving/gcp/server/model_config_poller.h"  // from @xla_serving

#include <string>
#include <utility>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "protos/grpc/model_server_config.pb.h"  // from @xla_serving
#include "google/protobuf/text_format.h"
#include "xla/tsl/platform/env.h"  // from @xla

namespace xla_serving {
namespace serving {

ModelConfigPoller::ModelConfigPoller(std::string config_file_path,
                                     absl::Duration poll_interval,
                                     std::string initial_config_content,
                                     ReloadCallback reload_callback,
                                     tsl::Env* absl_nonnull env)
    : config_file_path_(std::move(config_file_path)),
      poll_interval_(poll_interval),
      env_(env),
      last_applied_content_(std::move(initial_config_content)),
      reload_callback_(std::move(reload_callback)) {
  CHECK(env_ != nullptr);
  {
    absl::MutexLock lock(poll_mutex_);
    CHECK(reload_callback_ != nullptr);
  }
  if (poll_interval_ > absl::ZeroDuration()) {
    LOG(INFO) << "Starting model config file polling for '" << config_file_path_
              << "' every " << poll_interval_ << ".";
    poll_thread_.reset(env_->StartThread(
        tsl::ThreadOptions(), "model_config_poller", [this]() { RunLoop(); }));
  }
}

ModelConfigPoller::~ModelConfigPoller() {
  stop_polling_.Notify();
  poll_thread_.reset();
}

absl::Status ModelConfigPoller::PollOnce() {
  absl::MutexLock lock(poll_mutex_);
  std::string new_content;
  absl::Status read_status =
      tsl::ReadFileToString(env_, config_file_path_, &new_content);
  if (!read_status.ok()) {
    LOG(ERROR) << "Failed to read model config file '" << config_file_path_
               << "': " << read_status;
    return read_status;
  }
  if (new_content == last_applied_content_) {
    return absl::OkStatus();
  }
  ModelServerConfig new_config;
  if (!google::protobuf::TextFormat::ParseFromString(new_content, &new_config)) {
    LOG(ERROR) << "Failed to parse ModelServerConfig from '"
               << config_file_path_ << "'; keeping existing models.";
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse ModelServerConfig from '",
                     config_file_path_, "'."));
  }
  absl::Status reload_status = reload_callback_(new_config);
  if (!reload_status.ok()) {
    LOG(ERROR) << "Failed to reload models from '" << config_file_path_
               << "': " << reload_status;
    return reload_status;
  }
  last_applied_content_ = std::move(new_content);
  LOG(INFO) << "Successfully reloaded models from '" << config_file_path_
            << "'.";
  return absl::OkStatus();
}

void ModelConfigPoller::RunLoop() {
  while (!stop_polling_.WaitForNotificationWithTimeout(poll_interval_)) {
    PollOnce().IgnoreError();
  }
}

}  // namespace serving
}  // namespace xla_serving
