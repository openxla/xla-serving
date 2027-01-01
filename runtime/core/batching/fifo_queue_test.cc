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

#include "runtime/core/batching/fifo_queue.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/fixed_array.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/synchronization/notification.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "runtime/core/batching/batch_scheduler.h"  // from @xla_serving
#include "runtime/core/batching/batch_stats.h"  // from @xla_serving
#include "runtime/core/batching/fake_clock_env.h"  // from @xla_serving
#include "runtime/core/batching/input_split_metadata.h"  // from @xla_serving
#include "runtime/core/batching/queue_options.h"  // from @xla_serving
#include "runtime/kernel/batching/batch_options_utils.h"  // from @xla_serving
#include "xla/tsl/platform/criticality.h"  // from @xla
#include "xla/tsl/platform/env.h"  // from @xla

namespace xla_serving {
namespace internal {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;

class FakeTask : public BatchTask {
 public:
  explicit FakeTask(size_t size,
                    tsl::criticality::Criticality criticality =
                        tsl::criticality::Criticality::kCritical,
                    int id = 0)
      : size_(size), criticality_(criticality), id_(id) {}
  ~FakeTask() override = default;
  size_t size() const override { return size_; }

  tsl::criticality::Criticality criticality() const override {
    return criticality_;
  }

  int id() const { return id_; }

 private:
  const size_t size_;
  const tsl::criticality::Criticality criticality_;
  const int id_;
};

using QueueOptions = ::xla_serving::QueueOptions<FakeTask>;

absl::Status SplitFakeTask(
    std::unique_ptr<FakeTask>* input_task, int remaining_slots,
    int max_execution_size,
    std::vector<std::unique_ptr<FakeTask>>* output_tasks) {
  int task_size = (*input_task)->size();
  int task_id = (*input_task)->id();
  tsl::criticality::Criticality criticality = (*input_task)->criticality();
  InputSplitMetadata metadata(task_size, remaining_slots, max_execution_size);
  for (int size : metadata.task_sizes()) {
    output_tasks->push_back(
        std::make_unique<FakeTask>(size, criticality, task_id));
  }
  return absl::OkStatus();
}

QueueOptions MakeBatchDownOptions(
    std::vector<int32_t> allowed_batch_sizes = {4, 8, 16}) {
  QueueOptions options;
  options.max_execution_batch_size = 16;
  options.input_batch_size_limit = 32;
  options.batch_timeout_micros = 5000;
  options.max_enqueued_batches = 4;
  options.allowed_batch_sizes = std::move(allowed_batch_sizes);
  options.batch_padding_policy = std::string(kBatchDownPolicy);
  options.enable_large_batch_splitting = true;
  options.split_input_task_func = SplitFakeTask;
  return options;
}

FifoQueue<FakeTask> MakeFifoQueue(const QueueOptions& options,
                                  test_util::FakeClockEnv* env) {
  return FifoQueue<FakeTask>(options, env,
                             [](std::unique_ptr<Batch<FakeTask>>) {}, []() {});
}

std::vector<std::pair<int, size_t>> BatchIdSizes(
    const Batch<FakeTask>& batch) {
  std::vector<std::pair<int, size_t>> result;
  result.reserve(batch.num_tasks());
  for (int i = 0; i < batch.num_tasks(); ++i) {
    result.emplace_back(batch.task(i).id(), batch.task(i).size());
  }
  return result;
}

TEST(FifoQueueTest, BasicSchedule) {
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;

  bool schedulable_called = false;
  auto schedulable_callback = [&]() { schedulable_called = true; };
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};

  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  EXPECT_EQ(queue.max_task_size(), 10);
  EXPECT_EQ(queue.max_execution_batch_size(), 10);
  EXPECT_EQ(queue.SchedulingCapacity(), 20);
  EXPECT_FALSE(queue.closed());

  std::unique_ptr<FakeTask> task1 = std::make_unique<FakeTask>(5);
  EXPECT_OK(queue.Schedule(&task1));

  EXPECT_EQ(queue.NumEnqueuedTasks(), 1);
  // Capacity is max_enqueued_batches * max_execution_batch_size -
  // num_enqueued_tasks = 2 * 10 - 5 = 15.
  EXPECT_EQ(queue.SchedulingCapacity(), 15);
  EXPECT_FALSE(schedulable_called);
  EXPECT_FALSE(queue.PeekBatchPriority().has_value());

  std::unique_ptr<FakeTask> task2 = std::make_unique<FakeTask>(5);
  EXPECT_OK(queue.Schedule(&task2));
  EXPECT_TRUE(schedulable_called);
  EXPECT_EQ(queue.NumEnqueuedTasks(), 2);
  EXPECT_EQ(queue.SchedulingCapacity(), 10);
  EXPECT_TRUE(queue.PeekBatchPriority().has_value());

  auto batch = queue.ScheduleBatch();
  EXPECT_NE(batch, nullptr);

  queue.ProcessBatch(std::move(batch));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, IsEmptyTracksProcessedBatches) {
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};

  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  EXPECT_TRUE(queue.IsEmpty());

  std::unique_ptr<FakeTask> task = std::make_unique<FakeTask>(10);
  EXPECT_OK(queue.Schedule(&task));

  auto batch = queue.ScheduleBatch();
  EXPECT_NE(batch, nullptr);

  // IsEmpty() should be false because the batch is being processed (even though
  // num_enqueued_ is 0).
  EXPECT_FALSE(queue.IsEmpty());

  queue.ProcessBatch(std::move(batch));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, CloseAndWaitUntilEmpty) {
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};

  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  std::unique_ptr<FakeTask> task = std::make_unique<FakeTask>(10);
  EXPECT_OK(queue.Schedule(&task));

  auto batch = queue.ScheduleBatch();
  EXPECT_NE(batch, nullptr);

  absl::Notification closed_notification;
  std::unique_ptr<tsl::Thread> thread(
      tsl::Env::Default()->StartThread({}, "CloseQueueThread", [&]() {
        queue.CloseAndWaitUntilEmpty();
        closed_notification.Notify();
      }));

  // Wait for a little bit to ensure the thread is blocked.
  EXPECT_FALSE(closed_notification.WaitForNotificationWithTimeout(
      absl::Milliseconds(50)));

  // Return the batch. This should unblock the waiting thread.
  queue.ProcessBatch(std::move(batch));

  closed_notification.WaitForNotification();
  EXPECT_TRUE(queue.closed());
}

TEST(FifoQueueTest, StrictFifoOrderingWithCriticality) {
  QueueOptions options;
  options.max_execution_batch_size = 30;
  options.input_batch_size_limit = 30;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};

  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  std::unique_ptr<FakeTask> task1 =
      std::make_unique<FakeTask>(10, tsl::criticality::Criticality::kSheddable);
  std::unique_ptr<FakeTask> task2 =
      std::make_unique<FakeTask>(10, tsl::criticality::Criticality::kCritical);
  std::unique_ptr<FakeTask> task3 = std::make_unique<FakeTask>(
      10, tsl::criticality::Criticality::kCriticalPlus);

  EXPECT_OK(queue.Schedule(&task1));
  EXPECT_OK(queue.Schedule(&task2));
  EXPECT_OK(queue.Schedule(&task3));

  auto batch = queue.ScheduleBatch();
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_tasks(), 3);
  EXPECT_EQ(batch->task(0).criticality(),
            tsl::criticality::Criticality::kSheddable);
  EXPECT_EQ(batch->task(1).criticality(),
            tsl::criticality::Criticality::kCritical);
  EXPECT_EQ(batch->task(2).criticality(),
            tsl::criticality::Criticality::kCriticalPlus);

  queue.ProcessBatch(std::move(batch));
}

TEST(FifoQueueTest, TaskLargerThanInputBatchSizeLimitFails) {
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.max_enqueued_batches = 2;

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  std::unique_ptr<FakeTask> task = std::make_unique<FakeTask>(11);
  EXPECT_THAT(queue.Schedule(&task),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Task size 11 is larger than maximum "
                                 "input batch size 10")));
}

TEST(FifoQueueTest, TaskLargerThanSchedulingCapacityWithSplitEnabledFails) {
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 100;
  options.max_enqueued_batches = 2;
  options.enable_large_batch_splitting = true;
  options.split_input_task_func = [](std::unique_ptr<FakeTask>*, int, int,
                                     std::vector<std::unique_ptr<FakeTask>>*) {
    return absl::OkStatus();
  };

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  FifoQueue<FakeTask> queue(options, tsl::Env::Default(),
                            process_batch_callback, schedulable_callback);

  // Capacity is max_execution_batch_size * max_enqueued_batches = 20.
  std::unique_ptr<FakeTask> task = std::make_unique<FakeTask>(21);
  EXPECT_THAT(
      queue.Schedule(&task),
      StatusIs(absl::StatusCode::kUnavailable,
               HasSubstr("The batch scheduling queue to which this task was "
                         "submitted is full; task size is 21 but scheduling "
                         "capacity is only 20")));
}

TEST(FifoQueueTest, TaskExceedsMaxEnqueuedBatchesWithSplitDisabledFails) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;
  options.enable_large_batch_splitting = false;

  auto schedulable_callback = []() {};
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  FifoQueue<FakeTask> queue(options, &env, process_batch_callback,
                            schedulable_callback);

  std::unique_ptr<FakeTask> task1 = std::make_unique<FakeTask>(10);
  EXPECT_OK(queue.Schedule(&task1));

  std::unique_ptr<FakeTask> task2 = std::make_unique<FakeTask>(10);
  EXPECT_OK(queue.Schedule(&task2));

  std::unique_ptr<FakeTask> task3 = std::make_unique<FakeTask>(10);
  // Hit max_enqueued_batches limit in queue.
  EXPECT_THAT(
      queue.Schedule(&task3),
      StatusIs(absl::StatusCode::kUnavailable,
               HasSubstr("The batch scheduling queue to which this task was "
                         "submitted is full; currently 2 batches enqueued and "
                         "max_enqueued_batches is 2")));

  auto batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  queue.ProcessBatch(std::move(batch1));
  auto batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  queue.ProcessBatch(std::move(batch2));
}

TEST(FifoQueueTest, LargeTaskSplitting) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 30;
  options.max_enqueued_batches = 3;
  options.batch_timeout_micros = 1000;
  options.enable_large_batch_splitting = true;
  options.split_input_task_func =
      [](std::unique_ptr<FakeTask>* input_task, int remaining_slots,
         int max_execution_size,
         std::vector<std::unique_ptr<FakeTask>>* output_tasks) {
        int task_size = (*input_task)->size();
        InputSplitMetadata metadata(task_size, remaining_slots,
                                    max_execution_size);
        absl::FixedArray<int> sizes = metadata.task_sizes();
        for (int size : sizes) {
          output_tasks->push_back(std::make_unique<FakeTask>(size));
        }
        return absl::OkStatus();
      };

  int schedule_calls = 0;
  auto schedulable_callback = [&]() { schedule_calls++; };
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  FifoQueue<FakeTask> queue(options, &env, process_batch_callback,
                            schedulable_callback);

  std::unique_ptr<FakeTask> task =
      std::make_unique<FakeTask>(15);  // Splits into 10 and 5
  EXPECT_OK(queue.Schedule(&task));

  EXPECT_EQ(queue.NumEnqueuedTasks(), 2);
  EXPECT_GT(schedule_calls, 0);

  auto batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  EXPECT_EQ(batch1->size(), 10);
  queue.ProcessBatch(std::move(batch1));

  env.AdvanceByMicroseconds(1001);

  auto batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  EXPECT_EQ(batch2->size(), 5);
  queue.ProcessBatch(std::move(batch2));
}

TEST(FifoQueueTest, TimeoutSchedulesBatch) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  QueueOptions options;
  options.max_execution_batch_size = 10;
  options.input_batch_size_limit = 10;
  options.batch_timeout_micros = 1000;
  options.max_enqueued_batches = 2;

  bool schedulable_called = false;
  auto schedulable_callback = [&]() { schedulable_called = true; };
  auto process_batch_callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  FifoQueue<FakeTask> queue(options, &env, process_batch_callback,
                            schedulable_callback);

  std::unique_ptr<FakeTask> task = std::make_unique<FakeTask>(5);
  EXPECT_OK(queue.Schedule(&task));

  EXPECT_FALSE(schedulable_called);
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);

  // Advance clock over timeout limit
  env.AdvanceByMicroseconds(1001);

  EXPECT_TRUE(queue.PeekBatchPriority().has_value());
  auto batch = queue.ScheduleBatch();
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->size(), 5);
  queue.ProcessBatch(std::move(batch));
}

TEST(FifoQueueTest, BatchDownSplitsSingleTaskAndMergesRemainder) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  FifoQueue<FakeTask> queue =
      MakeFifoQueue(MakeBatchDownOptions({1, 2, 4, 8, 16}), &env);

  uint64_t t0 = env.NowMicros();
  auto task1 = std::make_unique<FakeTask>(
      13, tsl::criticality::Criticality::kCritical, /*id=*/1);
  EXPECT_OK(queue.Schedule(&task1));

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch1), ElementsAre(Pair(1, 8)));
  EXPECT_EQ(batch1->EarliestTaskStartTime(), t0);
  queue.ProcessBatch(std::move(batch1));

  // Remainder 5 combines with arriving 11-item task into a full batch of 16.
  EXPECT_EQ(queue.NumEnqueuedTasks(), 1);
  auto task2 = std::make_unique<FakeTask>(
      11, tsl::criticality::Criticality::kCritical, /*id=*/2);
  EXPECT_OK(queue.Schedule(&task2));

  std::unique_ptr<Batch<FakeTask>> batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch2), ElementsAre(Pair(1, 5), Pair(2, 11)));
  queue.ProcessBatch(std::move(batch2));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, BatchDownSplitsMiddleTaskAndPreservesFifoOrder) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  FifoQueue<FakeTask> queue = MakeFifoQueue(MakeBatchDownOptions(), &env);

  // Total 15 = 3 + 7 + 2 + 3. Target 8 splits task 1 into 5 + 2.
  for (const auto& [size, id] :
       std::vector<std::pair<size_t, int>>{{3, 0}, {7, 1}, {2, 2}, {3, 3}}) {
    auto task = std::make_unique<FakeTask>(
        size, tsl::criticality::Criticality::kCritical, id);
    EXPECT_OK(queue.Schedule(&task));
  }

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch1), ElementsAre(Pair(0, 3), Pair(1, 5)));
  queue.ProcessBatch(std::move(batch1));

  // Remainder [id=1(2), id=2(2), id=3(3)] trims cleanly to 4 at task boundary.
  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch2), ElementsAre(Pair(1, 2), Pair(2, 2)));
  queue.ProcessBatch(std::move(batch2));

  // Final task [id=3(3)] is below smallest allowed size 4 and stays unsplit.
  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch3 = queue.ScheduleBatch();
  ASSERT_NE(batch3, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch3), ElementsAre(Pair(3, 3)));
  queue.ProcessBatch(std::move(batch3));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, MinimizeTpuCostPerRequestSplitsTaskWhenCheaper) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  ModelBatchStats stats;
  // bs=8 costs 0.345 ms/item; padding 13 to bs=16 costs 0.410 ms/item.
  stats.batch_size(8).tpu_cost().Register(absl::Microseconds(2760));
  stats.batch_size(16).tpu_cost().Register(absl::Microseconds(5330));

  QueueOptions options = MakeBatchDownOptions();
  options.batch_padding_policy = std::string(kMinimizeTpuCostPerRequestPolicy);
  options.model_batch_stats = &stats;
  FifoQueue<FakeTask> queue = MakeFifoQueue(options, &env);

  auto task = std::make_unique<FakeTask>(13);
  EXPECT_OK(queue.Schedule(&task));

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  EXPECT_EQ(batch1->size(), 8);
  queue.ProcessBatch(std::move(batch1));

  // Remainder 5 has no bs=4 cost recorded, so it falls back to PAD_UP.
  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  EXPECT_EQ(batch2->size(), 5);
  queue.ProcessBatch(std::move(batch2));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, BatchDownDoesNotSplitWhenLargeBatchSplittingDisabled) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  QueueOptions options = MakeBatchDownOptions({1, 2, 4, 8, 16});
  options.input_batch_size_limit = 16;
  options.enable_large_batch_splitting = false;
  FifoQueue<FakeTask> queue = MakeFifoQueue(options, &env);

  auto task = std::make_unique<FakeTask>(13);
  EXPECT_OK(queue.Schedule(&task));

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch = queue.ScheduleBatch();
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->size(), 13);
  queue.ProcessBatch(std::move(batch));
  EXPECT_TRUE(queue.IsEmpty());
}

TEST(FifoQueueTest, BatchDownRestoresTasksOnSplitFailure) {
  test_util::FakeClockEnv env(tsl::Env::Default());
  QueueOptions options = MakeBatchDownOptions();
  options.split_input_task_func =
      [](std::unique_ptr<FakeTask>*, int, int,
         std::vector<std::unique_ptr<FakeTask>>*) {
        return absl::InternalError("Simulated split failure");
      };
  FifoQueue<FakeTask> queue = MakeFifoQueue(options, &env);

  // Case 1: Multi-task batch where cut lands inside middle task.
  uint64_t t0 = env.NowMicros();
  for (const auto& [size, id] :
       std::vector<std::pair<size_t, int>>{{3, 0}, {7, 1}, {3, 2}}) {
    auto task = std::make_unique<FakeTask>(
        size, tsl::criticality::Criticality::kCritical, id);
    EXPECT_OK(queue.Schedule(&task));
  }

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch1 = queue.ScheduleBatch();
  ASSERT_NE(batch1, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch1),
              ElementsAre(Pair(0, 3), Pair(1, 7), Pair(2, 3)));
  EXPECT_EQ(batch1->EarliestTaskStartTime(), t0);
  queue.ProcessBatch(std::move(batch1));
  EXPECT_TRUE(queue.IsEmpty());

  // Case 2: Single-task batch that temporarily empties before failing split.
  uint64_t t1 = env.NowMicros();
  auto single_task = std::make_unique<FakeTask>(
      13, tsl::criticality::Criticality::kCritical, /*id=*/10);
  EXPECT_OK(queue.Schedule(&single_task));

  env.AdvanceByMicroseconds(5001);
  std::unique_ptr<Batch<FakeTask>> batch2 = queue.ScheduleBatch();
  ASSERT_NE(batch2, nullptr);
  EXPECT_THAT(BatchIdSizes(*batch2), ElementsAre(Pair(10, 13)));
  EXPECT_EQ(batch2->EarliestTaskStartTime(), t1);
  queue.ProcessBatch(std::move(batch2));
  EXPECT_TRUE(queue.IsEmpty());
}

}  // namespace
}  // namespace internal
}  // namespace xla_serving
