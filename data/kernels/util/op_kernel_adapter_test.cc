/* Copyright 2026 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "data/kernels/util/op_kernel_adapter.h"  // from @xla_serving

#include "gtest/gtest.h"
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data::kernel::migration {
namespace {

using ::xla_serving::data::composite::api::ExecuteContext;

class TestKernel : public OpKernelAdapter {
 public:
  using OpKernelAdapter::allocate_output;

  static absl::Status TestOpRequires(bool cond) {
    OP_REQUIRES(cond, absl::InvalidArgumentError("condition failed"));
    return absl::OkStatus();
  }
};

TEST(OpKernelAdapterTest, OpRequiresMacro) {
  EXPECT_TRUE(TestKernel::TestOpRequires(true).ok());
  EXPECT_FALSE(TestKernel::TestOpRequires(false).ok());
}

TEST(OpKernelAdapterTest, AllocateOutput) {
  ExecuteContext ctx;
  absl::StatusOr<xla_serving::HostBuffer*> output = TestKernel::allocate_output(
      ctx, 0, xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
      xla::ifrt::Shape({5}));
  ASSERT_TRUE(output.ok());
  ASSERT_EQ(ctx.outputs.size(), 1);
  EXPECT_EQ(*output, &ctx.outputs[0].Get<xla_serving::HostBuffer>());
  EXPECT_EQ((*output)->shape(), xla::ifrt::Shape({5}));
  EXPECT_EQ((*output)->dtype().kind(), xla::ifrt::DType::Kind::kS64);
}

TEST(OpKernelAdapterTest, AllocateOutputBeyondCapacity) {
  ExecuteContext ctx;
  const int output_index = ctx.outputs.capacity();
  // Growing `outputs` past its capacity would reallocate it and leave the
  // pointers returned by earlier `allocate_output` calls dangling.
  EXPECT_DEBUG_DEATH(
      {
        auto output = TestKernel::allocate_output(
            ctx, output_index, xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
            xla::ifrt::Shape({1}));
        EXPECT_TRUE(output.ok());
      },
      "output_index");
}

}  // namespace
}  // namespace xla_serving::data::kernel::migration
