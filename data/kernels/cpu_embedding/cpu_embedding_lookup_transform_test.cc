// Copyright 2026 Google LLC
// Copyright 2026 Arm Ltd. and affiliates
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

#include "data/kernels/cpu_embedding/cpu_embedding_lookup_transform.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/algorithm/container.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "data/cpu_embedding/cc/array.h"  // from @xla_serving
#include "data/cpu_embedding/cc/cpu_embedding_engine.h"  // from @xla_serving
#include "data/cpu_embedding/cc/embedding_table.h"  // from @xla_serving
#include "data/cpu_embedding/cc/feature_spec.h"  // from @xla_serving
#include "data/kernels/cpu_embedding/cpu_embedding_resource.h"  // from @xla_serving
#include "data/processor/cc/api/shape.h"  // from @xla_serving
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving
#include "data/processor/cc/api/value.h"  // from @xla_serving
#include "data/processor/cc/core/transform.h"  // from @xla_serving
#include "data/resource_manager/cc/asset.h"  // from @xla_serving
#include "data/resource_manager/cc/resource.h"  // from @xla_serving
#include "data/test_utils/shape.h"  // from @xla_serving
#include "data/test_utils/status_macros.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla

namespace xla_serving::data {
namespace composite {
namespace {

using ::xla_serving::data::test_utils::PartialShapeOrDie;
using ::testing::ElementsAre;
using ::testing::FloatEq;

class TestCpuEmbeddingEngineResource : public CpuEmbeddingEngineResource {
 public:
  using CpuEmbeddingEngineResource::CpuEmbeddingEngineResource;

  void RegisterEmbeddingDim(absl::string_view feature_name,
                            int32_t embedding_dim) {
    feature_to_embedding_dim_[std::string(feature_name)] = embedding_dim;
  }
};

// Propagates the signature of `transform` for `num_features` ids specs of shape
// `ids_shape`, and returns the output specs.
absl::StatusOr<api::ShapeInferenceValue::SpecList> PropagateIdsShape(
    const CpuEmbeddingLookupTransform& transform, size_t num_features,
    const api::PartialShape& ids_shape) {
  const std::vector<api::ShapeInferenceValue> inputs = {
      api::ShapeInferenceValue::SpecList(
          num_features,
          api::HostBufferSpec{xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                              ids_shape}),
      api::ShapeInferenceValue::SpecList(),
      api::ShapeInferenceValue::SpecList(),
  };
  api::ShapeInferenceContext context;
  context.inputs = inputs;
  if (absl::Status status = transform.PropagateSignature(context);
      !status.ok()) {
    return status;
  }
  if (context.outputs.size() != 1 || !context.outputs[0].IsSpecList()) {
    return absl::InternalError("Expected a single list of specs as output.");
  }
  return context.outputs[0].spec_list();
}

TEST(CpuEmbeddingLookupTransformTest, Execute) {
  // 1. Setup Resource and Engine
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  // Create a 2x3 table:
  // [[1.0, 2.0, 3.0],
  //  [4.0, 5.0, 6.0]]
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));

  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  // 2. Setup Transform
  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"}));

  // 3. Prepare Inputs
  std::vector<int64_t> ids_vec = {0, 0, 1};
  std::vector<int32_t> rp_vec = {0, 1, 3};
  std::vector<float> w_vec = {1.0, 0.5, 0.5};

  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                         xla::ifrt::Shape({3}));
  absl::c_copy(ids_vec, reinterpret_cast<int64_t*>(ids_hb.base()));

  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({3}));
  absl::c_copy(rp_vec, reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer w_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                       xla::ifrt::Shape({3}));
  absl::c_copy(w_vec, reinterpret_cast<float*>(w_hb.base()));

  std::vector<api::Value> inputs;
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(w_hb)}));

  api::ExecuteContext context;
  context.inputs = inputs;

  // 4. Execute
  EXPECT_OK(transform->Execute(context));

  // 5. Verify Outputs
  ASSERT_EQ(context.outputs.size(), 1);
  auto out_vector = context.outputs[0].Get<std::vector<xla_serving::HostBuffer>>();
  ASSERT_EQ(out_vector.size(), 1);
  xla_serving::HostBuffer out_hb = out_vector[0];
  EXPECT_EQ(out_hb.dtype().kind(), xla::ifrt::DType::Kind::kF32);
  EXPECT_EQ(out_hb.shape(), xla::ifrt::Shape({2, 3}));

  const float* out_data = reinterpret_cast<const float*>(out_hb.base());
  std::vector<float> output_vec(out_data, out_data + 6);

  // Expected output (BatchSize=2, EmbeddingDim=3):
  // Row 0: 1.0 * [1.0, 2.0, 3.0] = [1.0, 2.0, 3.0]
  // Row 1: 0.5 * [1.0, 2.0, 3.0] + 0.5 * [4.0, 5.0, 6.0] = [2.5, 3.5, 4.5]
  EXPECT_THAT(output_vec,
              ElementsAre(FloatEq(1.0), FloatEq(2.0), FloatEq(3.0),
                          FloatEq(2.5), FloatEq(3.5), FloatEq(4.5)));
}

TEST(CpuEmbeddingLookupTransformTest, DenseExecute) {
  // 1. Setup Resource and Engine
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  // Create a 2x3 table
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  // 2. Setup Transform with dense_lookup = true
  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  // 3. Prepare Inputs: 2D ID tensor of shape [2, 2] (batch_size=2, valency=2)
  // Row 0: look up IDs [0, 1]
  // Row 1: look up IDs [1, 0]
  std::vector<int32_t> ids_vec = {0, 1, 1, 0};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2, 2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<api::Value> dense_inputs;
  dense_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));

  api::ExecuteContext context;
  context.inputs = dense_inputs;

  // 4. Execute
  EXPECT_OK(transform->Execute(context));

  // 5. Verify Outputs
  ASSERT_EQ(context.outputs.size(), 1);
  auto out_vector = context.outputs[0].Get<std::vector<xla_serving::HostBuffer>>();
  ASSERT_EQ(out_vector.size(), 1);
  xla_serving::HostBuffer out_hb = out_vector[0];
  EXPECT_EQ(out_hb.dtype().kind(), xla::ifrt::DType::Kind::kF32);
  EXPECT_EQ(out_hb.shape(), xla::ifrt::Shape({2, 3}));

  const float* out_data = reinterpret_cast<const float*>(out_hb.base());
  std::vector<float> output_vec(out_data, out_data + 6);

  // Expected output with SUM combiner (default for table):
  // Row 0: [1.0, 2.0, 3.0] + [4.0, 5.0, 6.0] = [5.0, 7.0, 9.0]
  // Row 1: [4.0, 5.0, 6.0] + [1.0, 2.0, 3.0] = [5.0, 7.0, 9.0]
  EXPECT_THAT(output_vec,
              ElementsAre(FloatEq(5.0), FloatEq(7.0), FloatEq(9.0),
                          FloatEq(5.0), FloatEq(7.0), FloatEq(9.0)));
}

// Covers grouped lookup across heterogeneous embedding dimensions.
TEST(CpuEmbeddingLookupTransformTest, MultiLookupSuccess) {
  // 1. Setup JCE Engine with 2 tables
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> tableA_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape shapeA({2, 3});
  auto arrayA = cpu_embedding::Array(
      absl::MakeConstSpan(tableA_data.data(), tableA_data.size()), shapeA);
  ASSERT_OK_AND_ASSIGN(auto tableA,
                       cpu_embedding::EmbeddingTable::Create(
                           "tableA", std::move(arrayA),
                           cpu_embedding::EmbeddingTable::CombineMode::kMean));
  EXPECT_OK(engine->AddLocalTable("tableA", std::move(tableA)));

  std::vector<float> tableB_data = {7.0, 8.0, 9.0, 10.0};
  cpu_embedding::Shape shapeB({2, 2});
  auto arrayB = cpu_embedding::Array(
      absl::MakeConstSpan(tableB_data.data(), tableB_data.size()), shapeB);
  ASSERT_OK_AND_ASSIGN(auto tableB,
                       cpu_embedding::EmbeddingTable::Create(
                           "tableB", std::move(arrayB),
                           cpu_embedding::EmbeddingTable::CombineMode::kMean));
  EXPECT_OK(engine->AddLocalTable("tableB", std::move(tableB)));

  cpu_embedding::FeatureSpec specA;
  specA.name = "tableA";
  specA.table_name = "tableA";
  EXPECT_OK(engine->RegisterFeatureSpec(specA));

  cpu_embedding::FeatureSpec specB;
  specB.name = "tableB";
  specB.table_name = "tableB";
  EXPECT_OK(engine->RegisterFeatureSpec(specB));

  resource->RegisterEmbeddingDim("tableA", 3);
  resource->RegisterEmbeddingDim("tableB", 2);
  // 2. Setup Transform with 2 features
  ASSERT_OK_AND_ASSIGN(auto transform, CpuEmbeddingLookupTransform::Create(
                                           resource, std::vector<std::string>{
                                                         "tableA", "tableB"}));

  // Verify per-feature dimensions in the grouped signature.
  auto specs = [](xla::ifrt::DType::Kind kind) {
    return api::ShapeInferenceValue::SpecList(
        2, api::HostBufferSpec{xla::ifrt::DType(kind),
                               PartialShapeOrDie({api::Dim::Unknown()})});
  };
  std::vector<api::ShapeInferenceValue> shape_inputs = {
      api::ShapeInferenceValue(specs(xla::ifrt::DType::Kind::kS64)),
      api::ShapeInferenceValue(specs(xla::ifrt::DType::Kind::kS32)),
      api::ShapeInferenceValue(specs(xla::ifrt::DType::Kind::kF32)),
  };
  api::ShapeInferenceContext shape_context;
  shape_context.inputs = shape_inputs;
  ASSERT_OK(transform->PropagateSignature(shape_context));
  ASSERT_EQ(shape_context.outputs.size(), 1);
  ASSERT_TRUE(shape_context.outputs[0].IsSpecList());
  const auto& output_specs = shape_context.outputs[0].spec_list();
  ASSERT_EQ(output_specs.size(), 2);
  EXPECT_EQ(output_specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(3)}));
  EXPECT_EQ(output_specs[1].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(2)}));

  // 3. Prepare Inputs
  // Table A inputs
  std::vector<int64_t> idsA = {0, 0, 1};
  std::vector<int32_t> rpA = {0, 1, 3};
  std::vector<float> wA = {1.0, 0.5, 0.5};

  xla_serving::HostBuffer hb_idsA(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                          xla::ifrt::Shape({3}));
  absl::c_copy(idsA, reinterpret_cast<int64_t*>(hb_idsA.base()));

  xla_serving::HostBuffer hb_rpA(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({3}));
  absl::c_copy(rpA, reinterpret_cast<int32_t*>(hb_rpA.base()));

  xla_serving::HostBuffer hb_wA(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                        xla::ifrt::Shape({3}));
  absl::c_copy(wA, reinterpret_cast<float*>(hb_wA.base()));

  // Table B inputs
  std::vector<int64_t> idsB = {1, 1};
  std::vector<int32_t> rpB = {0, 2};
  std::vector<float> wB = {0.5, 0.5};

  xla_serving::HostBuffer hb_idsB(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                          xla::ifrt::Shape({2}));
  absl::c_copy(idsB, reinterpret_cast<int64_t*>(hb_idsB.base()));

  xla_serving::HostBuffer hb_rpB(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(rpB, reinterpret_cast<int32_t*>(hb_rpB.base()));

  xla_serving::HostBuffer hb_wB(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                        xla::ifrt::Shape({2}));
  absl::c_copy(wB, reinterpret_cast<float*>(hb_wB.base()));

  std::vector<api::Value> inputs;
  inputs.push_back(api::Value(
      std::vector<xla_serving::HostBuffer>{std::move(hb_idsA), std::move(hb_idsB)}));
  inputs.push_back(api::Value(
      std::vector<xla_serving::HostBuffer>{std::move(hb_rpA), std::move(hb_rpB)}));
  inputs.push_back(api::Value(
      std::vector<xla_serving::HostBuffer>{std::move(hb_wA), std::move(hb_wB)}));

  api::ExecuteContext context;
  context.inputs = std::move(inputs);

  // 4. Execute
  EXPECT_OK(transform->Execute(context));
  ASSERT_EQ(context.outputs.size(), 1);
  auto out_vector = context.outputs[0].Get<std::vector<xla_serving::HostBuffer>>();
  ASSERT_EQ(out_vector.size(), 2);

  // 5. Verify Table A Output
  xla_serving::HostBuffer outA = std::move(out_vector[0]);
  EXPECT_EQ(outA.shape(), xla::ifrt::Shape({2, 3}));
  const float* dataA = reinterpret_cast<const float*>(outA.base());
  std::vector<float> vecA(dataA, dataA + 6);
  EXPECT_THAT(vecA, ElementsAre(FloatEq(1.0), FloatEq(2.0), FloatEq(3.0),
                                FloatEq(2.5), FloatEq(3.5), FloatEq(4.5)));

  // 6. Verify Table B Output
  xla_serving::HostBuffer outB = std::move(out_vector[1]);
  EXPECT_EQ(outB.shape(), xla::ifrt::Shape({1, 2}));
  const float* dataB = reinterpret_cast<const float*>(outB.base());
  std::vector<float> vecB(dataB, dataB + 2);
  EXPECT_THAT(vecB, ElementsAre(FloatEq(9.0), FloatEq(10.0)));
}

TEST(CpuEmbeddingLookupTransformTest, ScalarRowPointersFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"}));

  std::vector<int64_t> ids_vec = {0};
  std::vector<float> w_vec = {1.0};

  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                         xla::ifrt::Shape({1}));
  absl::c_copy(ids_vec, reinterpret_cast<int64_t*>(ids_hb.base()));

  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({}));
  int32_t rp_val = 0;
  absl::c_copy(absl::MakeConstSpan(&rp_val, 1),
               reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer w_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                       xla::ifrt::Shape({1}));
  absl::c_copy(w_vec, reinterpret_cast<float*>(w_hb.base()));

  std::vector<api::Value> inputs;
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(w_hb)}));

  api::ExecuteContext context;
  context.inputs = inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr(
                  "row_pointers HostBuffer must be at least 1D (got scalar)."));
}

TEST(CpuEmbeddingLookupTransformTest, DuplicateFeaturesFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");

  auto transform_or = CpuEmbeddingLookupTransform::Create(
      resource, std::vector<std::string>{"feature1", "feature1"});
  EXPECT_FALSE(transform_or.ok());
}

TEST(CpuEmbeddingLookupTransformTest, DuplicateOutputsFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");

  auto transform_or = CpuEmbeddingLookupTransform::Create(
      resource, std::vector<std::string>{"feature1", "feature2"},
      /*dense_lookup=*/false, std::vector<std::string>{"out1", "out1"});
  EXPECT_FALSE(transform_or.ok());
}

TEST(CpuEmbeddingLookupTransformTest, OutputFeatureNamesSizeMismatchFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");

  auto transform_or = CpuEmbeddingLookupTransform::Create(
      resource, std::vector<std::string>{"feature1", "feature2"},
      /*dense_lookup=*/false, std::vector<std::string>{"out1"});
  EXPECT_FALSE(transform_or.ok());
}

TEST(CpuEmbeddingLookupTransformTest, NonMonotonicRowPointersFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  std::vector<int64_t> ids_vec = {0, 0, 1};
  std::vector<int32_t> rp_vec = {0, 2, 1};
  std::vector<float> w_vec = {1.0, 0.5, 0.5};

  auto allocator = [](size_t size) {
    static std::vector<float> alloc_buffer;
    alloc_buffer.resize(size);
    return absl::MakeSpan(alloc_buffer);
  };

  EXPECT_THAT(engine->Execute<float>({
                  .feature_name = "feature1",
                  .embedding_ids = ids_vec,
                  .row_pointers = rp_vec,
                  .weights = w_vec,
                  .output_allocator = allocator,
              }),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Row pointers must be monotonic.")));
}

TEST(CpuEmbeddingLookupTransformTest, NegativeRowPointersFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  std::vector<int64_t> ids_vec = {0, 0, 1};
  std::vector<int32_t> rp_vec = {-1, 1, 3};
  std::vector<float> w_vec = {1.0, 0.5, 0.5};

  auto allocator = [](size_t size) {
    static std::vector<float> alloc_buffer;
    alloc_buffer.resize(size);
    return absl::MakeSpan(alloc_buffer);
  };

  EXPECT_THAT(engine->Execute<float>({
                  .feature_name = "feature1",
                  .embedding_ids = ids_vec,
                  .row_pointers = rp_vec,
                  .weights = w_vec,
                  .output_allocator = allocator,
              }),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Row pointers must be non-negative.")));
}

TEST(CpuEmbeddingLookupTransformTest, OutOfBoundsRowPointersFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  std::vector<int64_t> ids_vec = {0, 0, 1};
  std::vector<int32_t> rp_vec = {0, 1, 4};
  std::vector<float> w_vec = {1.0, 0.5, 0.5, 0.5};

  auto allocator = [](size_t size) {
    static std::vector<float> alloc_buffer;
    alloc_buffer.resize(size);
    return absl::MakeSpan(alloc_buffer);
  };

  EXPECT_THAT(
      engine->Execute<float>({
          .feature_name = "feature1",
          .embedding_ids = ids_vec,
          .row_pointers = rp_vec,
          .weights = w_vec,
          .output_allocator = allocator,
      }),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "Final element of row pointers exceeds embedding IDs size.")));
}

TEST(CpuEmbeddingLookupTransformTest, WeightsSizeMismatchFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  cpu_embedding::Shape table_shape({2, 3});
  auto table_array =
      cpu_embedding::Array(absl::MakeConstSpan(table_data), table_shape);
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  std::vector<int64_t> ids_vec = {0, 0, 1};
  std::vector<int32_t> rp_vec = {0, 1, 3};
  std::vector<float> w_vec = {1.0, 0.5};

  auto allocator = [](size_t size) {
    static std::vector<float> alloc_buffer;
    alloc_buffer.resize(size);
    return absl::MakeSpan(alloc_buffer);
  };

  EXPECT_THAT(
      engine->Execute<float>({
          .feature_name = "feature1",
          .embedding_ids = ids_vec,
          .row_pointers = rp_vec,
          .weights = w_vec,
          .output_allocator = allocator,
      }),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "Weights size is less than the final element of row pointers.")));
}

TEST(CpuEmbeddingLookupTransformTest, DenseExecuteIntegerOverflowFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  resource->RegisterEmbeddingDim("feature1", 2000);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  void* dummy_ptr = reinterpret_cast<void*>(0x100000000);
  xla_serving::HostBuffer ids_hb(
      dummy_ptr, xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
      xla::ifrt::Shape({2000000, 2000}), std::nullopt, nullptr);

  std::vector<api::Value> dense_inputs;
  dense_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));

  api::ExecuteContext context;
  context.inputs = dense_inputs;

  EXPECT_THAT(transform->Execute(context),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Batch volume (batch_size * valency) "
                                     "exceeds INT32_MAX bounds.")));
}

TEST(CpuEmbeddingLookupTransformTest, DenseExecuteBatchSizeOverflowFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  resource->RegisterEmbeddingDim("feature1", 1);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  void* dummy_ptr = reinterpret_cast<void*>(0x100000000);
  xla_serving::HostBuffer ids_hb(
      dummy_ptr, xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
      xla::ifrt::Shape({2147483648LL, 1}), std::nullopt, nullptr);

  std::vector<api::Value> dense_inputs;
  dense_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  dense_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));

  api::ExecuteContext context;
  context.inputs = dense_inputs;

  EXPECT_THAT(transform->Execute(context),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Batch size exceeds INT32_MAX bounds.")));
}

TEST(CpuEmbeddingLookupTransformTest, ExecuteMissingInputsReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({1, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  api::ExecuteContext context;
  context.inputs = {};  // Missing inputs

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      std::string(status.message()),
      testing::HasSubstr(
          "Expected 3 input(s) when calling Execute, but got 0 instead."));
}

TEST(CpuEmbeddingLookupTransformTest, ExecuteInvalidIdTypeReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({1, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  // 3. Prepare Inputs: 1D ID tensor with FLOAT data!
  std::vector<float> ids_vec = {0.0};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                         xla::ifrt::Shape({1, 1}));
  absl::c_copy(ids_vec, reinterpret_cast<float*>(ids_hb.base()));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr("Embedding IDs must be int32 or int64."));
}
TEST(CpuEmbeddingLookupTransformTest,
     ExecuteInvalidRowPointersSizeReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  std::vector<int32_t> ids_vec = {0, 1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<int32_t> rp_vec = {0};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({1}));
  absl::c_copy(rp_vec, reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer weights_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                             xla::ifrt::Shape({0}));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(weights_hb)}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      std::string(status.message()),
      testing::HasSubstr("Row pointers must have at least 2 elements."));
}

TEST(CpuEmbeddingLookupTransformTest,
     ExecuteInvalidRowPointersFirstElementReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  std::vector<int32_t> ids_vec = {0, 1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<int32_t> rp_vec = {1, 2};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({2}));
  absl::c_copy(rp_vec, reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer weights_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                             xla::ifrt::Shape({0}));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(weights_hb)}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr("First element of row pointers must be 0."));
}

TEST(CpuEmbeddingLookupTransformTest,
     ExecuteInvalidRowPointersLastElementReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  std::vector<int32_t> ids_vec = {0, 1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<int32_t> rp_vec = {0, 3};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({2}));
  absl::c_copy(rp_vec, reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer weights_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                             xla::ifrt::Shape({0}));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(weights_hb)}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      std::string(status.message()),
      testing::HasSubstr("does not match last element of row pointers"));
}

TEST(CpuEmbeddingLookupTransformTest, ExecuteRowPointersNotSortedReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  std::vector<int32_t> ids_vec = {0, 1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<int32_t> rp_vec_unsorted = {0, 3, 2};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({3}));
  absl::c_copy(rp_vec_unsorted, reinterpret_cast<int32_t*>(rp_hb.base()));

  xla_serving::HostBuffer weights_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                             xla::ifrt::Shape({0}));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(weights_hb)}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()), testing::HasSubstr("monotonic"));
}

TEST(CpuEmbeddingLookupTransformTest, ExecuteWeightsSizeMismatchReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  std::vector<int32_t> ids_vec = {0, 1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<int32_t> rp_vec = {0, 2};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                        xla::ifrt::Shape({2}));
  absl::c_copy(rp_vec, reinterpret_cast<int32_t*>(rp_hb.base()));

  std::vector<float> weights_vec = {1.0f, 1.0f, 1.0f};
  xla_serving::HostBuffer weights_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                             xla::ifrt::Shape({3}));
  absl::c_copy(weights_vec, reinterpret_cast<float*>(weights_hb.base()));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(weights_hb)}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      std::string(status.message()),
      testing::HasSubstr("Weights size (3) does not match expected size (2)"));
}
TEST(CpuEmbeddingLookupTransformTest, ExecuteNegativeEmbeddingIdReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  std::vector<int32_t> ids_vec = {-1};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({1, 1}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr("is out of bounds [0, 2)"));
}

TEST(CpuEmbeddingLookupTransformTest,
     ExecuteOutOfRangeEmbeddingIdReturnsError) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();
  std::vector<float> table_data = {1.0, 2.0, 3.0, 4.0};
  auto table_array = cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                          cpu_embedding::Shape({2, 2}));
  ASSERT_OK_AND_ASSIGN(auto table, cpu_embedding::EmbeddingTable::Create(
                                       "table1", std::move(table_array)));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  std::vector<int32_t> ids_vec = {2};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({1, 1}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  std::vector<api::Value> test_inputs;
  test_inputs.push_back(
      api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  test_inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));
  api::ExecuteContext context;
  context.inputs = test_inputs;

  auto status = transform->Execute(context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr("is out of bounds [0, 2)"));
}

TEST(CpuEmbeddingLookupTransformTest,
     PropagateSignatureReadsNulloptOutputShapeSizeAsUnknown) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      CpuEmbeddingLookupTransform::Create(
          resource, std::vector<std::string>{"feature1", "feature2"},
          /*dense_lookup=*/false, /*output_feature_names=*/{},
          /*embedding_dim=*/128,
          /*output_shapes=*/{{std::nullopt, 4}, {2, 5}}));

  ASSERT_OK_AND_ASSIGN(
      auto specs, PropagateIdsShape(*transform, /*num_features=*/2,
                                    PartialShapeOrDie({api::Dim::Unknown()})));
  ASSERT_EQ(specs.size(), 2);
  EXPECT_EQ(specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(4)}));
  EXPECT_EQ(specs[1].shape, xla::ifrt::Shape({2, 5}));
}

TEST(CpuEmbeddingLookupTransformTest, CreateRejectsNegativeOutputShapeSize) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  for (int64_t bad_dim : {-1, -2}) {
    EXPECT_THAT(
        CpuEmbeddingLookupTransform::Create(
            resource, std::vector<std::string>{"feature1"},
            /*dense_lookup=*/false, /*output_feature_names=*/{},
            /*embedding_dim=*/128, /*output_shapes=*/{{bad_dim, 4}}),
        absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(CpuEmbeddingLookupTransformTest, PropagateSignatureForwardsIdsDim1) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  resource->RegisterEmbeddingDim("feature1", 3);
  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"}));

  // An unknown dimension 1 of the ids is forwarded as is.
  ASSERT_OK_AND_ASSIGN(
      auto specs, PropagateIdsShape(*transform, /*num_features=*/1,
                                    PartialShapeOrDie({api::Dim::Static(4),
                                                       api::Dim::Unknown()})));
  ASSERT_EQ(specs.size(), 1);
  EXPECT_EQ(specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Unknown(),
                               api::Dim::Static(3)}));

  // So is a known one.
  ASSERT_OK_AND_ASSIGN(specs, PropagateIdsShape(*transform, /*num_features=*/1,
                                                xla::ifrt::Shape({4, 7})));
  ASSERT_EQ(specs.size(), 1);
  EXPECT_EQ(specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(7),
                               api::Dim::Static(3)}));
}

TEST(CpuEmbeddingLookupTransformTest,
     DensePropagateSignatureForwardsIdsDim1OfRank3Ids) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  resource->RegisterEmbeddingDim("feature1", 3);
  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  // Dense rank 2 ids are [batch, valency]: the valency is not forwarded.
  ASSERT_OK_AND_ASSIGN(auto specs,
                       PropagateIdsShape(*transform, /*num_features=*/1,
                                         xla::ifrt::Shape({4, 7})));
  ASSERT_EQ(specs.size(), 1);
  EXPECT_EQ(specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(3)}));

  ASSERT_OK_AND_ASSIGN(
      specs, PropagateIdsShape(
                 *transform, /*num_features=*/1,
                 PartialShapeOrDie({api::Dim::Static(4), api::Dim::Unknown(),
                                    api::Dim::Static(2)})));
  ASSERT_EQ(specs.size(), 1);
  EXPECT_EQ(specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Unknown(),
                               api::Dim::Static(3)}));
}

TEST(CpuEmbeddingLookupTransformTest,
     Int64RowPointersUnweightedWithEmptyTrailingRows) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  ASSERT_OK_AND_ASSIGN(
      auto table,
      cpu_embedding::EmbeddingTable::Create(
          "table1",
          cpu_embedding::Array(absl::MakeConstSpan(table_data),
                               cpu_embedding::Shape({2, 3})),
          cpu_embedding::EmbeddingTable::CombineMode::kSum));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  // Batch of 4 rows:
  // Row 0: [0, 1] -> [5, 7, 9]
  // Row 1: [1]    -> [4, 5, 6]
  // Row 2: [] (PAD_UP empty row) -> [0, 0, 0]
  // Row 3: [] (PAD_UP empty row) -> [0, 0, 0]
  std::vector<int32_t> ids_vec = {0, 1, 1};
  std::vector<int64_t> rp_vec = {0, 2, 3, 3, 3};

  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({3}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                        xla::ifrt::Shape({5}));
  absl::c_copy(rp_vec, reinterpret_cast<int64_t*>(rp_hb.base()));

  std::vector<api::Value> inputs;
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(ids_hb)}));
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{std::move(rp_hb)}));
  // Empty weights vector for unweighted CSR lookup.
  inputs.push_back(api::Value(std::vector<xla_serving::HostBuffer>{}));

  api::ExecuteContext context;
  context.inputs = inputs;
  ASSERT_OK(transform->Execute(context));

  ASSERT_EQ(context.outputs.size(), 1);
  auto out_vector = context.outputs[0].Get<std::vector<xla_serving::HostBuffer>>();
  ASSERT_EQ(out_vector.size(), 1);
  EXPECT_EQ(out_vector[0].shape(), xla::ifrt::Shape({4, 3}));
  const float* out_data = reinterpret_cast<const float*>(out_vector[0].base());
  std::vector<float> output_vec(out_data, out_data + 12);
  EXPECT_THAT(output_vec,
              ElementsAre(FloatEq(5.0f), FloatEq(7.0f), FloatEq(9.0f),
                          FloatEq(4.0f), FloatEq(5.0f), FloatEq(6.0f),
                          FloatEq(0.0f), FloatEq(0.0f), FloatEq(0.0f),
                          FloatEq(0.0f), FloatEq(0.0f), FloatEq(0.0f)));
}

TEST(CpuEmbeddingLookupTransformTest, Int64RowPointersAllEmptyBatch) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      auto table,
      cpu_embedding::EmbeddingTable::Create(
          "table1",
          cpu_embedding::Array(absl::MakeConstSpan(table_data),
                               cpu_embedding::Shape({1, 2})),
          cpu_embedding::EmbeddingTable::CombineMode::kMean));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({0}));
  std::vector<int64_t> rp_vec = {0, 0, 0};
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                        xla::ifrt::Shape({3}));
  absl::c_copy(rp_vec, reinterpret_cast<int64_t*>(rp_hb.base()));

  ASSERT_OK_AND_ASSIGN(
      auto outputs,
      (*transform)({std::move(ids_hb)}, {std::move(rp_hb)}, /*weights=*/{}));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_EQ(outputs[0].shape(), xla::ifrt::Shape({2, 2}));
  const float* out_data = reinterpret_cast<const float*>(outputs[0].base());
  EXPECT_THAT(std::vector<float>(out_data, out_data + 4),
              ElementsAre(FloatEq(0.0f), FloatEq(0.0f), FloatEq(0.0f),
                          FloatEq(0.0f)));
}

TEST(CpuEmbeddingLookupTransformTest, Int64RowPointersOutOfRangeFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      auto table,
      cpu_embedding::EmbeddingTable::Create(
          "table1",
          cpu_embedding::Array(absl::MakeConstSpan(table_data),
                               cpu_embedding::Shape({1, 2}))));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/false));

  // Negative int64 row pointer fails.
  {
    std::vector<int32_t> ids_vec = {0};
    xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                           xla::ifrt::Shape({1}));
    absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

    std::vector<int64_t> rp_vec = {0, -1, 1};
    xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                          xla::ifrt::Shape({3}));
    absl::c_copy(rp_vec, reinterpret_cast<int64_t*>(rp_hb.base()));

    EXPECT_THAT((*transform)({std::move(ids_hb)}, {std::move(rp_hb)}, {}),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("out of int32 range")));
  }

  // Overflow (> INT32_MAX) int64 row pointer fails.
  {
    std::vector<int32_t> ids_vec = {0};
    xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                           xla::ifrt::Shape({1}));
    absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));

    const int64_t overflow_val =
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    std::vector<int64_t> rp_vec = {0, overflow_val};
    xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                          xla::ifrt::Shape({2}));
    absl::c_copy(rp_vec, reinterpret_cast<int64_t*>(rp_hb.base()));

    EXPECT_THAT((*transform)({std::move(ids_hb)}, {std::move(rp_hb)}, {}),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("out of int32 range")));
  }
}

TEST(CpuEmbeddingLookupTransformTest, UnweightedCsrMultiTableSumMeanSqrtN) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {2.0f, 4.0f, 6.0f, 8.0f};
  auto register_table = [&](absl::string_view name,
                            cpu_embedding::EmbeddingTable::CombineMode mode) {
    auto table = cpu_embedding::EmbeddingTable::Create(
        std::string(name),
        cpu_embedding::Array(absl::MakeConstSpan(table_data),
                             cpu_embedding::Shape({2, 2})),
        mode);
    ASSERT_OK(table.status());
    ASSERT_OK(engine->AddLocalTable(std::string(name), std::move(*table)));
    cpu_embedding::FeatureSpec spec;
    spec.name = std::string(name);
    spec.table_name = std::string(name);
    ASSERT_OK(engine->RegisterFeatureSpec(spec));
    resource->RegisterEmbeddingDim(name, 2);
  };

  register_table("sum_feat", cpu_embedding::EmbeddingTable::CombineMode::kSum);
  register_table("mean_feat",
                 cpu_embedding::EmbeddingTable::CombineMode::kMean);
  register_table("sqrtn_feat",
                 cpu_embedding::EmbeddingTable::CombineMode::kSqrtN);

  ASSERT_OK_AND_ASSIGN(
      auto transform,
      CpuEmbeddingLookupTransform::Create(
          resource,
          std::vector<std::string>{"sum_feat", "mean_feat", "sqrtn_feat"},
          /*dense_lookup=*/false));

  auto make_ids = [](const std::vector<int32_t>& vals) {
    xla_serving::HostBuffer hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                       xla::ifrt::Shape({static_cast<int64_t>(vals.size())}));
    absl::c_copy(vals, reinterpret_cast<int32_t*>(hb.base()));
    return hb;
  };
  auto make_rp64 = [](const std::vector<int64_t>& vals) {
    xla_serving::HostBuffer hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                       xla::ifrt::Shape({static_cast<int64_t>(vals.size())}));
    absl::c_copy(vals, reinterpret_cast<int64_t*>(hb.base()));
    return hb;
  };

  // 4 elements in row 0 ({0, 0, 1, 1} -> sum=[16, 24], mean=[4, 6],
  // sqrt_n=[8, 12]), empty row 1 (-> [0, 0]).
  std::vector<int32_t> ids_vals = {0, 0, 1, 1};
  std::vector<int64_t> rp_vals = {0, 4, 4};

  ASSERT_OK_AND_ASSIGN(
      auto outputs,
      (*transform)({make_ids(ids_vals), make_ids(ids_vals), make_ids(ids_vals)},
                   {make_rp64(rp_vals), make_rp64(rp_vals), make_rp64(rp_vals)},
                   /*weights=*/{}));
  ASSERT_EQ(outputs.size(), 3);

  const float* sum_ptr = reinterpret_cast<const float*>(outputs[0].base());
  EXPECT_THAT(std::vector<float>(sum_ptr, sum_ptr + 4),
              ElementsAre(FloatEq(16.0f), FloatEq(24.0f), FloatEq(0.0f),
                          FloatEq(0.0f)));

  const float* mean_ptr = reinterpret_cast<const float*>(outputs[1].base());
  EXPECT_THAT(std::vector<float>(mean_ptr, mean_ptr + 4),
              ElementsAre(FloatEq(4.0f), FloatEq(6.0f), FloatEq(0.0f),
                          FloatEq(0.0f)));

  const float* sqrtn_ptr = reinterpret_cast<const float*>(outputs[2].base());
  EXPECT_THAT(std::vector<float>(sqrtn_ptr, sqrtn_ptr + 4),
              ElementsAre(FloatEq(8.0f), FloatEq(12.0f), FloatEq(0.0f),
                          FloatEq(0.0f)));
}

TEST(CpuEmbeddingLookupTransformTest, SparseWeightsBufferCountMismatchFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  ASSERT_OK_AND_ASSIGN(
      auto transform,
      CpuEmbeddingLookupTransform::Create(
          resource, std::vector<std::string>{"feat1", "feat2"},
          /*dense_lookup=*/false));

  xla_serving::HostBuffer ids1(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                       xla::ifrt::Shape({1}));
  xla_serving::HostBuffer ids2(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                       xla::ifrt::Shape({1}));
  xla_serving::HostBuffer rp1(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                      xla::ifrt::Shape({2}));
  xla_serving::HostBuffer rp2(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                      xla::ifrt::Shape({2}));
  xla_serving::HostBuffer w1(xla::ifrt::DType(xla::ifrt::DType::Kind::kF32),
                     xla::ifrt::Shape({1}));

  EXPECT_THAT(
      (*transform)({std::move(ids1), std::move(ids2)},
                   {std::move(rp1), std::move(rp2)}, {std::move(w1)}),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             testing::HasSubstr("expected 0 or 2 weights")));
}

TEST(CpuEmbeddingLookupTransformTest, DenseExecute1DUnivalentIds) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  ASSERT_OK_AND_ASSIGN(
      auto table,
      cpu_embedding::EmbeddingTable::Create(
          "table1",
          cpu_embedding::Array(absl::MakeConstSpan(table_data),
                               cpu_embedding::Shape({2, 3})),
          cpu_embedding::EmbeddingTable::CombineMode::kMean));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));

  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 3);

  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  // Signature propagation on 1D [B] and [Unknown] dense IDs.
  ASSERT_OK_AND_ASSIGN(
      auto static_specs,
      PropagateIdsShape(*transform, /*num_features=*/1, xla::ifrt::Shape({3})));
  ASSERT_EQ(static_specs.size(), 1);
  EXPECT_EQ(static_specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(3)}));

  ASSERT_OK_AND_ASSIGN(
      auto dynamic_specs,
      PropagateIdsShape(*transform, /*num_features=*/1,
                        PartialShapeOrDie({api::Dim::Unknown()})));
  ASSERT_EQ(dynamic_specs.size(), 1);
  EXPECT_EQ(dynamic_specs[0].shape,
            PartialShapeOrDie({api::Dim::Unknown(), api::Dim::Static(3)}));

  // Execute with 1D int32 IDs [3] including ID 0.
  std::vector<int32_t> ids_s32 = {0, 1, 0};
  xla_serving::HostBuffer hb_s32(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({3}));
  absl::c_copy(ids_s32, reinterpret_cast<int32_t*>(hb_s32.base()));

  ASSERT_OK_AND_ASSIGN(auto out_s32,
                       (*transform)({std::move(hb_s32)}, {}, {}));
  ASSERT_EQ(out_s32.size(), 1);
  EXPECT_EQ(out_s32[0].shape(), xla::ifrt::Shape({3, 3}));
  const float* ptr_s32 = reinterpret_cast<const float*>(out_s32[0].base());
  EXPECT_THAT(std::vector<float>(ptr_s32, ptr_s32 + 9),
              ElementsAre(FloatEq(1.0f), FloatEq(2.0f), FloatEq(3.0f),
                          FloatEq(4.0f), FloatEq(5.0f), FloatEq(6.0f),
                          FloatEq(1.0f), FloatEq(2.0f), FloatEq(3.0f)));

  // Execute with 1D int64 IDs [2].
  std::vector<int64_t> ids_s64 = {1, 0};
  xla_serving::HostBuffer hb_s64(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_s64, reinterpret_cast<int64_t*>(hb_s64.base()));

  ASSERT_OK_AND_ASSIGN(auto out_s64,
                       (*transform)({std::move(hb_s64)}, {}, {}));
  ASSERT_EQ(out_s64.size(), 1);
  EXPECT_EQ(out_s64[0].shape(), xla::ifrt::Shape({2, 3}));
  const float* ptr_s64 = reinterpret_cast<const float*>(out_s64[0].base());
  EXPECT_THAT(std::vector<float>(ptr_s64, ptr_s64 + 6),
              ElementsAre(FloatEq(4.0f), FloatEq(5.0f), FloatEq(6.0f),
                          FloatEq(1.0f), FloatEq(2.0f), FloatEq(3.0f)));
}

TEST(CpuEmbeddingLookupTransformTest, DenseExecuteInvalidRankFails) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  ASSERT_OK_AND_ASSIGN(auto transform,
                       CpuEmbeddingLookupTransform::Create(
                           resource, std::vector<std::string>{"feature1"},
                           /*dense_lookup=*/true));

  xla_serving::HostBuffer scalar_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                            xla::ifrt::Shape({}));
  *reinterpret_cast<int32_t*>(scalar_hb.base()) = 0;
  EXPECT_THAT((*transform)({std::move(scalar_hb)}, {}, {}),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("1D [batch_size] or 2D")));

  xla_serving::HostBuffer rank3_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                           xla::ifrt::Shape({1, 1, 1}));
  *reinterpret_cast<int32_t*>(rank3_hb.base()) = 0;
  EXPECT_THAT((*transform)({std::move(rank3_hb)}, {}, {}),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("1D [batch_size] or 2D")));
}

TEST(CpuEmbeddingLookupTransformTest,
     SparseEdgeCasesNullEmptyIdsUnalignedBuffersAndInt64Validation) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f, 10.0f, 20.0f};
  ASSERT_OK_AND_ASSIGN(auto table,
                       cpu_embedding::EmbeddingTable::Create(
                           "table1",
                           cpu_embedding::Array(absl::MakeConstSpan(table_data),
                                                cpu_embedding::Shape({2, 2})),
                           cpu_embedding::EmbeddingTable::CombineMode::kSum));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(
      auto transform,
      CpuEmbeddingLookupTransform::Create(
          resource, std::vector<std::string>{"feature1"},
          /*dense_lookup=*/false, std::vector<std::string>{"feature1_out"},
          /*embedding_dim=*/2));

  // Explicitly null-backed zero-element ids buffer succeeds with zero outputs.
  {
    xla_serving::HostBuffer null_empty_ids(nullptr,
                                   xla::ifrt::DType(xla::ifrt::DType::kS32),
                                   xla::ifrt::Shape({0}), nullptr);
    xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::kS64),
                          xla::ifrt::Shape({3}));
    auto rp = rp_hb.flat<int64_t>();
    rp(0) = 0;
    rp(1) = 0;
    rp(2) = 0;
    ASSERT_OK_AND_ASSIGN(
        auto out, (*transform)({std::move(null_empty_ids)}, {rp_hb}, {}));
    ASSERT_EQ(out.size(), 1);
    const float* p = reinterpret_cast<const float*>(out[0].base());
    EXPECT_THAT(std::vector<float>(p, p + 4),
                ElementsAre(FloatEq(0.0f), FloatEq(0.0f), FloatEq(0.0f),
                            FloatEq(0.0f)));
  }

  // Uninitialized row_pointers buffer fails cleanly with InvalidArgument.
  {
    xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({1}));
    ids_hb.flat<int32_t>()(0) = 0;
    EXPECT_THAT((*transform)({std::move(ids_hb)}, {xla_serving::HostBuffer()}, {}),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Weighted int64 CSR with element-aligned but non-Eigen-aligned buffers.
  {
    alignas(64) int32_t ids_storage[3] = {99, 0, 1};
    alignas(64) int64_t rp_storage[4] = {99, 0, 2, 2};
    alignas(64) float w_storage[3] = {99.0f, 2.0f, 0.5f};
    xla_serving::HostBuffer ids_hb(ids_storage + 1,
                           xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({2}), nullptr);
    xla_serving::HostBuffer rp_hb(rp_storage + 1,
                          xla::ifrt::DType(xla::ifrt::DType::kS64),
                          xla::ifrt::Shape({3}), nullptr);
    xla_serving::HostBuffer w_hb(w_storage + 1,
                         xla::ifrt::DType(xla::ifrt::DType::kF32),
                         xla::ifrt::Shape({2}), nullptr);
    ASSERT_OK_AND_ASSIGN(auto out,
                         (*transform)({std::move(ids_hb)}, {std::move(rp_hb)},
                                      {std::move(w_hb)}));
    ASSERT_EQ(out.size(), 1);
    const float* p = reinterpret_cast<const float*>(out[0].base());
    EXPECT_THAT(std::vector<float>(p, p + 4),
                ElementsAre(FloatEq(7.0f), FloatEq(14.0f), FloatEq(0.0f),
                            FloatEq(0.0f)));
  }

  // Non-monotonic int64 row pointers fail.
  {
    std::vector<int32_t> ids = {0, 1};
    std::vector<int64_t> bad_rp = {0, 2, 1, 2};
    xla_serving::HostBuffer ids_hb(ids.data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({2}), nullptr);
    xla_serving::HostBuffer rp_hb(bad_rp.data(),
                          xla::ifrt::DType(xla::ifrt::DType::kS64),
                          xla::ifrt::Shape({4}), nullptr);
    EXPECT_THAT((*transform)({std::move(ids_hb)}, {std::move(rp_hb)}, {}),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Endpoint-mismatched int64 row pointers (non-zero start and wrong end) fail.
  for (const std::vector<int64_t>& bad_rp :
       std::vector<std::vector<int64_t>>{{1, 2}, {0, 1}}) {
    std::vector<int32_t> ids = {0, 1};
    xla_serving::HostBuffer ids_hb(ids.data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({2}), nullptr);
    xla_serving::HostBuffer rp_hb(const_cast<int64_t*>(bad_rp.data()),
                          xla::ifrt::DType(xla::ifrt::DType::kS64),
                          xla::ifrt::Shape({2}), nullptr);
    EXPECT_THAT((*transform)({std::move(ids_hb)}, {std::move(rp_hb)}, {}),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(CpuEmbeddingLookupTransformTest, SerializationAndDeserialization) {
  auto resource = std::make_shared<TestCpuEmbeddingEngineResource>(
      "engine_res", std::vector<Asset>{}, "CpuEmbeddingEngineResource");
  auto* engine = resource->Get();

  std::vector<float> table_data = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_OK_AND_ASSIGN(
      auto table,
      cpu_embedding::EmbeddingTable::Create(
          "table1",
          cpu_embedding::Array(absl::MakeConstSpan(table_data),
                               cpu_embedding::Shape({2, 2})),
          cpu_embedding::EmbeddingTable::CombineMode::kSum));
  EXPECT_OK(engine->AddLocalTable("table1", std::move(table)));
  cpu_embedding::FeatureSpec spec;
  spec.name = "feature1";
  spec.table_name = "table1";
  EXPECT_OK(engine->RegisterFeatureSpec(spec));
  resource->RegisterEmbeddingDim("feature1", 2);

  ASSERT_OK_AND_ASSIGN(
      auto orig,
      CpuEmbeddingLookupTransform::Create(
          resource, std::vector<std::string>{"feature1"},
          /*dense_lookup=*/false, std::vector<std::string>{"feature1_out"},
          /*embedding_dim=*/2));

  ASSERT_OK_AND_ASSIGN(auto proto_config, orig->ToProto());
  EXPECT_EQ(proto_config.op_name(), "CpuEmbeddingLookupTransform");

  ASSERT_OK_AND_ASSIGN(
      auto deserialized_base,
      TransformBase::FromProto(proto_config, /*resources=*/{resource}));
  auto* deserialized =
      dynamic_cast<CpuEmbeddingLookupTransform*>(deserialized_base.get());
  ASSERT_NE(deserialized, nullptr);

  std::vector<int32_t> ids_vec = {0, 1};
  std::vector<int64_t> rp_vec = {0, 2};
  xla_serving::HostBuffer ids_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({2}));
  absl::c_copy(ids_vec, reinterpret_cast<int32_t*>(ids_hb.base()));
  xla_serving::HostBuffer rp_hb(xla::ifrt::DType(xla::ifrt::DType::Kind::kS64),
                        xla::ifrt::Shape({2}));
  absl::c_copy(rp_vec, reinterpret_cast<int64_t*>(rp_hb.base()));

  ASSERT_OK_AND_ASSIGN(
      auto outputs, (*deserialized)({std::move(ids_hb)}, {std::move(rp_hb)}, {}));
  ASSERT_EQ(outputs.size(), 1);
  const float* out_ptr = reinterpret_cast<const float*>(outputs[0].base());
  EXPECT_THAT(std::vector<float>(out_ptr, out_ptr + 2),
              ElementsAre(FloatEq(4.0f), FloatEq(6.0f)));
}
}  // namespace
}  // namespace composite
}  // namespace xla_serving::data
