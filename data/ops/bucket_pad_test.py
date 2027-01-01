# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for BucketPadTransform and bucket_pad op."""

from unittest import mock

from absl.testing import absltest
import numpy as np

from data.kernels.bucket_pad import bucket_pad_transform_pb2
from data.kernels.bucket_pad import bucket_pad_transform_pybind
from data.ops import bucket_pad
from data.processor.cc.utils import default_value_pb2
from data.processor.python import composite_processor_pybind


class BucketPadOpTest(absltest.TestCase):

  def test_basic_bucket_pad(self):
    # Input shape: [2, 3] -> Buckets [4, 8, 16] -> Output: [2, 4]
    input_arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    output_buffer = bucket_pad.bucket_pad(
        host_buffer, target_dimensions=[4, 8, 16], axis=1
    )
    output_arr = np.from_dlpack(output_buffer)

    expected = np.array(
        [[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 0.0]], dtype=np.float32
    )
    np.testing.assert_array_equal(output_arr, expected)

  def test_exact_bucket_match(self):
    # Input shape: [2, 4] matching bucket 4
    input_arr = np.arange(8, dtype=np.int32).reshape(2, 4)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    output_buffer = bucket_pad.bucket_pad(
        host_buffer, target_dimensions=[4, 8, 16], axis=-1
    )
    output_arr = np.from_dlpack(output_buffer)

    np.testing.assert_array_equal(output_arr, input_arr)

  def test_custom_pad_value(self):
    input_arr = np.array([[7.0, 8.0]], dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    output_buffer = bucket_pad.bucket_pad(
        host_buffer, target_dimensions=[5], axis=1, pad_value=-1.0
    )
    output_arr = np.from_dlpack(output_buffer)

    expected = np.array([[7.0, 8.0, -1.0, -1.0, -1.0]], dtype=np.float32)
    np.testing.assert_array_equal(output_arr, expected)

  def test_zero_dim_rank3_all_empty_candidate_batch(self):
    # [B=2, C=0, M=3] -> [2, 4, 3] filled with pad_value.
    input_arr = np.empty((2, 0, 3), dtype=np.int32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    output_buffer = bucket_pad.bucket_pad(
        host_buffer, target_dimensions=[4, 8, 16], axis=1, pad_value=-1
    )
    output_arr = np.from_dlpack(output_buffer)

    expected = np.full((2, 4, 3), -1, dtype=np.int32)
    np.testing.assert_array_equal(output_arr, expected)

  def test_empty_batch_outer_dim_zero(self):
    # [B=0, C=0, M=3] -> [0, 4, 3].
    input_arr = np.empty((0, 0, 3), dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    output_buffer = bucket_pad.bucket_pad(
        host_buffer, target_dimensions=[4, 8], axis=1
    )
    output_arr = np.from_dlpack(output_buffer)
    self.assertEqual(output_arr.shape, (0, 4, 3))

  def test_inner_dim_zero(self):
    # [B=2, C=3, M=0] -> [2, 4, 0] and [2, 0, 0] -> [2, 4, 0].
    for shape in ((2, 3, 0), (2, 0, 0)):
      input_arr = np.empty(shape, dtype=np.float32)
      host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)
      output_buffer = bucket_pad.bucket_pad(
          host_buffer, target_dimensions=[4, 8], axis=1
      )
      output_arr = np.from_dlpack(output_buffer)
      self.assertEqual(output_arr.shape, (2, 4, 0))

  def test_dynamic_partial_shape_with_zero_dim(self):
    t = bucket_pad.BucketPadTransform(
        target_dimensions=[16, 32], axis=1, metric_name="cand_items"
    )
    ctx = composite_processor_pybind.ShapeInferenceContext()
    ctx.inputs = [
        composite_processor_pybind.ShapeInferenceValue(
            composite_processor_pybind.HostBufferSpec(
                np.dtype(np.int32), [None, 0, 4]
            )
        )
    ]
    t.transform.propagate_signature(ctx)
    self.assertLen(ctx.outputs, 1)
    self.assertEqual(ctx.outputs[0].spec().shape, (None, 16, 4))

  def test_metric_name_execution_and_proto_round_trip(self):
    t = bucket_pad.BucketPadTransform(
        target_dimensions=[4, 8],
        axis=1,
        pad_value=-2.0,
        metric_name="candidate_items",
    )
    proto_cfg = t.transform.to_proto()
    self.assertEqual(proto_cfg.op_name, "BucketPadTransform")
    args = bucket_pad_transform_pb2.BucketPadArgs()
    self.assertTrue(proto_cfg.detail.Unpack(args))
    self.assertEqual(args.metric_name, "candidate_items")

    restored = composite_processor_pybind.TransformBase.from_proto(proto_cfg)
    restored_args = bucket_pad_transform_pb2.BucketPadArgs()
    self.assertTrue(restored.to_proto().detail.Unpack(restored_args))
    self.assertEqual(restored_args.metric_name, "candidate_items")

    input_arr = np.array([[1.0, 2.0]], dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)
    output_arr = np.from_dlpack(t(host_buffer))
    np.testing.assert_array_equal(
        output_arr, np.array([[1.0, 2.0, -2.0, -2.0]], dtype=np.float32)
    )

  def test_functional_bucket_pad_with_metric_name(self):
    input_arr = np.array([[1.0, 2.0]], dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)
    with mock.patch.object(
        bucket_pad, "BucketPadTransform", wraps=bucket_pad.BucketPadTransform
    ) as mock_cls:
      output_arr = np.from_dlpack(
          bucket_pad.bucket_pad(
              host_buffer,
              target_dimensions=[4, 8],
              axis=1,
              pad_value=-3.0,
              metric_name="functional_metric",
          )
      )
    mock_cls.assert_called_once_with(
        [4, 8], axis=1, pad_value=-3.0, metric_name="functional_metric"
    )
    np.testing.assert_array_equal(
        output_arr, np.array([[1.0, 2.0, -3.0, -3.0]], dtype=np.float32)
    )

  def test_pybind_constructor_overloads(self):
    input_arr = np.array([[1, 2]], dtype=np.int32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)
    pad_proto = default_value_pb2.DefaultValue(int_value=-5)

    # 3-arg legacy overload defaults metric_name to empty.
    t3 = bucket_pad_transform_pybind.BucketPadTransform([4, 8], 1, pad_proto)
    np.testing.assert_array_equal(
        np.from_dlpack(t3(host_buffer)),
        np.array([[1, 2, -5, -5]], dtype=np.int32),
    )
    t3_args = bucket_pad_transform_pb2.BucketPadArgs()
    self.assertTrue(t3.to_proto().detail.Unpack(t3_args))
    self.assertEqual(t3_args.metric_name, "")

    # 4-arg overload with keyword arguments.
    t4 = bucket_pad_transform_pybind.BucketPadTransform(
        target_dimensions=[4, 8],
        axis=1,
        pad_value=pad_proto,
        metric_name="kw_metric",
    )
    t4_args = bucket_pad_transform_pb2.BucketPadArgs()
    self.assertTrue(t4.to_proto().detail.Unpack(t4_args))
    self.assertEqual(t4_args.metric_name, "kw_metric")
    np.testing.assert_array_equal(
        np.from_dlpack(t4(host_buffer)),
        np.array([[1, 2, -5, -5]], dtype=np.int32),
    )

  def test_exceeds_max_bucket_raises(self):
    input_arr = np.zeros((1, 10), dtype=np.float32)
    host_buffer = composite_processor_pybind.HostBuffer.from_dlpack(input_arr)

    with self.assertRaisesRegex(
        Exception, "exceeds maximum target bucket dimension"
    ):
      bucket_pad.bucket_pad(
          host_buffer,
          target_dimensions=[4, 8],
          axis=1,
          metric_name="overflow_metric",
      )


if __name__ == "__main__":
  absltest.main()
