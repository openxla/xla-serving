# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for torch2xsm main_lib."""

import os
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch import nn

from xla_saved_model._src.core import test_utils
from xla_saved_model._src.jax2xsm import main_lib as jax2xsm_lib
from xla_saved_model._src.torch2xsm import main_lib

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"


class MainLibTest(test_utils.XsmTestCase):

  def test_pt_model_against_jax(self):
    pt_model = nn.Linear(10, 10)
    input_tensor = torch.randn(1, 10)
    shlo_fn_pt = main_lib.convert_to_shlo_fn(
        pt_model, input_tensor, prefer_torchtpu=False
    )

    weights, jfunc = main_lib.convert_to_jax(pt_model)

    input_np = input_tensor.detach().cpu().numpy()
    input_jax = jax.device_put(input_np)
    jax_output = jfunc(weights, (input_jax,))
    pt_output = pt_model(input_tensor).detach().cpu().numpy()
    np.testing.assert_allclose(jax_output, pt_output, rtol=1e-5, atol=1e-5)

    def native_jax_linear(w, inputs):
      x = inputs[0]
      return jnp.matmul(x, jnp.transpose(w["weight"])) + w["bias"]

    shlo_fn_jax = jax2xsm_lib.convert(
        native_jax_linear,
        args_spec=(weights, (jax.ShapeDtypeStruct((1, 10), jnp.float32),)),
        kwargs_spec={},
    )
    self.assertEqual(shlo_fn_pt.input_signature, shlo_fn_jax.input_signature)
    self.assertEqual(shlo_fn_pt.output_signature, shlo_fn_jax.output_signature)

  def test_conversion_to_shlo(self):
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 16),
        nn.Unflatten(1, (1, 16)),
        nn.Conv1d(in_channels=1, out_channels=4, kernel_size=3, padding=1),
        nn.Sigmoid(),
    )
    input_tensor = torch.randn(1, 10)
    shlo_fn = main_lib.convert_to_shlo_fn(
        model, input_tensor, prefer_torchtpu=False, weights_name="w"
    )
    self.assertNotEmpty(shlo_fn.mlir_module_serialized)
    self.assertEqual(shlo_fn.weights_name, "w")

  def test_torchtpu_dispatch(self):
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    fake_torchtpu = mock.Mock()
    with (
        mock.patch.object(main_lib, "torchtpu_lib", fake_torchtpu),
        mock.patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=mock.Mock(type="tpu"),
        ),
    ):
      main_lib.convert_to_shlo_fn(model, x, weights_name="w")
    fake_torchtpu.convert_to_shlo_fn.assert_called_once_with(
        model,
        sample_inputs=x,
        dynamic_shapes=None,
        sample_kwargs=None,
        weights_name="w",
    )

  def test_torchax_fallback_errors(self):
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with self.assertRaises(ValueError):
      main_lib.convert_to_shlo_fn(model, None, prefer_torchtpu=False)
    with self.assertRaises(NotImplementedError):
      main_lib.convert_to_shlo_fn(
          model, x, dynamic_shapes={}, prefer_torchtpu=False
      )
    with self.assertRaises(NotImplementedError):
      main_lib.convert_to_shlo_fn(
          model, x, sample_kwargs={"k": x}, prefer_torchtpu=False
      )


if __name__ == "__main__":
  absltest.main()
