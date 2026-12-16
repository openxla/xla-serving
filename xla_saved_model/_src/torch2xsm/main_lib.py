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
"""Functions to Convert Pytorch Models to Jax and SHLO."""

from collections.abc import Mapping
from typing import Any

import jax
import torch
import torchax as tx
from torchax import interop as tx_interop

from xla_saved_model._src.core import shlo_function
from xla_saved_model._src.jax2xsm import main_lib as jax2xsm_lib

try:
  from xla_saved_model._src.torch2xsm import torchtpu_lib  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
except ImportError:
  torchtpu_lib = None


def convert_to_jax(pytorch_model: torch.nn.Module) -> tuple[Any, Any]:
  """Converts a PyTorch model to a JAX model."""
  env = tx.default_env()
  env.config.debug_print_each_op_operands = False
  weights, jfunc = tx.extract_jax(pytorch_model, env=env)
  return weights, jfunc


def _convert_via_torchax(
    pytorch_model: torch.nn.Module,
    sample_inputs: Any,
    dynamic_shapes: Any = None,
    sample_kwargs: Mapping[str, Any] | None = None,
    weights_name: str | None = None,
) -> shlo_function.ShloFunction:
  """Converts a PyTorch model to a ShloFunction via TorchAX."""
  if sample_inputs is None:
    raise ValueError("sample_inputs must be provided.")
  if dynamic_shapes is not None:
    raise NotImplementedError(
        "dynamic_shapes is not supported by the TorchAX fallback."
    )
  if sample_kwargs:
    raise NotImplementedError(
        "sample_kwargs is not supported by the TorchAX fallback."
    )
  weights, jfunc = convert_to_jax(pytorch_model)
  args = (
      sample_inputs if isinstance(sample_inputs, tuple) else (sample_inputs,)
  )
  input_spec = jax.tree.map(
      lambda leaf: jax.ShapeDtypeStruct(
          leaf.shape, tx_interop.jax_view(leaf.dtype)
      ),
      args,
  )
  exported = jax.export.export(jax.jit(jfunc))(weights, input_spec)
  return jax2xsm_lib.jax_exported_to_shlo_fn(
      exported, weights_name=weights_name
  )


def convert_to_shlo_fn(
    pytorch_model: torch.nn.Module,
    input_tensor: Any = None,
    weights_name: str | None = None,
    *,
    dynamic_shapes: Any = None,
    sample_kwargs: Mapping[str, Any] | None = None,
    prefer_torchtpu: bool = True,
) -> shlo_function.ShloFunction:
  """Converts a PyTorch model and sample input to an XSE ShloFunction."""
  if (
      prefer_torchtpu
      and torchtpu_lib is not None
      and (acc := torch.accelerator.current_accelerator(check_available=True))
      is not None
      and acc.type == "tpu"
  ):
    return torchtpu_lib.convert_to_shlo_fn(
        pytorch_model,
        sample_inputs=input_tensor,
        dynamic_shapes=dynamic_shapes,
        sample_kwargs=sample_kwargs,
        weights_name=weights_name,
    )
  return _convert_via_torchax(
      pytorch_model,
      sample_inputs=input_tensor,
      dynamic_shapes=dynamic_shapes,
      sample_kwargs=sample_kwargs,
      weights_name=weights_name,
  )
