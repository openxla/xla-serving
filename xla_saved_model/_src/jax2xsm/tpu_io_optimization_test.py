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

"""Tests for export-time TPU I/O shape and layout optimizations."""

from collections.abc import Callable, Sequence
import os
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export as jax_export
from jax import sharding as jax_sharding
from jax.experimental import layout as jax_layout
from jax.experimental import mesh_utils
import jax.numpy as jnp
import numpy as np

from xla_saved_model._src.core import shlo_type
from xla_saved_model._src.jax2xsm import tpu_io_optimization

if "--xla_force_host_platform_device_count" not in os.environ.get(
    "XLA_FLAGS", ""
):
  os.environ["XLA_FLAGS"] = (
      f"{os.environ.get('XLA_FLAGS', '')} "
      "--xla_force_host_platform_device_count=8"
  ).strip()

_NHWC_PERM = tpu_io_optimization.NHWC_TO_NCHW_PERM


def _mesh_sharding(
    *spec: str | None,
    axis_type: jax_sharding.AxisType = jax_sharding.AxisType.Auto,
    memory_kind: str | None = None,
) -> jax_sharding.NamedSharding:
  """Builds a 2-device `NamedSharding` over axis `'b'`."""
  mesh = jax_sharding.Mesh(
      np.array(jax.devices()[:2]), ("b",), axis_types=(axis_type,)
  )
  return jax_sharding.NamedSharding(
      mesh, jax_sharding.PartitionSpec(*spec), memory_kind=memory_kind
  )


def _build_plan(
    fn: Callable[..., Any],
    args_spec: Sequence[Any],
    kwargs_spec: dict[str, Any] | None = None,
    *,
    num_weight_leaves: int | None = None,
    model_inputs_layout: Sequence[Any] | None = None,
    num_input_aliased_output: int = 0,
    enable_input_r1: bool = True,
    enable_output_r1: bool = True,
    max_transpose_channels: int = 0,
) -> tpu_io_optimization.TpuIoOptimizationPlan | None:
  """Builds a `TpuIoOptimizationPlan` directly from `fn`."""
  if num_weight_leaves is None:
    num_user_pos = len(args_spec) - int(num_input_aliased_output > 0)
    num_weight_leaves = (
        len(jax.tree.leaves(args_spec[0])) if num_user_pos >= 2 else 0
    )
  return tpu_io_optimization.build_tpu_io_optimization_plan(
      fn,
      args_spec,
      kwargs_spec or {},
      num_weight_leaves=num_weight_leaves,
      model_inputs_layout=model_inputs_layout,
      num_input_aliased_output=num_input_aliased_output,
      enable_input_r1_optimization=enable_input_r1,
      enable_output_r1_optimization=enable_output_r1,
      max_transpose_channels=max_transpose_channels,
  )


class TpuIoOptimizationPlanTest(parameterized.TestCase):

  def test_returns_none_when_all_optimizations_disabled(self):
    plan = _build_plan(
        lambda params, x: x + params["w"],
        (
            {"w": jax.ShapeDtypeStruct((4,), jnp.float32)},
            jax.ShapeDtypeStruct((2, 4), jnp.float32),
        ),
        enable_input_r1=False,
        enable_output_r1=False,
    )
    self.assertIsNone(plan)

  @parameterized.named_parameters(
      ("f32_4d", (2, 3, 5, 2), jnp.float32, False, (60,), (60,)),
      ("weak_f32_2d", (2, 4), jnp.float32, True, (8,), (8,)),
      ("bf16_2d", (3, 4), jnp.bfloat16, False, (12,), (12,)),
      ("bool_3d", (2, 3, 2), jnp.bool_, False, (12,), (12,)),
      ("rank_1_unchanged", (4,), jnp.float32, False, (4,), (4,)),
      ("subbyte_int4_unchanged", (2, 4), jnp.int4, False, (2, 4), (2, 4)),
      ("float0_unchanged", (2, 4), jax.dtypes.float0, False, (2, 4), (2, 4)),
  )
  def test_r1_eligibility_by_rank_and_dtype(
      self,
      shape: tuple[int, ...],
      dtype: Any,
      weak_type: bool,
      expected_in_shape: tuple[int, ...],
      expected_out_shape: tuple[int, ...],
  ):
    single_dev = jax_sharding.make_single_device_sharding(jax.devices()[0])
    params_spec = {
        "scale": jax.ShapeDtypeStruct(
            (2, 4), jnp.float32, sharding=single_dev
        )
    }
    inputs_spec = {
        "anchor": np.zeros((2, 4), dtype=np.float32),
        "target": jax.ShapeDtypeStruct(shape, dtype, weak_type=weak_type),
    }
    plan = _build_plan(
        lambda params, inp: {
            "anchor": inp["anchor"] * params["scale"],
            "target": inp["target"],
        },
        [params_spec, inputs_spec],
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[0]["scale"].shape, (2, 4))
    self.assertEqual(plan.args_spec[1]["anchor"].shape, (8,))
    self.assertFalse(plan.args_spec[1]["anchor"].weak_type)
    self.assertEqual(plan.args_spec[1]["target"].shape, expected_in_shape)
    self.assertEqual(plan.args_spec[1]["target"].dtype, jnp.dtype(dtype))
    self.assertEqual(plan.args_spec[1]["target"].weak_type, weak_type)
    out_eval = jax.eval_shape(
        plan.wrapped_fn, *plan.args_spec, **plan.kwargs_spec
    )
    self.assertEqual(out_eval["target"].shape, expected_out_shape)

  @parameterized.named_parameters(
      ("in_r1_only", True, False),
      ("out_r1_only", False, True),
      ("in_and_out_r1", True, True),
  )
  def test_wrapped_fn_numerical_equivalence(
      self, enable_input_r1: bool, enable_output_r1: bool
  ):
    def apply_fn(params, inputs):
      spatial = jnp.einsum("nhwc,hwo->nhwo", inputs["img"], params["kernel"])
      return {
          "feat": spatial + inputs["bias_2d"][:, None, None, :],
          "summary": jnp.sum(spatial, axis=(1, 2, 3)),
      }

    params = {
        "kernel": jnp.arange(60, dtype=jnp.float32).reshape((3, 5, 4)) * 0.1
    }
    inputs = {
        "img": jnp.arange(60, dtype=jnp.float32).reshape((2, 3, 5, 2)) - 10.0,
        "bias_2d": jnp.arange(8, dtype=jnp.float32).reshape((2, 4)),
    }
    plan = _build_plan(
        apply_fn,
        (params, inputs),
        enable_input_r1=enable_input_r1,
        enable_output_r1=enable_output_r1,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.has_input_optimization, enable_input_r1)
    self.assertEqual(plan.has_output_optimization, enable_output_r1)
    phys_inputs = (
        jax.tree.map(lambda x: x.reshape((-1,)), inputs)
        if enable_input_r1
        else inputs
    )
    raw_out = plan.wrapped_fn(params, phys_inputs)
    expected = apply_fn(params, inputs)
    actual_feat = (
        raw_out["feat"].reshape(expected["feat"].shape)
        if enable_output_r1
        else raw_out["feat"]
    )
    np.testing.assert_allclose(actual_feat, expected["feat"], rtol=1e-5)
    np.testing.assert_allclose(
        raw_out["summary"], expected["summary"], rtol=1e-5
    )

  def test_ineligible_exports_return_none(self):
    s1d = jax.ShapeDtypeStruct((4,), jnp.float32)
    self.assertIsNone(
        _build_plan(lambda params, x: x + params["w"], ({"w": s1d}, s1d))
    )
    sym_2d = jax.ShapeDtypeStruct(
        (jax_export.symbolic_shape("b")[0], 4), jnp.float32
    )
    self.assertIsNone(
        _build_plan(lambda params, x: x * params["w"], ({"w": s1d}, sym_2d))
    )

  def test_unused_user_input_is_skipped(self):
    inputs_spec = {
        "unused": jax.ShapeDtypeStruct((2, 4), jnp.float32),
        "used": jax.ShapeDtypeStruct((2, 4), jnp.float32),
    }
    plan = _build_plan(
        lambda params, inp: inp["used"] * params["w"],
        ({"w": jax.ShapeDtypeStruct((4,), jnp.float32)}, inputs_spec),
        enable_output_r1=False,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["unused"].shape, (2, 4))
    self.assertEqual(plan.args_spec[1]["used"].shape, (8,))

  @parameterized.named_parameters(
      (
          "kwargs_donate_argnames",
          lambda: (
              jax.jit(
                  lambda params, inputs, extra: inputs + extra,
                  donate_argnames="inputs",
              ),
              ({},),
              {
                  "inputs": jax.ShapeDtypeStruct((2, 4), jnp.float32),
                  "extra": jax.ShapeDtypeStruct((2, 4), jnp.float32),
              },
          ),
      ),
      (
          "custom_compiler_options",
          lambda: (
              jax.jit(
                  lambda params, x: x + 1.0,
                  compiler_options={"xla_embed_ir_in_executable": True},
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "explicit_model_inputs_layout",
          lambda: (
              lambda params, x: x + 1.0,
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
              {},
              {"model_inputs_layout": [None, cast(Any, object())]},
          ),
      ),
      (
          "jit_device_option",
          lambda: (
              jax.jit(lambda params, x: x + 1.0, device=jax.devices()[0]),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "pinned_host_input",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.SingleDeviceSharding(
                          jax.devices()[0], memory_kind="pinned_host"
                      ),
                  ),
              ),
          ),
      ),
      (
          "custom_input_layout",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_layout.Format(
                          jax_layout.Layout(major_to_minor=(1, 0)),
                          jax_sharding.SingleDeviceSharding(jax.devices()[0]),
                      ),
                  ),
              ),
          ),
      ),
      (
          "out_auto_layout",
          lambda: (
              jax.jit(
                  lambda params, x: x + 1.0,
                  out_shardings=jax_layout.Format(jax_layout.Layout.AUTO),
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "body_output_layout_constraint",
          lambda: (
              jax.jit(
                  lambda params, x: jax_layout.with_layout_constraint(
                      x + 1.0, jax_layout.Layout(major_to_minor=(1, 0))
                  )
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "committed_array_custom_layout",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.device_put(
                      np.zeros((2, 4), dtype=np.float32),
                      jax_layout.Format(
                          jax_layout.Layout(major_to_minor=(1, 0)),
                          jax_sharding.SingleDeviceSharding(jax.devices()[0]),
                      ),
                  ),
              ),
          ),
      ),
      (
          "host_memory_space_output",
          lambda: (
              lambda params, x: jax.device_put(x + 1.0, jax.memory.Space.Host),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "host_memory_space_input",
          lambda: (
              lambda params, x: x,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      _memory_space=jax.memory.Space.Host,
                  ),
              ),
          ),
      ),
      (
          "nested_jit_output_layout",
          lambda: (
              lambda params, x: jax.jit(
                  lambda y: y + 1.0,
                  out_shardings=jax_layout.Format(
                      jax_layout.Layout(major_to_minor=(1, 0)),
                      jax_sharding.SingleDeviceSharding(jax.devices()[0]),
                  ),
              )(x),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "nested_jit_body_layout_constraint",
          lambda: (
              lambda params, x: jax.jit(
                  lambda y: jax_layout.with_layout_constraint(
                      y + 1.0, jax_layout.Layout(major_to_minor=(1, 0))
                  )
              )(x),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "explicit_mesh_axis",
          lambda: (
              jax.jit(
                  lambda params, x: x,
                  in_shardings=(
                      {},
                      _mesh_sharding(
                          "b", None, axis_type=jax_sharding.AxisType.Explicit
                      ),
                  ),
                  out_shardings=_mesh_sharding(
                      "b", None, axis_type=jax_sharding.AxisType.Explicit
                  ),
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "mixed_axis_mesh_omitted_out_sharding",
          lambda: (
              jax.jit(lambda params, x: x + 1.0),
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.NamedSharding(
                          jax_sharding.Mesh(
                              np.array(jax.devices()[:4]).reshape((2, 2)),
                              ("a", "e"),
                              axis_types=(
                                  jax_sharding.AxisType.Auto,
                                  jax_sharding.AxisType.Explicit,
                              ),
                          ),
                          jax_sharding.PartitionSpec(None, "e"),
                      ),
                  ),
              ),
          ),
      ),
      (
          "empty_mesh_pinned_host",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.NamedSharding(
                          jax_sharding.AbstractMesh((), ()),
                          jax_sharding.PartitionSpec(),
                          memory_kind="pinned_host",
                      ),
                  ),
              ),
          ),
      ),
      (
          "unconstrained_partition_spec",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.NamedSharding(
                          jax_sharding.Mesh(
                              np.array(jax.devices()[:2]), ("b",)
                          ),
                          jax_sharding.PartitionSpec(
                              "b", jax_sharding.PartitionSpec.UNCONSTRAINED
                          ),
                      ),
                  ),
              ),
          ),
      ),
      (
          "explicit_mesh_unreduced_spec",
          lambda: (
              lambda params, x: x,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.NamedSharding(
                          jax_sharding.Mesh(
                              np.array(jax.devices()[:2]),
                              ("b",),
                              axis_types=(jax_sharding.AxisType.Explicit,),
                          ),
                          jax_sharding.PartitionSpec(
                              None, None, unreduced={"b"}
                          ),
                      ),
                  ),
              ),
          ),
      ),
      (
          "kwargs_with_named_sharding",
          lambda: (
              lambda params, x: x + 1.0,
              ({},),
              {
                  "x": jax.ShapeDtypeStruct(
                      (2, 4), jnp.float32, sharding=_mesh_sharding("b", None)
                  )
              },
          ),
      ),
  )
  def test_unsupported_export_features_return_none(self, build_case):
    case = build_case()
    extra_kwargs = case[3] if len(case) == 4 else {}
    kwargs_spec = case[2] if len(case) >= 3 else None
    self.assertIsNone(
        _build_plan(case[0], case[1], kwargs_spec, **extra_kwargs)
    )

  def test_committed_array_with_default_layout_is_optimized(self):
    single_dev = jax_sharding.SingleDeviceSharding(jax.devices()[0])
    committed_default = jax.device_put(
        np.zeros((2, 4), dtype=np.float32), single_dev
    )
    plan = _build_plan(
        lambda params, x: x + 1.0,
        ({}, committed_default),
        enable_output_r1=False,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))

  def test_optimizes_single_device_kwargs(self):
    plan = _build_plan(
        lambda params, x: x + 1.0,
        ({},),
        {"x": jax.ShapeDtypeStruct((2, 4), jnp.float32)},
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.kwargs_spec["x"].shape, (8,))
    out_eval = jax.eval_shape(
        plan.wrapped_fn, *plan.args_spec, **plan.kwargs_spec
    )
    self.assertEqual(out_eval.shape, (8,))

  def test_named_sharding_collapses_batch_and_skips_non_batch_axis(self):
    mesh = jax_sharding.Mesh(
        mesh_utils.create_device_mesh((4, 2)), ("b", "m")
    )
    batch_sharded = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec("b", None, None, None)
    )
    non_batch_sharded = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec("b", None, None, "m")
    )
    weight_sharded = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec(None, "m")
    )
    jitted_fn = jax.jit(
        lambda params, inp: (
            jnp.einsum("nhwc,cm->nhwm", inp["batch"], params["w"])
            + inp["non_batch"]
        ),
        in_shardings=(
            {"w": weight_sharded},
            {"batch": batch_sharded, "non_batch": non_batch_sharded},
        ),
        out_shardings=batch_sharded,
    )
    params_spec = {
        "w": jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=weight_sharded)
    }
    inputs_spec = {
        "batch": jax.ShapeDtypeStruct(
            (4, 3, 5, 2), jnp.float32, sharding=batch_sharded
        ),
        "non_batch": jax.ShapeDtypeStruct(
            (4, 3, 5, 4), jnp.float32, sharding=non_batch_sharded
        ),
    }
    plan = _build_plan(jitted_fn, (params_spec, inputs_spec))
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["batch"].shape, (120,))
    self.assertEqual(
        plan.args_spec[1]["batch"].sharding.spec,
        jax_sharding.PartitionSpec("b"),
    )
    self.assertEqual(plan.args_spec[1]["non_batch"].shape, (4, 3, 5, 4))
    out_eval = jax.eval_shape(plan.wrapped_fn, *plan.args_spec)
    self.assertEqual(out_eval.shape, (240,))
    out_info = plan.wrapped_fn.trace(*plan.args_spec).out_info
    self.assertEqual(out_info.sharding.spec, jax_sharding.PartitionSpec("b"))

  @parameterized.named_parameters(
      (
          "spmd_omitted_out_sharding",
          lambda: (
              jax.jit(
                  lambda params, x: x + params["w"],
                  in_shardings=(
                      {"w": _mesh_sharding()},
                      _mesh_sharding("b", None),
                  ),
              ),
              (
                  {"w": jax.ShapeDtypeStruct((4,), jnp.float32)},
                  jax.ShapeDtypeStruct(
                      (2, 4), jnp.float32, sharding=_mesh_sharding("b", None)
                  ),
              ),
          ),
      ),
      (
          "spmd_omitted_in_and_out_sharding",
          lambda: (
              jax.jit(
                  lambda params, x: x + params["w"],
                  in_shardings=({"w": _mesh_sharding("b")}, None),
              ),
              (
                  {"w": jax.ShapeDtypeStruct((4,), jnp.float32)},
                  jax.ShapeDtypeStruct((2, 4), jnp.float32),
              ),
          ),
      ),
      (
          "single_device_sharding",
          lambda: (
              jax.jit(
                  lambda params, x: x + 1.0,
                  in_shardings=(
                      {},
                      jax_sharding.make_single_device_sharding(
                          jax.devices()[0]
                      ),
                  ),
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
      (
          "empty_mesh_named_sharding",
          lambda: (
              lambda params, x: x + 1.0,
              (
                  {},
                  jax.ShapeDtypeStruct(
                      (2, 4),
                      jnp.float32,
                      sharding=jax_sharding.NamedSharding(
                          jax_sharding.AbstractMesh((), ()),
                          jax_sharding.PartitionSpec(),
                      ),
                  ),
              ),
          ),
      ),
      (
          "size_1_non_batch_axis",
          lambda: (
              jax.jit(
                  lambda params, x: x + 1.0,
                  in_shardings=(
                      {},
                      jax_sharding.NamedSharding(
                          jax_sharding.Mesh(
                              np.array(jax.devices()[:2]).reshape((2, 1)),
                              ("b", "m"),
                          ),
                          jax_sharding.PartitionSpec("b", "m"),
                      ),
                  ),
                  out_shardings=jax_sharding.NamedSharding(
                      jax_sharding.Mesh(
                          np.array(jax.devices()[:2]).reshape((2, 1)),
                          ("b", "m"),
                      ),
                      jax_sharding.PartitionSpec("b", "m"),
                  ),
              ),
              ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
          ),
      ),
  )
  def test_sharding_edge_cases(self, build_case):
    plan = _build_plan(*build_case())
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    self.assertTrue(plan.has_output_optimization)
    self.assertEqual(
        jax.eval_shape(plan.wrapped_fn, *plan.args_spec).shape, (8,)
    )

  def test_single_device_jit_sharding_overrides_spec_named_sharding(self):
    dev = jax.devices()[0]
    spec_sharding = jax_sharding.NamedSharding(
        jax_sharding.Mesh(np.array([dev]), ("b",)),
        jax_sharding.PartitionSpec("b", None),
    )
    plan = _build_plan(
        jax.jit(
            lambda params, x: x + 1.0,
            in_shardings=({}, jax_sharding.SingleDeviceSharding(dev)),
        ),
        (
            {},
            jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=spec_sharding),
        ),
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    self.assertIsNone(plan.args_spec[1].sharding)

  def test_explicit_mesh_omitted_pinned_host_output_returns_none(self):
    mesh = jax_sharding.Mesh(
        np.array(jax.devices()[:2]),
        ("b",),
        axis_types=(jax_sharding.AxisType.Explicit,),
    )
    with jax.set_mesh(mesh):
      plan = _build_plan(
          lambda params, x: (
              x + 1.0,
              jax.device_put(x, jax.memory.Space.Host),
          ),
          ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
      )
    self.assertIsNone(plan)

  def test_multi_axis_tuple_sharding(self):
    mesh = jax_sharding.Mesh(
        mesh_utils.create_device_mesh((2, 2, 2)), ("b0", "b1", "m")
    )
    batch_tuple = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec(("b0", "b1"), None)
    )
    non_batch_tuple = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec("b0", ("b1", "m"))
    )
    plan = _build_plan(
        jax.jit(
            lambda params, inp: inp["batch"] + inp["non_batch"],
            in_shardings=(
                {},
                {"batch": batch_tuple, "non_batch": non_batch_tuple},
            ),
            out_shardings=batch_tuple,
        ),
        (
            {},
            {
                "batch": jax.ShapeDtypeStruct(
                    (4, 4), jnp.float32, sharding=batch_tuple
                ),
                "non_batch": jax.ShapeDtypeStruct(
                    (4, 4), jnp.float32, sharding=non_batch_tuple
                ),
            },
        ),
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["batch"].shape, (16,))
    self.assertEqual(
        plan.args_spec[1]["batch"].sharding.spec,
        jax_sharding.PartitionSpec(("b0", "b1")),
    )
    self.assertEqual(plan.args_spec[1]["non_batch"].shape, (4, 4))
    self.assertEqual(
        jax.eval_shape(plan.wrapped_fn, *plan.args_spec).shape, (16,)
    )

  def test_pinned_host_sharding_is_skipped(self):
    host_sharding = _mesh_sharding("b", None, memory_kind="pinned_host")
    dev_sharding = _mesh_sharding("b", None)
    shardings = {"dev": dev_sharding, "host": host_sharding}
    plan = _build_plan(
        jax.jit(
            lambda params, inp: {"dev": inp["dev"] + 1.0, "host": inp["host"]},
            in_shardings=({}, shardings),
            out_shardings=shardings,
        ),
        (
            {},
            {
                "dev": jax.ShapeDtypeStruct(
                    (2, 4), jnp.float32, sharding=dev_sharding
                ),
                "host": jax.ShapeDtypeStruct(
                    (2, 4), jnp.float32, sharding=host_sharding
                ),
            },
        ),
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["dev"].shape, (8,))
    self.assertEqual(plan.args_spec[1]["host"].shape, (2, 4))
    out_eval = jax.eval_shape(plan.wrapped_fn, *plan.args_spec)
    self.assertEqual(out_eval["dev"].shape, (8,))
    self.assertEqual(out_eval["host"].shape, (2, 4))

  def test_input_aliasing_allows_input_r1(self):
    donating_fn = jax.jit(
        lambda params, x, donated: x * params["w"],
        donate_argnums=2,
        keep_unused=True,
    )
    plan = _build_plan(
        donating_fn,
        (
            {"w": jax.ShapeDtypeStruct((4,), jnp.float32)},
            jax.ShapeDtypeStruct((2, 4), jnp.float32),
            (jax.ShapeDtypeStruct((2, 4), jnp.float32),),
        ),
        num_input_aliased_output=1,
        enable_input_r1=True,
        enable_output_r1=False,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    self.assertEqual(plan.args_spec[2][0].shape, (2, 4))
    wrapped_params = getattr(
        plan.wrapped_fn.trace(*plan.args_spec), "_params"
    )
    self.assertEqual(wrapped_params["donated_invars"], (False, False, True))
    self.assertTrue(wrapped_params["keep_unused"])
    self.assertIn(
        "tf.aliasing_output = 0 : i32",
        plan.wrapped_fn.lower(*plan.args_spec).as_text(),
    )

  def test_input_aliasing_rejects_output_r1(self):
    donating_fn = jax.jit(
        lambda params, x, donated: x, donate_argnums=2, keep_unused=True
    )
    with self.assertRaisesRegex(
        ValueError, "Output R1 optimization is incompatible"
    ):
      _build_plan(
          donating_fn,
          (
              {},
              jax.ShapeDtypeStruct((2, 4), jnp.float32),
              (jax.ShapeDtypeStruct((2, 4), jnp.float32),),
          ),
          num_input_aliased_output=1,
          enable_input_r1=False,
          enable_output_r1=True,
      )

  def test_general_donate_argnums_skips_donated_input_and_output_r1(self):
    donating_fn = jax.jit(
        lambda params, x, state: (x + 1.0, state + 1.0),
        donate_argnums=2,
    )
    plan = _build_plan(
        donating_fn,
        (
            {},
            jax.ShapeDtypeStruct((2, 4), jnp.float32),
            jax.ShapeDtypeStruct((2, 4), jnp.float32),
        ),
        enable_input_r1=True,
        enable_output_r1=True,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    self.assertEqual(plan.args_spec[2].shape, (2, 4))
    self.assertFalse(plan.has_output_optimization)
    wrapped_params = getattr(
        plan.wrapped_fn.trace(*plan.args_spec), "_params"
    )
    self.assertEqual(wrapped_params["donated_invars"], (False, True))

  def test_varargs_negative_donate_argnums_does_not_donate(self):
    plan = _build_plan(
        jax.jit(lambda *args: args[1] + 1.0, donate_argnums=-1),
        ({}, jax.ShapeDtypeStruct((2, 4), jnp.float32)),
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    wrapped_params = getattr(
        plan.wrapped_fn.trace(*plan.args_spec), "_params"
    )
    self.assertEqual(wrapped_params["donated_invars"], (False,))

  def test_input_aliasing_with_named_sharding(self):
    sharding = _mesh_sharding("b", None)
    donating_fn = jax.jit(
        lambda params, x, donated: x + 1.0,
        in_shardings=({}, sharding, (sharding,)),
        out_shardings=sharding,
        donate_argnums=2,
        keep_unused=True,
    )
    plan = _build_plan(
        donating_fn,
        (
            {},
            jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=sharding),
            (jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=sharding),),
        ),
        num_input_aliased_output=1,
        enable_input_r1=True,
        enable_output_r1=False,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1].shape, (8,))
    self.assertEqual(
        plan.args_spec[1].sharding.spec, jax_sharding.PartitionSpec("b")
    )
    self.assertEqual(plan.args_spec[2][0].shape, (2, 4))
    wrapped_params = getattr(
        plan.wrapped_fn.trace(*plan.args_spec), "_params"
    )
    self.assertEqual(wrapped_params["donated_invars"], (False, True))
    self.assertIn(
        "tf.aliasing_output = 0 : i32",
        plan.wrapped_fn.lower(*plan.args_spec).as_text(),
    )
    self.assertTrue(wrapped_params["keep_unused"])

  @parameterized.named_parameters(
      ("f32_nhwc", (2, 3, 5, 2), jnp.float32, (2, 2, 3, 5), True),
      ("max_channels_boundary", (2, 3, 5, 3), jnp.float32, (2, 3, 3, 5), True),
      ("bf16_nhwc", (2, 3, 5, 2), jnp.bfloat16, (2, 2, 3, 5), True),
      ("i8_nhwc", (2, 3, 5, 2), jnp.int8, (2, 2, 3, 5), True),
      ("i32_nhwc", (2, 3, 5, 2), jnp.int32, (2, 2, 3, 5), True),
      ("zero_channels_skipped", (2, 3, 5, 0), jnp.float32, (2, 3, 5, 0), False),
      ("wide_channels_skipped", (2, 3, 5, 5), jnp.float32, (2, 3, 5, 5), False),
      ("c_ge_width_skipped", (2, 5, 2, 2), jnp.float32, (2, 5, 2, 2), False),
      ("bool_4d_skipped", (2, 3, 5, 2), jnp.bool_, (2, 3, 5, 2), False),
      ("rank_3_skipped", (2, 3, 2), jnp.float32, (2, 3, 2), False),
  )
  def test_nhwc_transpose_eligibility(
      self,
      shape: tuple[int, ...],
      dtype: Any,
      expected_shape: tuple[int, ...],
      expected_transposed: bool,
  ):
    inputs_spec = {
        "anchor": jax.ShapeDtypeStruct((2, 3, 5, 2), jnp.float32),
        "target": jax.ShapeDtypeStruct(shape, dtype),
    }
    plan = _build_plan(
        lambda params, inp: (inp["anchor"] + params["w"], inp["target"]),
        ({"w": jax.ShapeDtypeStruct((2,), jnp.float32)}, inputs_spec),
        enable_input_r1=False,
        enable_output_r1=False,
        max_transpose_channels=3,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["target"].shape, expected_shape)
    self.assertEqual(
        2 in plan.transposed_input_leaf_indices, expected_transposed
    )

  @parameterized.named_parameters(
      ("nchw_only", False, False),
      ("nchw_and_in_r1", True, False),
      ("nchw_and_in_out_r1", True, True),
  )
  def test_nhwc_wrapped_fn_numerical_equivalence(
      self, enable_input_r1: bool, enable_output_r1: bool
  ):
    def apply_fn(params, img):
      return jnp.einsum("nhwc,hwo->nhwo", img, params["kernel"])

    params = {
        "kernel": jnp.arange(60, dtype=jnp.float32).reshape((3, 5, 4)) * 0.1
    }
    img = jnp.arange(60, dtype=jnp.float32).reshape((2, 3, 5, 2)) - 5.0
    plan = _build_plan(
        apply_fn,
        (params, img),
        enable_input_r1=enable_input_r1,
        enable_output_r1=enable_output_r1,
        max_transpose_channels=3,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.transposed_input_leaf_indices, frozenset({1}))
    phys_img = jnp.transpose(img, _NHWC_PERM)
    if enable_input_r1:
      phys_img = phys_img.reshape((-1,))
    raw_out = plan.wrapped_fn(params, phys_img)
    expected = apply_fn(params, img)
    actual = raw_out.reshape(expected.shape) if enable_output_r1 else raw_out
    np.testing.assert_allclose(actual, expected, rtol=1e-5)

  def test_nhwc_only_sharding_permutes_partition_spec(self):
    mesh = jax_sharding.Mesh(
        np.array(jax.devices()[:2]).reshape((2, 1)), ("b", "c")
    )
    short_sharding = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec("b")
    )
    perm_sharding = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec("b", None, None, "c")
    )
    weight_sharding = jax_sharding.NamedSharding(
        mesh, jax_sharding.PartitionSpec()
    )
    jitted_fn = jax.jit(
        lambda params, inp: (inp["perm"] + inp["short"]) * params["w"],
        in_shardings=(
            {"w": weight_sharding},
            {"perm": perm_sharding, "short": short_sharding},
        ),
        out_shardings=short_sharding,
    )
    plan = _build_plan(
        jitted_fn,
        (
            {"w": jax.ShapeDtypeStruct((2,), jnp.float32)},
            {
                "perm": jax.ShapeDtypeStruct(
                    (4, 3, 5, 2), jnp.float32, sharding=perm_sharding
                ),
                "short": jax.ShapeDtypeStruct(
                    (4, 3, 5, 2), jnp.float32, sharding=short_sharding
                ),
            },
        ),
        enable_input_r1=False,
        enable_output_r1=False,
        max_transpose_channels=3,
    )
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.args_spec[1]["perm"].shape, (4, 2, 3, 5))
    self.assertEqual(
        plan.args_spec[1]["perm"].sharding.spec,
        jax_sharding.PartitionSpec("b", "c", None, None),
    )
    self.assertEqual(
        plan.args_spec[1]["short"].sharding.spec,
        jax_sharding.PartitionSpec("b", None, None, None),
    )
    self.assertEqual(plan.transposed_input_leaf_indices, frozenset({1, 2}))

  def test_apply_host_transpose_to_full_input_sig(self):
    sig = (
        {
            "w": shlo_type.ShloTensorSpec(
                shape=[2], dtype=shlo_type.ShloDType.f32
            )
        },
        shlo_type.ShloTensorSpec(
            shape=[4, 2, 3, 5], dtype=shlo_type.ShloDType.f32
        ),
    )
    self.assertIs(
        tpu_io_optimization.apply_host_transpose_to_full_input_sig(
            sig, frozenset()
        ),
        sig,
    )
    updated = tpu_io_optimization.apply_host_transpose_to_full_input_sig(
        sig, frozenset({1})
    )
    self.assertIsNone(updated[0]["w"].host_transpose)
    self.assertEqual(updated[1].host_transpose, _NHWC_PERM)


if __name__ == "__main__":
  absltest.main()
