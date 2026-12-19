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

"""Export-time TPU I/O optimizations (R1 flattening and NCHW transpose)."""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import math
from typing import Any

import jax
from jax import export as jax_export
from jax.experimental import layout as jax_layout
from jax.interpreters import partial_eval
import jax.numpy as jnp
import jaxtyping

from xla_saved_model._src.core import shlo_type

NHWC_TO_NCHW_PERM: tuple[int, int, int, int] = (0, 3, 1, 2)
NCHW_TO_NHWC_PERM: tuple[int, int, int, int] = (0, 2, 3, 1)


@dataclasses.dataclass(frozen=True)
class TpuIoOptimizationPlan:
  """Export-time TPU I/O optimization plan for `jax2xsm.convert`."""

  wrapped_fn: jax.stages.Wrapped
  args_spec: Sequence[Any]
  kwargs_spec: dict[str, Any]
  has_input_optimization: bool
  has_output_optimization: bool
  transposed_input_leaf_indices: frozenset[int]


def _is_byte_addressable_dtype(dtype: Any) -> bool:
  """Returns True if `dtype` is byte-addressable (excludes float0 and int4)."""
  return (
      dtype != jax.dtypes.float0 and jax.dtypes.itemsize_bits(dtype) % 8 == 0
  )


def _has_symbolic_dim(avals: Sequence[jax.core.ShapedArray]) -> bool:
  """Returns True if any aval in `avals` contains a symbolic dimension."""
  return any(
      any(jax_export.is_symbolic_dim(dim) for dim in aval.shape)
      for aval in avals
  )


def _should_transpose_nhwc_input(
    aval: jax.core.ShapedArray, max_transpose_channels: int
) -> bool:
  """Returns True if a 4-D [N, H, W, C] input qualifies for NCHW transpose."""
  return (
      len(aval.shape) == 4
      and 0 < aval.shape[3] <= max_transpose_channels
      and aval.shape[3] < aval.shape[2]
      and (
          jnp.issubdtype(aval.dtype, jnp.integer)
          or jnp.issubdtype(aval.dtype, jnp.floating)
      )
  )


def _resolve_named_sharding(
    candidate: jax.sharding.Sharding,
) -> tuple[jax.sharding.NamedSharding | None, bool]:
  """Validates `candidate` and returns `(NamedSharding | None, supported)`."""
  is_pinned_host = candidate.memory_kind == "pinned_host"
  if isinstance(candidate, jax.sharding.NamedSharding):
    if candidate.mesh.empty:
      return None, not is_pinned_host
    if jax.sharding.PartitionSpec.UNCONSTRAINED in candidate.spec.partitions:
      return None, False
    return candidate, True
  return None, not (is_pinned_host or candidate.num_devices > 1)


def _resolve_shardings(
    *sources: Sequence[object],
) -> list[jax.sharding.NamedSharding | None] | None:
  """Resolves per-leaf `NamedSharding`s across priority-ordered `sources`."""
  resolved: list[jax.sharding.NamedSharding | None] = []
  for candidates in zip(*sources):
    candidate = next(
        (c for c in candidates if isinstance(c, jax.sharding.Sharding)),
        None,
    )
    if candidate is None:
      sharding = None
    else:
      sharding, supported = _resolve_named_sharding(candidate)
      if not supported:
        return None
    resolved.append(sharding)
  return resolved


def _can_optimize_sharding(
    sharding: jax.sharding.NamedSharding | None,
) -> bool:
  """Returns True if `sharding` is on device and sharded at most on dim 0."""
  if sharding is None:
    return True
  if sharding.memory_kind == "pinned_host" or any(
      axis_type != jax.sharding.AxisType.Auto
      for axis_type in sharding.mesh.axis_types
  ):
    return False
  for entry in sharding.spec.partitions[1:]:
    axes = entry if isinstance(entry, tuple) else (entry,)
    if any(
        axis is not None and sharding.mesh.shape[axis] > 1 for axis in axes
    ):
      return False
  return True


def _collapse_batch_sharding(
    sharding: jax.sharding.NamedSharding | None,
) -> jax.sharding.NamedSharding | None:
  """Collapses `sharding` to a 1-D PartitionSpec preserving dim-0 sharding."""
  if sharding is None:
    return None
  return sharding.update(
      spec=jax.sharding.PartitionSpec(*sharding.spec.partitions[:1])
  )


def _transpose_sharding(
    sharding: jax.sharding.NamedSharding | None,
) -> jax.sharding.NamedSharding | None:
  """Permutes a 4-D NHWC `sharding` to match the NCHW physical layout."""
  if sharding is None:
    return None
  padded = [
      sharding.spec[i] if i < len(sharding.spec) else None for i in range(4)
  ]
  return sharding.update(
      spec=jax.sharding.PartitionSpec(*(padded[i] for i in NHWC_TO_NCHW_PERM))
  )


def _has_non_default_array_layout(arr: jax.Array) -> bool:
  """Returns True if a committed `jax.Array` carries a non-default layout."""
  if not arr.committed or arr.dtype == jax.dtypes.float0:
    return False
  arr_format = getattr(arr, "format", None)
  layout = getattr(arr_format, "layout", None)
  if layout is None:
    return False
  device = next(iter(arr.sharding.device_set))
  shard_shape = arr.sharding.shard_shape(arr.shape)
  default_layout = jax_layout.Layout.from_pjrt_layout(
      device.client.get_default_layout(arr.dtype, shard_shape, device)
  )
  return layout != default_layout


def _has_output_layout_constraint(
    jaxpr: Any, output_indices: Sequence[int] | None = None
) -> bool:
  """Returns True if any targeted jaxpr output carries a layout constraint."""
  target_outvars = (
      jaxpr.outvars
      if output_indices is None
      else [jaxpr.outvars[i] for i in output_indices]
  )
  outvar_ids = {id(v) for v in target_outvars}
  for eqn in jaxpr.eqns:
    matched = [i for i, v in enumerate(eqn.outvars) if id(v) in outvar_ids]
    if not matched:
      continue
    name = eqn.primitive.name
    if name in ("layout_constraint", "relayout") or (
        name == "sharding_constraint" and eqn.params.get("layout") is not None
    ):
      return True
    if name == "jit":
      sub_out_layouts = eqn.params["out_layouts"]
      if any(sub_out_layouts[i] is not None for i in matched) or (
          _has_output_layout_constraint(eqn.params["jaxpr"], matched)
      ):
        return True
    else:
      for val in eqn.params.values():
        for candidate in val if isinstance(val, tuple) else (val,):
          if (
              hasattr(candidate, "eqns")
              and hasattr(candidate, "outvars")
              and _has_output_layout_constraint(candidate)
          ):
            return True
  return False


def _has_custom_layout(
    flat_specs: Sequence[Any],
    in_layouts: Sequence[Any],
    out_layouts: Sequence[Any],
    jaxpr: Any,
) -> bool:
  """Returns True if any input or output requests a non-default layout."""
  return (
      any(layout is not None for layout in in_layouts)
      or any(layout is not None for layout in out_layouts)
      or any(
          spec.format.layout is not None
          for spec in flat_specs
          if isinstance(spec, jax.ShapeDtypeStruct)
      )
      or any(
          _has_non_default_array_layout(spec)
          for spec in flat_specs
          if isinstance(spec, jax.Array)
      )
      or _has_output_layout_constraint(jaxpr)
  )


def _is_pre_trace_eligible(
    fun_jax: Callable[..., Any],
    model_inputs_layout: Sequence[jax_layout.Layout | None] | None,
) -> bool:
  """Returns True if `fun_jax` and layout args pass pre-trace safety guards."""
  if model_inputs_layout and any(
      layout is not None for layout in model_inputs_layout
  ):
    return False
  # JAX has no public API to read the options `fun_jax` was jitted with.
  jit_info: Any = getattr(fun_jax, "_jit_info", None)
  return jit_info is None or not (
      jit_info.static_argnums
      or jit_info.static_argnames
      or jit_info.compiler_options_kvs
      or jit_info.device is not None
      or jit_info.backend is not None
  )


def _compute_kept_vars(
    traced: jax.stages.Traced, num_consts: int
) -> frozenset[int]:
  """Returns flat explicit input indices retained after dead-code pruning."""
  jaxpr = traced.jaxpr
  _, _, used_inputs = partial_eval.dce_jaxpr_consts(
      jaxpr, [True] * len(jaxpr.outvars)
  )
  return frozenset(
      i for i, used in enumerate(used_inputs[num_consts:]) if used
  )


def _make_jit_kwargs(
    in_tree: jax.tree_util.PyTreeDef,
    out_tree: jax.tree_util.PyTreeDef,
    in_shardings: Sequence[jax.sharding.NamedSharding | None],
    out_shardings: Sequence[jax.sharding.NamedSharding | None],
    *,
    donate_argnums: Sequence[int],
    keep_unused: bool,
) -> dict[str, Any]:
  """Builds `jax.jit` keyword arguments preserving shardings and donation."""
  jit_kwargs: dict[str, Any] = {"keep_unused": keep_unused}
  if any(sharding is not None for sharding in in_shardings):
    jit_kwargs["in_shardings"], _ = jax.tree.unflatten(in_tree, in_shardings)
  if any(sharding is not None for sharding in out_shardings):
    jit_kwargs["out_shardings"] = jax.tree.unflatten(out_tree, out_shardings)
  if donate_argnums:
    jit_kwargs["donate_argnums"] = tuple(donate_argnums)
  return jit_kwargs


def apply_host_transpose_to_full_input_sig(
    full_input_signature: jaxtyping.PyTree[shlo_type.ShloTensorSpec],
    transposed_input_leaf_indices: frozenset[int],
) -> jaxtyping.PyTree[shlo_type.ShloTensorSpec]:
  """Sets `host_transpose=(0, 3, 1, 2)` on selected `ShloTensorSpec` leaves."""
  if not transposed_input_leaf_indices:
    return full_input_signature
  flat_leaves, tree_def = jax.tree.flatten(
      full_input_signature,
      is_leaf=lambda node: isinstance(node, shlo_type.ShloTensorSpec),
  )
  return jax.tree.unflatten(
      tree_def,
      [
          dataclasses.replace(leaf, host_transpose=NHWC_TO_NCHW_PERM)
          if i in transposed_input_leaf_indices
          else leaf
          for i, leaf in enumerate(flat_leaves)
      ],
  )


def _plan_input_leaf(
    spec: Any,
    aval: jax.core.ShapedArray,
    sharding: jax.sharding.NamedSharding | None,
    *,
    enable_input_r1: bool,
    transpose_nchw: bool,
) -> tuple[tuple[int, ...] | None, Any]:
  """Computes `(restored_shape, updated_spec)` for an eligible leaf."""
  flatten_r1 = enable_input_r1 and len(aval.shape) >= 2
  if (
      not (flatten_r1 or transpose_nchw)
      or not _is_byte_addressable_dtype(aval.dtype)
      or getattr(aval, "memory_space", None) == jax.memory.Space.Host
      or not _can_optimize_sharding(sharding)
  ):
    return None, spec
  orig_shape = tuple(int(dim) for dim in aval.shape)
  if transpose_nchw:
    # The wrapper restores the NCHW shape, then transposes back to NHWC.
    orig_shape = tuple(orig_shape[i] for i in NHWC_TO_NCHW_PERM)
  new_spec = jax.ShapeDtypeStruct(
      (math.prod(orig_shape),) if flatten_r1 else orig_shape,
      spec.dtype,
      sharding=(
          _collapse_batch_sharding(sharding)
          if flatten_r1
          else _transpose_sharding(sharding)
      ),
      weak_type=getattr(spec, "weak_type", False),
  )
  return orig_shape, new_spec


def _plan_all_inputs(
    flat_specs: Sequence[Any],
    in_avals: Sequence[jax.core.ShapedArray],
    in_shardings: Sequence[jax.sharding.NamedSharding | None],
    *,
    num_weight_leaves: int,
    eligible_indices: frozenset[int],
    enable_input_r1: bool,
    max_transpose_channels: int,
) -> tuple[list[tuple[int, ...] | None], list[Any]]:
  """Plans input R1 flattening across all flat input leaves."""
  restored_shapes: list[tuple[int, ...] | None] = []
  updated_specs: list[Any] = []
  for i, (spec, aval, sharding) in enumerate(
      zip(flat_specs, in_avals, in_shardings)
  ):
    if i >= num_weight_leaves and i in eligible_indices:
      shape, spec = _plan_input_leaf(
          spec,
          aval,
          sharding,
          enable_input_r1=enable_input_r1,
          transpose_nchw=_should_transpose_nhwc_input(
              aval, max_transpose_channels
          ),
      )
    else:
      shape = None
    restored_shapes.append(shape)
    updated_specs.append(spec)
  return restored_shapes, updated_specs


def _plan_all_outputs(
    out_avals: Sequence[jax.core.ShapedArray],
    out_shardings: Sequence[jax.sharding.NamedSharding | None],
    *,
    enable_output_r1: bool,
) -> list[bool]:
  """Plans output R1 flattening across output leaves."""
  return [
      enable_output_r1
      and _is_byte_addressable_dtype(aval.dtype)
      and len(aval.shape) >= 2
      and getattr(aval, "memory_space", None) != jax.memory.Space.Host
      and _can_optimize_sharding(sharding)
      and _can_optimize_sharding(getattr(aval, "sharding", None))
      for aval, sharding in zip(out_avals, out_shardings)
  ]


def _make_wrapped_fn(
    fun_jax: Callable[..., Any],
    in_tree: jax.tree_util.PyTreeDef,
    out_tree: jax.tree_util.PyTreeDef,
    restored_input_shapes: Sequence[tuple[int, ...] | None],
    output_flatten_flags: Sequence[bool],
    transposed_indices: frozenset[int],
) -> Callable[..., Any]:
  """Wraps `fun_jax` with TPU input restoration and output R1 reshape."""

  @functools.wraps(fun_jax)
  def wrapped_fn(*args: Any, **kwargs: Any) -> Any:
    restored = [
        jnp.reshape(arg, shape) if shape is not None else arg
        for arg, shape in zip(
            in_tree.flatten_up_to((args, kwargs)),
            restored_input_shapes,
        )
    ]
    restored = [
        jnp.transpose(arg, NCHW_TO_NHWC_PERM)
        if i in transposed_indices
        else arg
        for i, arg in enumerate(restored)
    ]
    args, kwargs = jax.tree.unflatten(in_tree, restored)
    out = fun_jax(*args, **kwargs)
    return out_tree.unflatten([
        jnp.reshape(leaf, (-1,)) if flatten else leaf
        for leaf, flatten in zip(
            out_tree.flatten_up_to(out),
            output_flatten_flags,
        )
    ])

  return wrapped_fn


def build_tpu_io_optimization_plan(
    fun_jax: Callable[..., Any],
    args_spec: Sequence[Any],
    kwargs_spec: dict[str, Any],
    *,
    num_weight_leaves: int = 0,
    model_inputs_layout: Sequence[jax_layout.Layout | None] | None = None,
    num_input_aliased_output: int = 0,
    enable_input_r1_optimization: bool = False,
    enable_output_r1_optimization: bool = False,
    max_transpose_channels: int = 0,
) -> TpuIoOptimizationPlan | None:
  """Builds a wrapped JAX function and specs for TPU I/O shape optimizations.

  Args:
    fun_jax: JAX function (raw or `jax.jit`-wrapped) to optimize.
    args_spec: Positional input specs used to trace `fun_jax`.
    kwargs_spec: Keyword input specs used to trace `fun_jax`.
    num_weight_leaves: Leading flat weight leaf count (never optimized).
    model_inputs_layout: Optional explicit layouts; skips optimization if set.
    num_input_aliased_output: Trailing donated output argument count.
    enable_input_r1_optimization: Whether to flatten rank >= 2 user inputs.
    enable_output_r1_optimization: Whether to flatten rank >= 2 outputs.
    max_transpose_channels: Max channel size `C` for NHWC-to-NCHW transpose.

  Returns:
    A `TpuIoOptimizationPlan` if at least one leaf is optimized, else `None`.

  Raises:
    ValueError: If `enable_output_r1_optimization` is enabled alongside output
      buffer donation (`num_input_aliased_output > 0`).
  """
  if not (
      enable_input_r1_optimization
      or enable_output_r1_optimization
      or max_transpose_channels > 0
  ):
    return None
  if enable_output_r1_optimization and num_input_aliased_output > 0:
    raise ValueError(
        "Output R1 optimization is incompatible with output donation"
        " (use_input_aliasing=True)."
    )
  if not _is_pre_trace_eligible(fun_jax, model_inputs_layout):
    return None
  flat_specs, in_tree = jax.tree.flatten((tuple(args_spec), kwargs_spec))
  jitted_fn = (
      fun_jax if isinstance(fun_jax, jax.stages.Wrapped) else jax.jit(fun_jax)
  )
  traced = jitted_fn.trace(*args_spec, **kwargs_spec)
  in_avals: list[jax.core.ShapedArray] = jax.tree.leaves(traced.in_avals)
  out_avals: list[jax.core.ShapedArray] = jax.tree.leaves(traced.out_avals)
  traced_params: dict[str, Any] = getattr(traced, "_params")
  num_consts = len(traced.jaxpr.in_avals) - len(in_avals)
  # Public `Traced.donate_argnums` misaligns indices when the trace has
  # closed-over consts, and `Traced.out_info` drops `Layout.AUTO` and
  # synthesizes `AbstractMesh` shardings for omitted `Explicit`/`Manual`
  # outputs, so read `donated_invars`, `out_shardings`, and `out_layouts`
  # directly from `_params`.
  donated = traced_params["donated_invars"][num_consts:]
  in_shardings = _resolve_shardings(
      traced_params["in_shardings"][num_consts:],
      [getattr(spec, "sharding", None) for spec in flat_specs],
  )
  out_shardings = _resolve_shardings(traced_params["out_shardings"])
  num_pos_leaves = len(jax.tree.leaves(tuple(args_spec)))
  if (
      _has_symbolic_dim(in_avals)
      or in_shardings is None
      or out_shardings is None
      or any(
          s is None
          and getattr(aval, "memory_space", None) == jax.memory.Space.Host
          for s, aval in zip(
              (*in_shardings, *out_shardings), (*in_avals, *out_avals)
          )
      )
      or (kwargs_spec and any(s is not None for s in in_shardings))
      or any(donated[num_pos_leaves:])
      or _has_custom_layout(
          flat_specs,
          traced_params["in_layouts"][num_consts:],
          traced_params["out_layouts"],
          traced.jaxpr,
      )
  ):
    return None
  keep_unused = bool(traced_params["keep_unused"])
  kept_vars = (
      frozenset(range(len(in_avals)))
      if keep_unused
      else _compute_kept_vars(traced, num_consts)
  )
  donated_indices = {i for i, is_donated in enumerate(donated) if is_donated}
  restored_shapes, updated_specs = _plan_all_inputs(
      flat_specs,
      in_avals,
      in_shardings,
      num_weight_leaves=num_weight_leaves,
      eligible_indices=kept_vars - donated_indices,
      enable_input_r1=enable_input_r1_optimization,
      max_transpose_channels=max_transpose_channels,
  )
  out_flags = _plan_all_outputs(
      out_avals,
      out_shardings,
      enable_output_r1=enable_output_r1_optimization and not any(donated),
  )
  has_in_opt = any(shape is not None for shape in restored_shapes)
  has_out_opt = any(out_flags)
  if not has_in_opt and not has_out_opt:
    return None
  transposed = frozenset(
      i
      for i, (shape, aval) in enumerate(zip(restored_shapes, in_avals))
      if shape is not None
      and _should_transpose_nhwc_input(aval, max_transpose_channels)
  )
  opt_args, opt_kwargs = jax.tree.unflatten(in_tree, updated_specs)
  wrapped_fn = _make_wrapped_fn(
      fun_jax,
      in_tree,
      traced.out_tree,
      restored_shapes,
      out_flags,
      transposed,
  )
  args_donated, _ = jax.tree.unflatten(in_tree, donated)
  donate_argnums = tuple(
      i for i, arg in enumerate(args_donated) if any(jax.tree.leaves(arg))
  )
  jit_kwargs = _make_jit_kwargs(
      in_tree,
      traced.out_tree,
      [
          spec.sharding if shape is not None else sharding
          for shape, spec, sharding in zip(
              restored_shapes, updated_specs, in_shardings
          )
      ],
      [
          _collapse_batch_sharding(sharding) if flatten else sharding
          for flatten, sharding in zip(out_flags, out_shardings)
      ],
      donate_argnums=donate_argnums,
      keep_unused=keep_unused,
  )
  return TpuIoOptimizationPlan(
      wrapped_fn=jax.jit(wrapped_fn, **jit_kwargs),
      args_spec=opt_args,
      kwargs_spec=opt_kwargs,
      has_input_optimization=has_in_opt,
      has_output_optimization=has_out_opt,
      transposed_input_leaf_indices=transposed,
  )
