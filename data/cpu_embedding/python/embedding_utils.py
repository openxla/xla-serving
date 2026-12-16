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

"""Generic JAX Data preprocessor execution graph builder for CPU embedding lookups."""

from collections.abc import Mapping, Sequence, Set as AbstractSet
import math
from typing import Any

import numpy as np

from data.kernels.cpu_embedding import cpu_embedding_module
from data.ops import packing
from data.processor.proto import transform_config_pb2
from data.processor.python import composite_processor_pybind
from data.processor.python import shape_dtype_struct
from xla_saved_model._src.processors import composite_processor


_ROW_POINTER_DTYPES = frozenset((np.dtype(np.int32), np.dtype(np.int64)))
_WEIGHT_DTYPE = np.dtype(np.float32)


def _to_partial_shape(
    arg_name: str, key: str, spec: Any
) -> tuple[int | None, ...]:
  """Returns normalized partial dims for spec, or raises ValueError."""
  shape = getattr(spec, 'shape', None)
  if (
      shape is None
      or isinstance(shape, (str, bytes, bytearray))
      or getattr(shape, 'rank', 0) is None
  ):
    raise ValueError(
        f'{arg_name} entry {key!r} must have a ranked tensor shape '
        f'(got {shape!r}).'
    )
  try:
    return shape_dtype_struct.to_partial_shape(shape)
  except TypeError as exc:
    raise ValueError(
        f'{arg_name} entry {key!r} must have a valid tensor shape '
        f'(got {shape!r}).'
    ) from exc
  except ValueError as exc:
    raise ValueError(
        f'{arg_name} entry {key!r} has invalid shape {shape!r}: {exc}'
    ) from exc


def _try_numpy_dtype(spec: Any) -> np.dtype[Any] | None:
  """Returns the NumPy dtype for spec, or None if missing/unconvertible."""
  raw_dtype = getattr(spec, 'dtype', None)
  if raw_dtype is None:
    return None
  try:
    return np.dtype(raw_dtype)
  except (TypeError, ValueError):
    return None


def _has_fewer_than_two_elements(shape: Sequence[int | None]) -> bool:
  """Returns True if a normalized partial shape holds fewer than 2 items."""
  if any(dim == 0 for dim in shape):
    return True
  known_dims = [dim for dim in shape if dim is not None]
  return len(known_dims) == len(shape) and math.prod(known_dims) < 2


def _is_inferred_row_pointer_spec(spec: Any) -> bool:
  """Returns True if spec is a 1D int32/int64 tensor usable as row splits."""
  try:
    partial_shape = _to_partial_shape('', '', spec)
  except ValueError:
    return False
  return (
      len(partial_shape) == 1
      and _try_numpy_dtype(spec) in _ROW_POINTER_DTYPES
      and not _has_fewer_than_two_elements(partial_shape)
  )


def _validate_row_pointer_spec(key: str, spec: Any) -> None:
  """Validates that a row-pointer input spec matches kernel constraints."""
  partial_shape = _to_partial_shape('row_pointer_keys', key, spec)
  if not partial_shape:
    raise ValueError(
        f'row_pointer_keys entry {key!r} must be at least 1D (got scalar).'
    )
  dtype = _try_numpy_dtype(spec)
  if dtype not in _ROW_POINTER_DTYPES:
    actual = dtype if dtype is not None else getattr(spec, 'dtype', None)
    raise ValueError(
        f'row_pointer_keys entry {key!r} must have int32 or int64 dtype '
        f'(got {actual}).'
    )
  if _has_fewer_than_two_elements(partial_shape):
    raise ValueError(
        f'row_pointer_keys entry {key!r} must have at least 2 elements '
        f'(got shape {spec.shape}).'
    )


def _validate_weight_spec(key: str, spec: Any) -> None:
  """Validates that a non-empty weight input spec has float32 dtype."""
  partial_shape = _to_partial_shape('weight_keys', key, spec)
  if any(dim == 0 for dim in partial_shape):
    return
  dtype = _try_numpy_dtype(spec)
  if dtype != _WEIGHT_DTYPE:
    actual = dtype if dtype is not None else getattr(spec, 'dtype', None)
    raise ValueError(
        f'weight_keys entry {key!r} must have float32 dtype (got {actual}).'
    )


def _normalize_key_sequence(
    arg_name: str,
    keys: Sequence[str],
    input_signature: Mapping[str, Any],
    expected_len: int,
    *,
    allow_empty: bool = False,
) -> list[str]:
  """Validates an explicit key sequence against feature count and signature."""
  if isinstance(keys, (str, bytes, bytearray)) or not isinstance(
      keys, Sequence
  ):
    raise TypeError(
        f'{arg_name} must be a sequence of strings, got {type(keys).__name__}.'
    )
  resolved = list(keys)
  if any(not isinstance(key, str) for key in resolved):
    raise TypeError(f'{arg_name} entries must be strings.')
  if allow_empty and not resolved:
    return []
  if len(resolved) != expected_len:
    raise ValueError(
        f'{arg_name} length ({len(resolved)}) must match feature_specs length '
        f'({expected_len}).'
    )
  missing = list(
      dict.fromkeys(key for key in resolved if key not in input_signature)
  )
  if missing:
    raise ValueError(f'{arg_name} not found in input_signature: {missing}')
  return resolved


def _reject_key_overlap(
    arg_name: str,
    keys: Sequence[str],
    other_name: str,
    other_keys: AbstractSet[str],
) -> None:
  """Raises ValueError if any key appears in both input roles."""
  overlap = list(dict.fromkeys(key for key in keys if key in other_keys))
  if overlap:
    raise ValueError(f'{arg_name} cannot overlap {other_name}: {overlap}')


def _resolve_sparse_keys(
    input_signature: Mapping[str, Any],
    feature_names: Sequence[str],
    row_pointer_keys: Sequence[str] | None,
    weight_keys: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
  """Resolves and validates CSR row-pointer and optional weight input keys."""
  feature_name_set = set(feature_names)
  if weight_keys is None:
    resolved_weight_keys: list[str] = []
  else:
    resolved_weight_keys = _normalize_key_sequence(
        'weight_keys',
        weight_keys,
        input_signature,
        len(feature_names),
        allow_empty=True,
    )
    _reject_key_overlap(
        'weight_keys',
        resolved_weight_keys,
        'feature_specs',
        feature_name_set,
    )

  weight_key_set = set(resolved_weight_keys)
  resolved_rp_keys: list[str] | None = None
  if row_pointer_keys is not None:
    resolved_rp_keys = _normalize_key_sequence(
        'row_pointer_keys',
        row_pointer_keys,
        input_signature,
        len(feature_names),
    )
    _reject_key_overlap(
        'row_pointer_keys',
        resolved_rp_keys,
        'feature_specs',
        feature_name_set,
    )
    _reject_key_overlap(
        'row_pointer_keys',
        resolved_rp_keys,
        'weight_keys',
        weight_key_set,
    )
    for key in dict.fromkeys(resolved_weight_keys):
      _validate_weight_spec(key, input_signature[key])
    for key in dict.fromkeys(resolved_rp_keys):
      _validate_row_pointer_spec(key, input_signature[key])
  else:
    for key in dict.fromkeys(resolved_weight_keys):
      _validate_weight_spec(key, input_signature[key])
    excluded_keys = feature_name_set | weight_key_set
    candidate = [f'{fn}_1' for fn in feature_names]
    if all(
        key in input_signature
        and key not in excluded_keys
        and _is_inferred_row_pointer_spec(input_signature[key])
        for key in candidate
    ):
      resolved_rp_keys = candidate
    else:
      raise ValueError(
          'row_pointer_keys must be provided when dense_lookup=False (or '
          "input_signature must contain 1D int32/int64 '<feature>_1' keys for "
          'each feature).'
      )

  return resolved_rp_keys, resolved_weight_keys


def build_embedding_lookup(
    name: str,
    input_signature: Mapping[str, Any],
    feature_specs: Sequence[Mapping[str, Any]],
    jce_resource: Any,
    embedding_dim: int | None = None,
    dense_lookup: bool = True,
    row_pointer_keys: Sequence[str] | None = None,
    weight_keys: Sequence[str] | None = None,
) -> composite_processor.CompositeProcessor:
  """Builds a generic preprocessor CompositeProcessor for CPU embedding lookups.

  Args:
    name: Preprocessor name (e.g. 'jce_preprocessor').
    input_signature: Dictionary mapping feature name to ShapeDtypeStruct.
    feature_specs: List of feature specifications containing 'name',
      'table_name', and optional 'max_sequence_length'.
    jce_resource: CpuEmbeddingResource containing embedding tables.
    embedding_dim: Optional embedding vector dimension. Defaults to None
      (auto-inferred from jce_resource.embedding_dim).
    dense_lookup: If True, uses the fast-path dense lookup with empty row
      pointers & weights. If False, packs CSR row pointers and optional weights.
    row_pointer_keys: Input signature keys for per-feature CSR row pointers
      (aligned with feature_specs) when dense_lookup=False; must be None when
      dense_lookup=True. Keys must be disjoint from feature_specs and
      weight_keys (duplicates within row_pointer_keys are allowed for shared
      row pointers), and reference at-least-1D int32/int64 tensors not
      statically guaranteed to have fewer than 2 elements. If None when
      dense_lookup=False, infers '<feature>_1' (Neptune ragged wire format)
      for every feature when all candidates are 1D int32/int64 entries (not
      statically guaranteed to have fewer than 2 elements) disjoint from
      feature_specs and weight_keys. Consumed keys are excluded from
      passthrough outputs.
    weight_keys: Optional input signature keys for per-feature CSR weights
      (aligned with feature_specs) when dense_lookup=False; must be None when
      dense_lookup=True. If None or an empty sequence in sparse mode, performs
      unweighted CSR lookups with an empty weights vector. Otherwise, must
      have one key per feature, be disjoint from feature_specs and
      row_pointer_keys (duplicates within weight_keys are allowed), and
      reference float32 tensors (or statically empty tensors for unweighted
      features). Consumed keys are excluded from passthrough outputs.

  Returns:
    A CompositeProcessor instance wrapping the ExecutionGraph DAG.

  Raises:
    TypeError: If row_pointer_keys or weight_keys is a str/bytes/bytearray, is
      not a Sequence, or contains non-string entries when dense_lookup=False.
    ValueError: If feature_specs is empty, declared feature or sparse keys are
      missing from input_signature, sparse keys are non-None (including empty
      sequences) when dense_lookup=True, key lengths mismatch feature_specs,
      keys overlap across roles, omitted row_pointer_keys cannot be inferred,
      or row-pointer/weight specs violate kernel rank/dtype/size constraints.
  """
  if not feature_specs:
    raise ValueError('feature_specs must be non-empty.')

  if embedding_dim is None:
    embedding_dim = jce_resource.embedding_dim

  ordered_keys = sorted(input_signature.keys())
  key_to_index = {key: idx for idx, key in enumerate(ordered_keys)}
  feature_names = [f['name'] for f in feature_specs]
  missing_features = list(
      dict.fromkeys(fn for fn in feature_names if fn not in key_to_index)
  )
  if missing_features:
    raise ValueError(
        f'Feature(s) not found in input_signature: {missing_features}'
    )
  sparse_indices = [key_to_index[fn] for fn in feature_names]

  if dense_lookup:
    if row_pointer_keys is not None or weight_keys is not None:
      raise ValueError(
          'row_pointer_keys and weight_keys cannot be specified when '
          'dense_lookup=True.'
      )
    row_pointer_indices: list[int] = []
    weight_indices: list[int] = []
  else:
    resolved_rp_keys, resolved_weight_keys = _resolve_sparse_keys(
        input_signature, feature_names, row_pointer_keys, weight_keys
    )
    row_pointer_indices = [key_to_index[key] for key in resolved_rp_keys]
    weight_indices = [key_to_index[key] for key in resolved_weight_keys]

  consumed_indices = (
      set(sparse_indices) | set(row_pointer_indices) | set(weight_indices)
  )
  passthrough_indices = [
      idx for idx in range(len(ordered_keys)) if idx not in consumed_indices
  ]

  # 1. Prepare HostBuffer Packing Modules
  pack_ids_module = packing.PackHostBufferVectorModule(
      input_count=len(sparse_indices)
  )
  pack_rps_module = packing.PackHostBufferVectorModule(
      input_count=len(row_pointer_indices)
  )
  pack_weights_module = packing.PackHostBufferVectorModule(
      input_count=len(weight_indices)
  )

  # 2. Derive output shapes for Unpack Module
  unpack_output_shapes = []
  for f in feature_specs:
    seq_len = f.get('max_sequence_length', 0)
    if seq_len > 0:
      unpack_output_shapes.append([None, seq_len, embedding_dim])
    else:
      unpack_output_shapes.append([None, embedding_dim])

  jce_module = cpu_embedding_module.CpuEmbeddingModule(
      resource=jce_resource,
      feature_names=feature_names,
      output_feature_names=feature_names,
      output_shapes=unpack_output_shapes,
      dense_lookup=dense_lookup,
  )

  unpack_module = packing.UnpackHostBufferVectorModule(
      output_count=len(feature_specs),
      output_shapes=unpack_output_shapes,
  )

  # Initialize modules
  pack_ids_module.initialize(None)
  pack_rps_module.initialize(None)
  pack_weights_module.initialize(None)
  unpack_module.initialize(None)

  # 3. Construct ExecutionGraph DAG
  graph = composite_processor_pybind.ExecutionGraph()

  # Node 0: Pack IDs
  input_edges_ids = [
      composite_processor_pybind.GraphEdge.graph_input(idx)
      for idx in sparse_indices
  ]
  node_0_idx = graph.add_node(
      'pack_ids', pack_ids_module.transform, input_edges_ids
  )

  # Node 1: Pack RPs (empty input edges when dense_lookup=True)
  input_edges_rps = [
      composite_processor_pybind.GraphEdge.graph_input(idx)
      for idx in row_pointer_indices
  ]
  node_1_idx = graph.add_node(
      'pack_rps', pack_rps_module.transform, input_edges_rps
  )

  # Node 2: Pack Weights (empty input edges when dense or unweighted CSR)
  input_edges_weights = [
      composite_processor_pybind.GraphEdge.graph_input(idx)
      for idx in weight_indices
  ]
  node_2_idx = graph.add_node(
      'pack_weights', pack_weights_module.transform, input_edges_weights
  )

  # Node 3: JCE Lookup
  input_edges_jce = [
      composite_processor_pybind.GraphEdge.node_output(node_0_idx, 0),
      composite_processor_pybind.GraphEdge.node_output(node_1_idx, 0),
      composite_processor_pybind.GraphEdge.node_output(node_2_idx, 0),
  ]
  node_3_idx = graph.add_node(
      'jce_lookup', jce_module.transform, input_edges_jce
  )

  # Node 4: Unpack
  input_edges_unpack = [
      composite_processor_pybind.GraphEdge.node_output(node_3_idx, 0)
  ]
  node_4_idx = graph.add_node(
      'unpack', unpack_module.transform, input_edges_unpack
  )

  output_edges = [
      composite_processor_pybind.GraphEdge.node_output(node_4_idx, i)
      for i in range(len(feature_specs))
  ] + [
      composite_processor_pybind.GraphEdge.graph_input(idx)
      for idx in passthrough_indices
  ]
  graph.set_outputs(output_edges)

  # 4. Construct Output Signature & IO Structure for ExecutionGraph

  output_signature = []
  for f in feature_specs:
    seq_len = f.get('max_sequence_length', 0)
    if seq_len > 0:
      output_signature.append(
          shape_dtype_struct.ShapeDtypeStruct(
              shape=(None, seq_len, embedding_dim), dtype=np.float32
          )
      )
    else:
      output_signature.append(
          shape_dtype_struct.ShapeDtypeStruct(
              shape=(None, embedding_dim), dtype=np.float32
          )
      )

  for idx in passthrough_indices:
    key = ordered_keys[idx]
    output_signature.append(input_signature[key])

  io_structure = transform_config_pb2.GraphIOStructureProto()
  io_structure.input_structure.CopyFrom(
      composite_processor._tree_to_proto(input_signature)
  )
  io_structure.output_structure.CopyFrom(
      composite_processor._tree_to_proto(output_signature)
  )
  graph.io_structure = io_structure

  return composite_processor.CompositeProcessor.from_graph(
      name=name,
      graph=graph,
      assets=jce_resource.export_assets(),
  )
