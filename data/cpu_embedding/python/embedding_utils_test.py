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

"""Unit tests for generic_embedding_graph module."""

import types

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from xla_serving_data.cpu_embedding.python import embedding_utils
from xla_serving_data.kernels.cpu_embedding import cpu_embedding_module
from xla_serving_data.processor.python import composite_processor_pybind
from xla_serving_data.processor.python import shape_dtype_struct


class EmbeddingUtilsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.table_data = {
        "table_0": (
            np.random.uniform(-1.0, 1.0, size=(100, 64)).astype(np.float32)
        )
    }
    self.combine_modes = {"table_0": "MEAN"}
    self.feature_specs = [
        {"name": "feat_0", "table_name": "table_0", "max_sequence_length": 0}
    ]
    self.resource = cpu_embedding_module.CpuEmbeddingResource(
        self.table_data, self.combine_modes, self.feature_specs
    )

  def test_build_dense_2d_combined_features(self):
    feature_specs = [
        {"name": "feat_0", "table_name": "table_0", "max_sequence_length": 0},
    ]
    input_signature = {
        "feat_0": jax.ShapeDtypeStruct(shape=(2, 3), dtype=jnp.int32),
        "dense_features": jax.ShapeDtypeStruct(
            shape=(2, 13), dtype=jnp.float32
        ),
    }

    processor = embedding_utils.build_embedding_lookup(
        name="test_processor",
        input_signature=input_signature,
        feature_specs=feature_specs,
        jce_resource=self.resource,
        embedding_dim=64,
        dense_lookup=True,
    )

    self.assertIsNotNone(processor)
    prepared = processor.prepare(input_signature)
    self.assertLen(prepared.output_signature, 2)
    self.assertEqual(prepared.output_signature[0].shape, (None, 64))
    self.assertEqual(prepared.output_signature[1].shape, (2, 13))

  def test_build_3d_sequence_features(self):
    feature_specs = [
        {
            "name": "seq_feat",
            "table_name": "table_0",
            "max_sequence_length": 10,
        },
    ]
    input_signature = {
        "seq_feat": jax.ShapeDtypeStruct(shape=(2, 10), dtype=jnp.int32),
    }

    processor = embedding_utils.build_embedding_lookup(
        name="test_seq_processor",
        input_signature=input_signature,
        feature_specs=feature_specs,
        jce_resource=self.resource,
        embedding_dim=64,
        dense_lookup=True,
    )

    self.assertIsNotNone(processor)
    prepared = processor.prepare(input_signature)
    self.assertLen(prepared.output_signature, 1)
    self.assertEqual(prepared.output_signature[0].shape, (None, 10, 64))

  def test_build_mixed_pipeline(self):
    feature_specs = [
        {"name": "feat_0", "table_name": "table_0", "max_sequence_length": 0},
        {"name": "seq_feat", "table_name": "table_0", "max_sequence_length": 5},
    ]
    input_signature = {
        "feat_0": jax.ShapeDtypeStruct(shape=(2, 3), dtype=jnp.int32),
        "seq_feat": jax.ShapeDtypeStruct(shape=(2, 5), dtype=jnp.int32),
        "dense_passthrough": jax.ShapeDtypeStruct(
            shape=(2, 8), dtype=jnp.float32
        ),
    }

    processor = embedding_utils.build_embedding_lookup(
        name="test_mixed_processor",
        input_signature=input_signature,
        feature_specs=feature_specs,
        jce_resource=self.resource,
        embedding_dim=64,
        dense_lookup=True,
    )

    self.assertIsNotNone(processor)
    prepared = processor.prepare(input_signature)
    self.assertLen(prepared.output_signature, 3)
    # Output 0: 2D combined feat_0 -> (None, 64)
    self.assertEqual(prepared.output_signature[0].shape, (None, 64))
    # Output 1: 3D sequence seq_feat -> (None, 5, 64)
    self.assertEqual(prepared.output_signature[1].shape, (None, 5, 64))
    # Output 2: Passthrough dense_passthrough -> (2, 8)
    self.assertEqual(prepared.output_signature[2].shape, (2, 8))

  def test_build_with_dynamic_input_signature(self):
    feature_specs = [
        {"name": "feat_0", "table_name": "table_0", "max_sequence_length": 0},
        {"name": "seq_feat", "table_name": "table_0", "max_sequence_length": 5},
    ]
    input_signature = {
        "feat_0": shape_dtype_struct.ShapeDtypeStruct(
            shape=(None, 3), dtype=np.int32
        ),
        "seq_feat": shape_dtype_struct.ShapeDtypeStruct(
            shape=(None, 5), dtype=np.int32
        ),
        "dense_passthrough": shape_dtype_struct.ShapeDtypeStruct(
            shape=(None, 8), dtype=np.float32
        ),
    }

    processor = embedding_utils.build_embedding_lookup(
        name="test_dynamic_processor",
        input_signature=input_signature,
        feature_specs=feature_specs,
        jce_resource=self.resource,
        embedding_dim=64,
        dense_lookup=True,
    )

    prepared = processor.prepare(input_signature)
    self.assertLen(prepared.output_signature, 3)
    self.assertEqual(prepared.output_signature[0].shape, (None, 64))
    self.assertEqual(prepared.output_signature[1].shape, (None, 5, 64))
    self.assertEqual(prepared.output_signature[2].shape, (None, 8))

  def _to_numpy(self, value) -> np.ndarray:
    buf = value.as_encapsulated_type()
    self.assertIsInstance(buf, composite_processor_pybind.HostBuffer)
    return np.from_dlpack(buf).copy()

  def _run_processor(self, processor, inputs_by_name) -> list[np.ndarray]:
    flat_inputs = [
        composite_processor_pybind.Value(
            composite_processor_pybind.HostBuffer.from_dlpack(inputs_by_name[k])
        )
        for k in sorted(inputs_by_name.keys())
    ]
    outputs = processor._composite_processor.process(flat_inputs)
    return [self._to_numpy(out) for out in outputs]

  def test_build_dense_1d_univalent_features(self):
    sds = shape_dtype_struct.ShapeDtypeStruct
    sig = {
        "feat_0": sds((None,), np.int32),
        "dense": sds((None, 4), np.float32),
    }
    proc = embedding_utils.build_embedding_lookup(
        name="dense_1d",
        input_signature=sig,
        feature_specs=[{"name": "feat_0", "table_name": "table_0"}],
        jce_resource=self.resource,
        embedding_dim=64,
        dense_lookup=True,
    )
    prepared = proc.prepare(sig)
    self.assertLen(prepared.output_signature, 2)
    self.assertEqual(prepared.output_signature[0].shape, (None, 64))
    self.assertEqual(prepared.output_signature[1].shape, (None, 4))

  def test_build_sparse_csr_wiring(self):
    sds = shape_dtype_struct.ShapeDtypeStruct
    specs = [{"name": "feat_0", "table_name": "table_0"}]
    # Sorted keys: ['dense'(0), 'feat_0'(1), 'feat_0_1'(2), 'feat_0_w'(3)]
    cases = [
        (
            "explicit_unweighted",
            {
                "dense": sds((None, 8), np.float32),
                "feat_0": sds((None,), np.int32),
                "feat_0_rp": sds((None,), np.int64),
            },
            ["feat_0_rp"],
            None,
            [1],
            [2],
            [],
            (None, 8),
        ),
        (
            "inferred_unweighted",
            {
                "dense": sds((None, 4), np.float32),
                "feat_0": sds((None,), np.int32),
                "feat_0_1": sds((None,), np.int64),
            },
            None,
            None,
            [1],
            [2],
            [],
            (None, 4),
        ),
        (
            "explicit_weighted",
            {
                "dense": sds((None, 4), np.float32),
                "feat_0": sds((None,), np.int32),
                "feat_0_rp": sds((None,), np.int64),
                "feat_0_w": sds((None,), np.float32),
            },
            ["feat_0_rp"],
            ["feat_0_w"],
            [1],
            [2],
            [3],
            (None, 4),
        ),
        (
            "inferred_rp_explicit_weights",
            {
                "dense": sds((None, 4), np.float32),
                "feat_0": sds((None,), np.int32),
                "feat_0_1": sds((None,), np.int64),
                "feat_0_w": sds((None,), np.float32),
            },
            None,
            ["feat_0_w"],
            [1],
            [2],
            [3],
            (None, 4),
        ),
    ]
    for (
        case_name,
        sig,
        rp_keys,
        w_keys,
        exp_ids,
        exp_rps,
        exp_w,
        pass_shape,
    ) in cases:
      with self.subTest(case=case_name):
        proc = embedding_utils.build_embedding_lookup(
            name=f"sparse_{case_name}",
            input_signature=sig,
            feature_specs=specs,
            jce_resource=self.resource,
            embedding_dim=64,
            dense_lookup=False,
            row_pointer_keys=rp_keys,
            weight_keys=w_keys,
        )
        prepared = proc.prepare(sig)
        self.assertLen(prepared.output_signature, 2)
        self.assertEqual(prepared.output_signature[0].shape, (None, 64))
        self.assertEqual(prepared.output_signature[1].shape, pass_shape)
        self.assertEqual(prepared.config.output_edges[1].source_index, 0)
        nodes = {t.name: t for t in prepared.config.transforms}
        self.assertEqual(
            [e.source_index for e in nodes["pack_ids"].input_edges], exp_ids
        )
        self.assertEqual(
            [e.source_index for e in nodes["pack_rps"].input_edges], exp_rps
        )
        self.assertEqual(
            [e.source_index for e in nodes["pack_weights"].input_edges], exp_w
        )

  def test_execute_sparse_and_1d_dense(self):
    sds = shape_dtype_struct.ShapeDtypeStruct
    table_a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    table_b = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    # Intentionally unsorted feature_specs order (feat_z before feat_a).
    specs = [
        {"name": "feat_z", "table_name": "table_b", "max_sequence_length": 0},
        {"name": "feat_a", "table_name": "table_a", "max_sequence_length": 0},
    ]
    resource = cpu_embedding_module.CpuEmbeddingResource(
        {"table_a": table_a, "table_b": table_b},
        {"table_a": "SUM", "table_b": "SUM"},
        specs,
    )
    self.addCleanup(resource.close)
    dense_in = np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)

    # 1. Sparse unweighted (inferred _1, explicit weight_keys=[], int64 RPs).
    sparse_sig = {
        "feat_a": sds((None,), np.int32),
        "feat_a_1": sds((None,), np.int64),
        "feat_z": sds((None,), np.int64),
        "feat_z_1": sds((None,), np.int64),
        "dense": sds((None, 2), np.float32),
    }
    unweighted = embedding_utils.build_embedding_lookup(
        name="exec_sparse_unweighted",
        input_signature=sparse_sig,
        feature_specs=specs,
        jce_resource=resource,
        embedding_dim=2,
        dense_lookup=False,
        weight_keys=[],
    )
    out_z, out_a, out_dense = self._run_processor(
        unweighted,
        {
            "feat_a": np.array([0, 2], dtype=np.int32),
            "feat_a_1": np.array([0, 2, 2], dtype=np.int64),
            "feat_z": np.array([1, 0], dtype=np.int64),
            "feat_z_1": np.array([0, 1, 2], dtype=np.int64),
            "dense": dense_in,
        },
    )
    np.testing.assert_allclose(out_z, [[30.0, 40.0], [10.0, 20.0]])
    np.testing.assert_allclose(out_a, [[6.0, 8.0], [0.0, 0.0]])
    np.testing.assert_allclose(out_dense, dense_in)

    # 2. Sparse weighted with explicit keys.
    weighted_sig = {
        **sparse_sig,
        "feat_a_w": sds((None,), np.float32),
        "feat_z_w": sds((None,), np.float32),
    }
    weighted = embedding_utils.build_embedding_lookup(
        name="exec_sparse_weighted",
        input_signature=weighted_sig,
        feature_specs=specs,
        jce_resource=resource,
        embedding_dim=2,
        dense_lookup=False,
        row_pointer_keys=["feat_z_1", "feat_a_1"],
        weight_keys=["feat_z_w", "feat_a_w"],
    )
    w_z, w_a, w_dense = self._run_processor(
        weighted,
        {
            "feat_a": np.array([0, 1], dtype=np.int32),
            "feat_a_1": np.array([0, 2, 2], dtype=np.int64),
            "feat_a_w": np.array([2.0, 3.0], dtype=np.float32),
            "feat_z": np.array([1], dtype=np.int64),
            "feat_z_1": np.array([0, 0, 1], dtype=np.int64),
            "feat_z_w": np.array([0.5], dtype=np.float32),
            "dense": dense_in,
        },
    )
    np.testing.assert_allclose(w_z, [[0.0, 0.0], [15.0, 20.0]])
    np.testing.assert_allclose(w_a, [[11.0, 16.0], [0.0, 0.0]])
    np.testing.assert_allclose(w_dense, dense_in)

    # 3. Shared row-pointer and weight keys across two co-ragged features.
    # Sorted keys: ['dense'(0), 'feat_a'(1), 'feat_z'(2), 'shared_rp'(3),
    #               'shared_w'(4)]
    shared_sig = {
        "dense": sds((None, 2), np.float32),
        "feat_a": sds((None,), np.int32),
        "feat_z": sds((None,), np.int64),
        "shared_rp": sds((None,), np.int64),
        "shared_w": sds((None,), np.float32),
    }
    shared_proc = embedding_utils.build_embedding_lookup(
        name="exec_shared_keys",
        input_signature=shared_sig,
        feature_specs=specs,
        jce_resource=resource,
        embedding_dim=2,
        dense_lookup=False,
        row_pointer_keys=["shared_rp", "shared_rp"],
        weight_keys=["shared_w", "shared_w"],
    )
    prep_shared = shared_proc.prepare(shared_sig)
    self.assertLen(prep_shared.output_signature, 3)
    self.assertEqual(prep_shared.config.output_edges[2].source_index, 0)
    shared_nodes = {t.name: t for t in prep_shared.config.transforms}
    self.assertEqual(
        [e.source_index for e in shared_nodes["pack_rps"].input_edges], [3, 3]
    )
    self.assertEqual(
        [e.source_index for e in shared_nodes["pack_weights"].input_edges],
        [4, 4],
    )
    s_z, s_a, s_dense = self._run_processor(
        shared_proc,
        {
            "dense": dense_in,
            "feat_a": np.array([0, 1], dtype=np.int32),
            "feat_z": np.array([1, 0], dtype=np.int64),
            "shared_rp": np.array([0, 2, 2], dtype=np.int64),
            "shared_w": np.array([2.0, 0.5], dtype=np.float32),
        },
    )
    np.testing.assert_allclose(s_z, [[65.0, 90.0], [0.0, 0.0]])
    np.testing.assert_allclose(s_a, [[3.5, 6.0], [0.0, 0.0]])
    np.testing.assert_allclose(s_dense, dense_in)

    # 4. Explicit 2D int32 row pointers + mixed weighted & (0,) empty weights.
    mixed_sig = {
        "feat_z": sds((None,), np.int32),
        "feat_z_rp": sds((None,), np.int32),
        "feat_z_w": sds((0,), np.int32),
        "feat_a": sds((None,), np.int32),
        "feat_a_rp": sds((1, 3), np.int32),
        "feat_a_w": sds((None,), np.float32),
    }
    mixed_proc = embedding_utils.build_embedding_lookup(
        name="exec_2d_i32_rp_mixed_w",
        input_signature=mixed_sig,
        feature_specs=specs,
        jce_resource=resource,
        embedding_dim=2,
        dense_lookup=False,
        row_pointer_keys=["feat_z_rp", "feat_a_rp"],
        weight_keys=["feat_z_w", "feat_a_w"],
    )
    self.assertLen(mixed_proc.prepare(mixed_sig).output_signature, 2)
    m_z, m_a = self._run_processor(
        mixed_proc,
        {
            "feat_z": np.array([1, 0], dtype=np.int32),
            "feat_z_rp": np.array([0, 1, 2], dtype=np.int32),
            "feat_z_w": np.array([], dtype=np.int32),
            "feat_a": np.array([0, 1], dtype=np.int32),
            "feat_a_rp": np.array([[0, 2, 2]], dtype=np.int32),
            "feat_a_w": np.array([2.0, 3.0], dtype=np.float32),
        },
    )
    np.testing.assert_allclose(m_z, [[30.0, 40.0], [10.0, 20.0]])
    np.testing.assert_allclose(m_a, [[11.0, 16.0], [0.0, 0.0]])

    # 5. 1D dense execution.
    dense_proc = embedding_utils.build_embedding_lookup(
        name="exec_dense_1d",
        input_signature={
            "feat_z": sds((None,), np.int32),
            "feat_a": sds((None,), np.int64),
            "dense": sds((None, 2), np.float32),
        },
        feature_specs=specs,
        jce_resource=resource,
        embedding_dim=2,
        dense_lookup=True,
    )
    d_z, d_a, d_pass = self._run_processor(
        dense_proc,
        {
            "feat_z": np.array([1, 0], dtype=np.int32),
            "feat_a": np.array([2, 1], dtype=np.int64),
            "dense": dense_in,
        },
    )
    np.testing.assert_allclose(d_z, [[30.0, 40.0], [10.0, 20.0]])
    np.testing.assert_allclose(d_a, [[5.0, 6.0], [3.0, 4.0]])
    np.testing.assert_allclose(d_pass, dense_in)

  def test_build_sparse_symbolic_and_large_int32_shapes(self):
    specs = [{"name": "feat_0", "table_name": "table_0"}]
    m, n = jax.export.symbolic_shape("m, n")
    sym_sig = {
        "feat_0": jax.ShapeDtypeStruct((m,), jnp.int32),
        "feat_0_1": jax.ShapeDtypeStruct((n,), jnp.int64),
        "feat_0_w": jax.ShapeDtypeStruct((m,), jnp.float32),
    }
    for case_name, rp_keys in [("inferred", None), ("explicit", ["feat_0_1"])]:
      with self.subTest(symbolic=case_name):
        proc = embedding_utils.build_embedding_lookup(
            name=f"sym_{case_name}",
            input_signature=sym_sig,
            feature_specs=specs,
            jce_resource=self.resource,
            embedding_dim=64,
            dense_lookup=False,
            row_pointer_keys=rp_keys,
            weight_keys=["feat_0_w"],
        )
        prepared = proc.prepare(sym_sig)
        self.assertLen(prepared.output_signature, 1)
        self.assertEqual(prepared.output_signature[0].shape, (None, 64))

    # Large np.int32 dims do not overflow during product check.
    overflow_sig = {
        "feat_0": shape_dtype_struct.ShapeDtypeStruct((None,), np.int32),
        "feat_0_rp": types.SimpleNamespace(
            shape=(np.int32(65536), np.int32(65536)), dtype=np.int64
        ),
    }
    self.assertIsNotNone(
        embedding_utils.build_embedding_lookup(
            name="no_int32_overflow",
            input_signature=overflow_sig,
            feature_specs=specs,
            jce_resource=self.resource,
            embedding_dim=64,
            dense_lookup=False,
            row_pointer_keys=["feat_0_rp"],
        )
    )

  def test_inferred_row_pointer_guards(self):
    sds = shape_dtype_struct.ShapeDtypeStruct
    s_i32, s_i64 = sds((None,), np.int32), sds((None,), np.int64)
    specs = [{"name": "feat_0", "table_name": "table_0"}]
    unranked = types.SimpleNamespace(rank=None)

    bad_candidates = [
        ("missing", {}),
        ("float32_1d", {"feat_0_1": sds((None,), np.float32)}),
        ("int64_2d", {"feat_0_1": sds((None, 2), np.int64)}),
        ("int64_len1", {"feat_0_1": sds((1,), np.int64)}),
        ("int64_empty", {"feat_0_1": sds((0,), np.int64)}),
        ("int64_scalar", {"feat_0_1": sds((), np.int64)}),
        ("none_spec", {"feat_0_1": None}),
        (
            "unranked",
            {"feat_0_1": types.SimpleNamespace(shape=unranked, dtype=np.int64)},
        ),
        (
            "bad_dtype",
            {"feat_0_1": types.SimpleNamespace(shape=(None,), dtype=object())},
        ),
    ]
    for case_name, extra in bad_candidates:
      with self.subTest(case=case_name):
        with self.assertRaisesRegex(
            ValueError, "row_pointer_keys must be provided"
        ):
          embedding_utils.build_embedding_lookup(
              name=f"bad_infer_{case_name}",
              input_signature={"feat_0": s_i32, **extra},
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
          )

    # Rejects inference when <feature>_1 is itself a lookup feature or weight.
    with self.assertRaisesRegex(
        ValueError, "row_pointer_keys must be provided"
    ):
      embedding_utils.build_embedding_lookup(
          name="infer_overlaps_feature",
          input_signature={"f": s_i32, "f_1": s_i32, "f_1_1": s_i64},
          feature_specs=[
              {"name": "f", "table_name": "table_0"},
              {"name": "f_1", "table_name": "table_0"},
          ],
          jce_resource=self.resource,
          dense_lookup=False,
      )

    with self.assertRaisesRegex(
        ValueError, "row_pointer_keys must be provided"
    ):
      embedding_utils.build_embedding_lookup(
          name="infer_overlaps_weight",
          input_signature={
              "feat_0": s_i32,
              "feat_0_1": sds((None,), np.float32),
          },
          feature_specs=specs,
          jce_resource=self.resource,
          dense_lookup=False,
          weight_keys=["feat_0_1"],
      )

  def test_build_validation_errors(self):
    sds = shape_dtype_struct.ShapeDtypeStruct
    s_i32, s_i64 = sds((None,), np.int32), sds((None,), np.int64)
    s_f32 = sds((None,), np.float32)
    specs = [{"name": "feat_0", "table_name": "table_0"}]
    sig = {"feat_0": s_i32, "feat_0_rp": s_i64, "feat_0_w": s_f32}

    value_error_cases = [
        (
            "empty_specs",
            sig,
            [],
            False,
            None,
            None,
            "feature_specs must be non-empty",
        ),
        (
            "missing_feat",
            {},
            specs,
            True,
            None,
            None,
            "not found in input_signature",
        ),
        (
            "dense_with_rp",
            sig,
            specs,
            True,
            ["feat_0_rp"],
            None,
            "cannot be specified",
        ),
        (
            "dense_with_empty_w",
            sig,
            specs,
            True,
            None,
            [],
            "cannot be specified",
        ),
        ("bad_rp_len", sig, specs, False, [], None, "row_pointer_keys length"),
        (
            "bad_w_len",
            sig,
            specs,
            False,
            ["feat_0_rp"],
            ["w1", "w2"],
            "weight_keys length",
        ),
        (
            "missing_rp",
            sig,
            specs,
            False,
            ["no_rp"],
            None,
            "row_pointer_keys not found",
        ),
        (
            "missing_w",
            sig,
            specs,
            False,
            ["feat_0_rp"],
            ["no_w"],
            "weight_keys not found",
        ),
        (
            "rp_overlaps_feat",
            sig,
            specs,
            False,
            ["feat_0"],
            None,
            "row_pointer_keys cannot overlap feature_specs",
        ),
        (
            "w_overlaps_feat",
            sig,
            specs,
            False,
            ["feat_0_rp"],
            ["feat_0"],
            "weight_keys cannot overlap feature_specs",
        ),
        (
            "rp_overlaps_w_f32",
            sig,
            specs,
            False,
            ["feat_0_w"],
            ["feat_0_w"],
            "row_pointer_keys cannot overlap weight_keys",
        ),
        (
            "rp_overlaps_w_i64",
            sig,
            specs,
            False,
            ["feat_0_rp"],
            ["feat_0_rp"],
            "row_pointer_keys cannot overlap weight_keys",
        ),
    ]
    for (
        case_name,
        in_sig,
        f_specs,
        dense,
        rp,
        w,
        err_regex,
    ) in value_error_cases:
      with self.subTest(case=case_name):
        with self.assertRaisesRegex(ValueError, err_regex):
          embedding_utils.build_embedding_lookup(
              name=f"err_{case_name}",
              input_signature=in_sig,
              feature_specs=f_specs,
              jce_resource=self.resource,
              dense_lookup=dense,
              row_pointer_keys=rp,
              weight_keys=w,
          )

    # Sequence / string type checks for row_pointer_keys and weight_keys.
    for case_name, bad_seq in [
        ("empty_str", ""),
        ("str", "feat_0_rp"),
        ("empty_bytes", b""),
        ("bytearray", bytearray(b"k")),
        ("set", {"feat_0_rp"}),
        ("none_entry", [None]),
        ("int_entry", [123]),
    ]:
      with self.subTest(bad_rp_type=case_name):
        with self.assertRaisesRegex(TypeError, "row_pointer_keys"):
          embedding_utils.build_embedding_lookup(
              name=f"bad_rp_type_{case_name}",
              input_signature=sig,
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
              row_pointer_keys=bad_seq,
          )
      with self.subTest(bad_w_type=case_name):
        with self.assertRaisesRegex(TypeError, "weight_keys"):
          embedding_utils.build_embedding_lookup(
              name=f"bad_w_type_{case_name}",
              input_signature=sig,
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
              row_pointer_keys=["feat_0_rp"],
              weight_keys=bad_seq,
          )

    # Explicit row-pointer spec validation errors.
    unranked = types.SimpleNamespace(rank=None)
    bad_rp_specs = [
        ("scalar", sds((), np.int64), "1D"),
        ("float32", s_f32, "int32 or int64"),
        ("bool", sds((None,), np.bool_), "int32 or int64"),
        ("len0", sds((0,), np.int64), "2 elem"),
        ("len1", sds((1,), np.int64), "2 elem"),
        ("2d_len1", sds((1, 1), np.int32), "2 elem"),
        ("zero_with_none", sds((0, None), np.int64), "2 elem"),
        (
            "unranked",
            types.SimpleNamespace(shape=unranked, dtype=np.int64),
            "ranked",
        ),
        (
            "none_shape",
            types.SimpleNamespace(shape=None, dtype=np.int64),
            "ranked",
        ),
        (
            "str_shape",
            types.SimpleNamespace(shape="abc", dtype=np.int64),
            "ranked",
        ),
        (
            "non_iterable",
            types.SimpleNamespace(shape=123, dtype=np.int64),
            "valid tensor shape",
        ),
        (
            "negative_dim",
            jax.ShapeDtypeStruct((-1,), jnp.int64),
            "invalid shape",
        ),
        (
            "none_dtype",
            types.SimpleNamespace(shape=(None,), dtype=None),
            "got None",
        ),
        (
            "bad_dtype",
            types.SimpleNamespace(shape=(None,), dtype=object()),
            "int32 or int64",
        ),
    ]
    for case_name, bad_spec, err_regex in bad_rp_specs:
      with self.subTest(bad_rp_spec=case_name):
        with self.assertRaisesRegex(ValueError, err_regex):
          embedding_utils.build_embedding_lookup(
              name=f"bad_rp_spec_{case_name}",
              input_signature={"feat_0": s_i32, "feat_0_rp": bad_spec},
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
              row_pointer_keys=["feat_0_rp"],
          )

    # Weight spec validation errors (explicit and omitted row_pointer_keys).
    for case_name, bad_w in [
        ("int32", s_i32),
        ("float64", sds((None,), np.float64)),
        ("none_dtype", types.SimpleNamespace(shape=(None,), dtype=None)),
        ("bool_dim", types.SimpleNamespace(shape=(False,), dtype=np.int32)),
    ]:
      with self.subTest(bad_w_spec=case_name):
        with self.assertRaisesRegex(ValueError, "must have float32 dtype"):
          embedding_utils.build_embedding_lookup(
              name=f"bad_w_spec_{case_name}",
              input_signature={
                  "feat_0": s_i32,
                  "feat_0_rp": s_i64,
                  "feat_0_w": bad_w,
              },
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
              row_pointer_keys=["feat_0_rp"],
              weight_keys=["feat_0_w"],
          )

    for case_name, inferred_sig in [
        (
            "with_inferred_rp",
            {"feat_0": s_i32, "feat_0_1": s_i64, "feat_0_w": s_i32},
        ),
        ("without_inferred_rp", {"feat_0": s_i32, "feat_0_w": s_i32}),
    ]:
      with self.subTest(inferred_rp_bad_w=case_name):
        with self.assertRaisesRegex(ValueError, "must have float32 dtype"):
          embedding_utils.build_embedding_lookup(
              name=f"bad_w_inferred_rp_{case_name}",
              input_signature=inferred_sig,
              feature_specs=specs,
              jce_resource=self.resource,
              dense_lookup=False,
              weight_keys=["feat_0_w"],
          )


if __name__ == "__main__":
  absltest.main()
