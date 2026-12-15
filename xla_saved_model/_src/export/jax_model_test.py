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

"""Tests for xla_saved_model._src.export.jax_model."""

from collections.abc import Mapping
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla_saved_model._src.core import test_utils
from xla_saved_model._src.export import jax_model


def _apply_fn(params, inputs):
  return inputs * params['w']


_BUNDLE = jax_model.ApplyFnBundle(apply_fn=_apply_fn)
_AUTO_LAYOUT_BUNDLE = jax_model.ApplyFnBundle(
    apply_fn=_apply_fn, enable_auto_layout=True
)


class JaxModelTest(parameterized.TestCase):

  def test_create_jax_model_with_bundle_and_params(self):
    bundle = jax_model.ApplyFnBundle(apply_fn=lambda p, x: x * p['w'])
    model = jax_model.JaxModel(
        name='test_model',
        apply_fn_bundle=bundle,
        params={'w': jnp.array(2.0)},
    )
    self.assertEqual(
        model._apply_fn_bundle[jax_model.DEFAULT_METHOD_KEY], bundle
    )
    self.assertEqual(model.params, {'w': jnp.array(2.0)})
    self.assertIsNone(model.jax_mesh)

  def test_create_jax_model_with_bundle_map_and_params(self):
    bundle = jax_model.ApplyFnBundle(apply_fn=lambda p, x: x * p['w'])
    model = jax_model.JaxModel(
        name='test_model',
        apply_fn_bundle={'another_key': bundle},
        params={'w': jnp.array(2.0)},
    )
    self.assertEqual(model._apply_fn_bundle['another_key'], bundle)

  def test_save_checkpoint_with_checkpoint_path_does_not_save_params(self):
    bundle = jax_model.ApplyFnBundle(apply_fn=lambda p, x: x * p['w'])
    model = jax_model.JaxModel(
        name='test_model',
        apply_fn_bundle=bundle,
        params={'w': jnp.array(2.0)},
        checkpoint_path='external/path/to/checkpoint',
    )
    temp_dir = self.create_tempdir().full_path
    result = model.save_checkpoint(
        export_path=temp_dir,
        checkpoint_path='checkpoints/test_model',
        weights_name='test_model_weights',
    )
    self.assertIn('test_model_weights', result)
    ext_val = result['test_model_weights']
    self.assertEqual(
        ext_val.data.file_system_location.string_path,
        'external/path/to/checkpoint',
    )
    # Verify no checkpoints were written to export_path
    export_path_entries = list(pathlib.Path(temp_dir).iterdir())
    self.assertEmpty(export_path_entries)

  def test_save_checkpoint_without_checkpoint_path_saves_params(self):
    bundle = jax_model.ApplyFnBundle(apply_fn=lambda p, x: x * p['w'])
    model = jax_model.JaxModel(
        name='test_model',
        apply_fn_bundle=bundle,
        params={'w': jnp.array(2.0)},
    )
    temp_dir = self.create_tempdir().full_path
    result = model.save_checkpoint(
        export_path=temp_dir,
        checkpoint_path='checkpoints',
        weights_name='weights',
    )
    self.assertIn('weights', result)
    ext_val = result['weights']
    self.assertEqual(
        ext_val.data.file_system_location.string_path,
        'checkpoints',
    )
    # Verify checkpoint was written to export_path / checkpoints
    self.assertTrue((pathlib.Path(temp_dir) / 'checkpoints').exists())

  def test_save_checkpoint_without_params_or_checkpoint_path(self):
    bundle = jax_model.ApplyFnBundle(apply_fn=lambda p, x: x * 2.0)
    model = jax_model.JaxModel(
        name='test_model',
        apply_fn_bundle=bundle,
    )
    temp_dir = self.create_tempdir().full_path
    result = model.save_checkpoint(
        export_path=temp_dir,
        checkpoint_path='checkpoints',
        weights_name='weights',
    )
    self.assertEmpty(result)

  def test_auto_layout_is_disabled_by_default(self):
    model = jax_model.JaxModel(
        apply_fn_bundle=_BUNDLE, params={'w': jnp.array(2.0)}
    )
    bundle = model.apply_fn_bundles[jax_model.DEFAULT_METHOD_KEY]
    self.assertFalse(bundle.enable_auto_layout)
    self.assertFalse(model.auto_layout_on_compile_only_mesh)

  def test_auto_layout_can_be_set_for_some_methods_only(self):
    model = jax_model.JaxModel(
        apply_fn_bundle={'prefill': _AUTO_LAYOUT_BUNDLE, 'generate': _BUNDLE},
        params={'w': jnp.array(2.0)},
    )
    self.assertTrue(model.apply_fn_bundles['prefill'].enable_auto_layout)
    self.assertFalse(model.apply_fn_bundles['generate'].enable_auto_layout)

  def test_auto_layout_on_compile_only_mesh_with_jax_mesh(self):
    # The test host has no TPU: the mesh is made of compile-only TPU devices.
    mesh = jax.sharding.Mesh(
        test_utils.get_topology_desc('glp=2x4', platform='tpu').devices, ('x',)
    )
    model = jax_model.JaxModel(
        apply_fn_bundle=_AUTO_LAYOUT_BUNDLE,
        params={'w': jnp.array(2.0)},
        jax_mesh=mesh,
        auto_layout_on_compile_only_mesh=True,
    )
    self.assertTrue(model.auto_layout_on_compile_only_mesh)

  def test_auto_layout_on_compile_only_mesh_rejects_host_devices(self):
    with self.assertRaisesRegex(
        ValueError, 'requires a `jax_mesh` made of compile-only devices'
    ):
      jax_model.JaxModel(
          apply_fn_bundle=_AUTO_LAYOUT_BUNDLE,
          params={'w': jnp.array(2.0)},
          jax_mesh=jax.sharding.Mesh(jax.devices()[:1], ('x',)),
          auto_layout_on_compile_only_mesh=True,
      )

  def test_auto_layout_on_compile_only_mesh_rejects_an_empty_mesh(self):
    with self.assertRaisesRegex(ValueError, 'requires a non-empty `jax_mesh`'):
      jax_model.JaxModel(
          apply_fn_bundle=_AUTO_LAYOUT_BUNDLE,
          params={'w': jnp.array(2.0)},
          jax_mesh=jax.sharding.Mesh(np.empty((), dtype=object), ()),
          auto_layout_on_compile_only_mesh=True,
      )

  def test_auto_layout_on_compile_only_mesh_checks_all_backends(self):
    mesh = jax.sharding.Mesh(jax.devices('cpu')[:1], ('x',))

    # CPU devices are host devices even when CPU is not the default backend.
    with mock.patch.object(jax, 'devices', autospec=True, return_value=[]):
      with self.assertRaisesRegex(
          ValueError, 'requires a `jax_mesh` made of compile-only devices'
      ):
        jax_model.JaxModel(
            apply_fn_bundle=_AUTO_LAYOUT_BUNDLE,
            params={'w': jnp.array(2.0)},
            jax_mesh=mesh,
            auto_layout_on_compile_only_mesh=True,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name='compile_only_mesh_without_auto_layout',
          options=dict(
              apply_fn_bundle=_BUNDLE, auto_layout_on_compile_only_mesh=True
          ),
          error='requires a method with `ApplyFnBundle.enable_auto_layout`',
      ),
      dict(
          testcase_name='compile_only_mesh_without_jax_mesh',
          options=dict(auto_layout_on_compile_only_mesh=True),
          error='compile_only_mesh` requires a non-empty `jax_mesh`',
      ),
      dict(
          testcase_name='without_params',
          options=dict(params=None),
          error="requires `params`.*methods \\['serving_default'\\]",
      ),
      dict(
          testcase_name='input_aliasing',
          options=dict(
              apply_fn_bundle={
                  'prefill': _AUTO_LAYOUT_BUNDLE,
                  'generate': jax_model.ApplyFnBundle(
                      apply_fn=_apply_fn,
                      use_input_aliasing=True,
                      enable_auto_layout=True,
                  ),
              },
          ),
          error=(
              'not supported together with `ApplyFnBundle.use_input_aliasing`,'
              " which methods \\['generate'\\]"
          ),
      ),
  )
  def test_invalid_auto_layout_options_raise(
      self, options: Mapping[str, Any], error: str
  ):
    kwargs: dict[str, Any] = {
        'apply_fn_bundle': _AUTO_LAYOUT_BUNDLE,
        'params': {'w': jnp.array(2.0)},
        **options,
    }
    with self.assertRaisesRegex(ValueError, error):
      jax_model.JaxModel(**kwargs)

  def test_input_aliasing_is_allowed_on_methods_without_auto_layout(self):
    model = jax_model.JaxModel(
        apply_fn_bundle={
            'prefill': _AUTO_LAYOUT_BUNDLE,
            'generate': jax_model.ApplyFnBundle(
                apply_fn=_apply_fn, use_input_aliasing=True
            ),
        },
        params={'w': jnp.array(2.0)},
    )
    self.assertTrue(model.apply_fn_bundles['generate'].use_input_aliasing)


if __name__ == '__main__':
  absltest.main()
