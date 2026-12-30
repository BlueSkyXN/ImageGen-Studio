"""Anima/Krea 的配置、API、编码接线回归；不下载权重或调用 GPU。"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml
from PIL import Image

from core.execution_plan import build_execution_plan
from core.reference_inputs import ImageInputError
from core.settings import MODEL_MAP_CHECKPOINT
from mcp_tools.get_model_features import handle_get_model_features
from mcp_tools.run import handle_run
from tests.test_execution_plan import base_inputs
from comfy_integration.krea2_nodes import TextEncodeKrea2OstrisEdit, reference_size

ROOT = Path(__file__).resolve().parents[1]


class ModelContractTests(unittest.TestCase):
    def test_kirazuri_loads_its_own_weights(self):
        self.assertEqual(MODEL_MAP_CHECKPOINT['motimalu/Kirazuri (Anima)-v3.0'][1]['unet'],
                         'kirazuriAnima_v30AnimaBase1.safetensors')

    def test_prompting_rules_are_checkpoint_specific(self):
        anima = handle_get_model_features('circlestone-labs/Anima-Aesthetic-v1.1')
        self.assertEqual(anima['prompting']['format'], 'mixed')
        self.assertIn('score_*', anima['prompting']['avoid_tokens'])
        self.assertNotIn('score_', anima['default_positive_prompt'])
        self.assertNotIn('score_', anima['default_negative_prompt'])
        krea = handle_get_model_features('Krea-2-Turbo')
        self.assertEqual(krea['prompting']['format'], 'natural_language')
        self.assertEqual(krea['prompting']['preferred_languages'], ['en'])

    def test_reference_discovery_explains_roles_and_experiments(self):
        roles = handle_get_model_features('Krea-2-Raw')['image_workflows']['reference_roles']
        self.assertEqual(roles['auto']['chain'], 'krea2_identity_edit')
        self.assertEqual(roles['identity']['image_roles'], ['scene', 'person'])
        self.assertEqual(roles['identity']['single_image_role'], 'source_to_edit')
        self.assertEqual(roles['style']['max_images'], 3)
        self.assertEqual(roles['style']['recommended_max_images'], 2)
        self.assertNotIn('Krea-2-Raw', roles['style']['recommended_models'])

    def test_plan_keeps_aliases_options_and_image_roles(self):
        refs = [Image.new('RGB', (32, 32)), Image.new('RGB', (32, 32))]
        for count, expected in [(1, ['source_to_edit']), (2, ['scene', 'person'])]:
            plan = build_execution_plan(base_inputs(task_type='reference', positive_prompt='Edit img1',
                reference_options={'ref_boost': 6.5, 'grounding_px': 512}), images=refs[:count])
            values = plan[0].inputs
            self.assertEqual(values['positive_prompt'], 'Edit image 1')
            self.assertEqual(values['reference_options'], {'ref_boost': 6.5, 'grounding_px': 512})
            self.assertEqual([item['role'] for item in values['_image_references']], expected)

    def test_native_identity_and_style_rejected_without_numbered_prompt(self):
        with self.assertRaisesRegex(ImageInputError, '不能同时启用'):
            build_execution_plan(base_inputs(krea2_identity_edit_data=['a'], krea2_reference_edit_data=['b']))

    def test_invalid_options_and_control_windows_fail_before_queue(self):
        request = {'task_type': 'reference', 'model': 'Krea-2-Turbo', 'prompt': 'Edit img1',
                   'images': ['https://example.com/ref.png'], 'width': 1024, 'height': 1024, 'async_execution': True}
        bad_options = [None, [], {'unknown': 1}, {'ref_boost': True}, {'ref_boost': float('nan')},
                       {'ref_boost': 21}, {'grounding_px': 512.5}, {'grounding_px': 0}]
        with mock.patch('mcp_tools.run.submit_background') as submit:
            for options in bad_options:
                with self.subTest(options=options):
                    self.assertEqual(handle_run({**request, 'reference_options': options})['error']['code'], 'INVALID_PARAMS')
            response = handle_run({**request, 'reference_role': 'style', 'reference_options': {'ref_boost': 4}})
            self.assertEqual(response['error']['code'], 'INVALID_PARAMS')
            submit.assert_not_called()
        for start, end in [(0.8, 0.2), (-1, 1), (0, 2), (float('nan'), 1)]:
            result = handle_run({'task_type': 'txt2img', 'model': 'circlestone-labs/Anima-Turbo-v1.0',
                'prompt': 'landscape', 'width': 1024, 'height': 1024, 'chain': [
                    {'injector_type': 'anima_controlnet_lllite', 'image': 'https://example.com/depth.png',
                     'type': 'Depth', 'series': 'kohya-ss', 'start_percent': start, 'end_percent': end}]})
            self.assertEqual(result['error']['code'], 'INVALID_PARAMS')

    def test_pid_on_repaint_is_not_silently_ignored(self):
        for settings in [{'pid': True}, {'chain': [{'injector_type': 'pid', 'enabled': True}]}]:
            result = handle_run({'task_type': 'img2img', 'model': 'Krea-2-Turbo', 'prompt': 'watercolor',
                                 'image': 'https://example.com/source.png', **settings})
            self.assertEqual(result['error']['code'], 'INVALID_PARAMS')


class _Assembler:
    def __init__(self, options=None):
        self.i = 8
        self.node_map = dict(zip(('unet_loader', 'clip_loader', 'vae_loader', 'pos_prompt',
                                 'neg_prompt', 'latent_source', 'ksampler', 'vae_decode'), map(str, range(1, 9))))
        self.ui_values = {'positive_prompt': 'a watercolor landscape', 'negative_prompt': 'blurry',
                          'reference_options': options or {}}
        self.workflow = {str(i): {'class_type': cls, 'inputs': inputs, '_meta': {}} for i, cls, inputs in (
            (1, 'UNETLoader', {'unet_name': 'krea2_turbo_nvfp4.safetensors'}),
            (2, 'CLIPLoader', {}), (3, 'VAELoader', {}),
            (4, 'CLIPTextEncode', {'text': self.ui_values['positive_prompt'], 'clip': ['2', 0]}),
            (5, 'CLIPTextEncode', {'text': 'blurry', 'clip': ['2', 0]}),
            (6, 'EmptyLatentImage', {'width': 1024, 'height': 1024, 'batch_size': 1}),
            (7, 'KSampler', {'model': ['1', 0], 'positive': ['4', 0], 'negative': ['5', 0], 'latent_image': ['6', 0]}),
            (8, 'VAEDecode', {'samples': ['7', 0], 'vae': ['3', 0]}),
        )}

    def _get_unique_id(self):
        self.i += 1
        return str(self.i)

    def _get_node_template(self, cls):
        inputs = dict(model=None, clip=None, lora_name='', strength_model=1, strength_clip=1) if cls == 'LoraLoader' else {}
        return {'class_type': cls, 'inputs': inputs, '_meta': {}}


class ReferenceGraphTests(unittest.TestCase):
    def setUp(self):
        utils = types.ModuleType('imagegen_utils.app_utils')
        utils.ensure_file_downloaded = mock.Mock()
        self.modules = {}
        with mock.patch.dict(sys.modules, {'imagegen_utils.app_utils': utils}):
            for name in ('lora', 'conditioning', 'krea2_identity_edit', 'krea2_style_reference', 'pid'):
                spec = importlib.util.spec_from_file_location(f'chain_injectors.test_{name}', ROOT / 'chain_injectors' / f'{name}_injector.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.modules[name] = module
        self.recipe = yaml.safe_load((ROOT / 'core/pipelines/workflow_recipes/_partials/conditioning/krea-2.yaml').read_text())

    def test_reference_lora_clip_and_pid_prompts_survive(self):
        for chain in ('krea2_identity_edit', 'krea2_style_reference'):
            with self.subTest(chain=chain):
                a = _Assembler({'ref_boost': 6.5, 'grounding_px': 512})
                self.modules['lora'].inject(a, self.recipe['dynamic_lora_chains']['lora_chain'],
                                            [{'lora_name': 'user.safetensors', 'strength_model': 0.8, 'strength_clip': 0.8}])
                lora_clip = a.workflow['4']['inputs']['clip']
                self.modules[chain].inject(a, next(iter(self.recipe[f'dynamic_{chain}_chains'].values())), ['scene.png', 'person.png'])
                positive = a.workflow[a.node_map['pos_prompt']]
                self.assertEqual(positive['inputs']['clip'], lora_clip)
                if chain == 'krea2_identity_edit':
                    self.assertEqual(positive['inputs']['grounding_px'], 512)
                    patch = next(n for n in a.workflow.values() if n['class_type'] == 'Krea2EditModelPatch')
                    self.assertEqual(patch['inputs']['ref_boost'], 6.5)
                else:
                    self.assertEqual(positive['class_type'], 'TextEncodeKrea2OstrisEdit')
                self.modules['pid'].inject(a, {}, ['ON'])
                texts = [n['inputs']['text'] for n in a.workflow.values() if n['class_type'] == 'CLIPTextEncode']
                self.assertEqual(texts, ['a watercolor landscape', 'blurry'])
                for node in a.workflow.values():
                    for connection in node['inputs'].values():
                        if isinstance(connection, list) and len(connection) == 2:
                            self.assertIn(connection[0], a.workflow)

    def test_anima_regional_prompts_keep_lora_clip(self):
        a = _Assembler()
        self.modules['lora'].inject(a, self.recipe['dynamic_lora_chains']['lora_chain'], [{'lora_name': 'user.safetensors'}])
        clip = a.workflow['4']['inputs']['clip']
        self.modules['conditioning'].inject(a, {'clip_source': 'clip_loader:0'}, [{'prompt': 'flowers'}])
        regional = next(n for n in a.workflow.values() if n['inputs'].get('text') == 'flowers')
        self.assertEqual(regional['inputs']['clip'], clip)


class StyleEncoderTests(unittest.TestCase):
    def test_reference_resize_matches_training_limits(self):
        self.assertEqual(reference_size(128, 64, 384 * 384), (128, 64))
        self.assertEqual(reference_size(1024, 1024, 384 * 384), (384, 384))
        self.assertEqual(reference_size(2048, 2048, 1024 * 1024, 16), (1024, 1024))

    def test_encoder_uses_krea_template_and_reference_latents(self):
        class Tensor:
            def __init__(self, shape): self.shape = shape
            def movedim(self, source, target):
                dims = list(self.shape)
                value = dims.pop(source)
                dims.insert(target if target >= 0 else len(dims) + 1 + target, value)
                return Tensor(tuple(dims))
            def __getitem__(self, _key): return self

        comfy = types.ModuleType('comfy')
        utils = types.ModuleType('comfy.utils')
        utils.common_upscale = lambda tensor, w, h, *_: Tensor((tensor.shape[0], tensor.shape[1], h, w))
        comfy.utils = utils
        encoder = types.ModuleType('comfy.text_encoders.krea2')
        encoder.KREA2_TEMPLATE = 'krea-template'
        helpers = types.ModuleType('node_helpers')
        helpers.conditioning_set_values = mock.Mock(return_value='conditioned')
        clip, vae = mock.Mock(), mock.Mock()
        with mock.patch.dict(sys.modules, {'comfy': comfy, 'comfy.utils': utils,
                'comfy.text_encoders': types.ModuleType('comfy.text_encoders'),
                'comfy.text_encoders.krea2': encoder, 'node_helpers': helpers}):
            result = TextEncodeKrea2OstrisEdit().encode(clip, 'a cabin', vae, Tensor((1, 64, 128, 3)), Tensor((1, 2048, 2048, 3)))
        self.assertEqual(result, ('conditioned',))
        args, kwargs = clip.tokenize.call_args
        self.assertIn('Picture 1:', args[0])
        self.assertIn('Picture 2:', args[0])
        self.assertEqual(kwargs['llama_template'], 'krea-template')
        self.assertEqual([image.shape for image in kwargs['images']], [(1, 64, 128, 3), (1, 384, 384, 3)])
        self.assertEqual(vae.call_count, 0)
        self.assertEqual(vae.encode.call_count, 2)
        self.assertEqual(len(helpers.conditioning_set_values.call_args.args[1]['reference_latents']), 2)
