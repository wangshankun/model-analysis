"""Configuration and AutoModel bindings used by the network constructor resolver."""
from copy import deepcopy
import textwrap
import unittest
from unittest.mock import patch

from model_analysis.expanded_structures import prepare_config
from model_analysis.definition_counts import _Instance, _Repeat, _UNKNOWN
from model_analysis.network_structure import NetworkStructure, sequence_length, torch_source_loader
from model_analysis.source_resolver import package_loader


MODULE = 'transformers.models.fixture.modeling_fixture'


def fixture(text):
    text = textwrap.dedent(text)
    def loader(module):
        if module == MODULE:
            return {'module': module, 'text': text, 'path': '/fixture.py', 'url': 'https://example.invalid/fixture.py'}
        return torch_source_loader(module) if module.startswith('torch.') else package_loader(module)
    return NetworkStructure(loader)


def expand(tree, config, name='Model'):
    instance = _Instance(MODULE + '.' + name, [config], {})
    tree.expand(instance, member_path='model')
    return tree.context(instance)['env']['self']


class ExpandedStructureTests(unittest.TestCase):
    def test_exact_automodel_mapping_nested_config_and_per_layer_branch(self):
        tree = fixture('''
            from transformers import AutoModel
            from torch import nn
            class Block:
                def __init__(self, config, index):
                    self.kind = config.layer_types[index]
                    if self.kind == 'wide':
                        self.a = nn.Linear(4, 4)
                        self.b = nn.Linear(4, 4)
                    elif self.kind == 'thin':
                        self.a = nn.Linear(4, 4)
            class Tower:
                def __init__(self, config):
                    self.layers = nn.ModuleList([Block(config, i) for i in range(config.depth)])
            class Model:
                def __init__(self, config):
                    self.tower = AutoModel.from_config(config.text_config)
        ''')
        config = {'text_config': {'model_type': 'fixture_text', 'depth': 3, 'layer_types': ['wide', 'thin', 'wide']}}
        original = deepcopy(config)
        with patch('model_analysis.expanded_structures._auto_mappings', return_value={'MODEL_MAPPING_NAMES': {'fixture_text': 'Tower'}}), patch('model_analysis.expanded_structures._class_index', return_value={'Tower': (MODULE,)}):
            members = expand(tree, config)
        tower = tree.context(members['tower'])['env']['self']
        layers = [tree.context(layer)['env']['self'] for layer in tower['layers']]
        self.assertEqual([layer['kind'] for layer in layers], ['wide', 'thin', 'wide'])
        self.assertEqual([set(layer) for layer in layers], [{'kind', 'a', 'b'}, {'kind', 'a'}, {'kind', 'a', 'b'}])
        self.assertEqual(config, original)
        self.assertEqual(tree.mapping_evidence[0]['mapping'], 'MODEL_MAPPING_NAMES')

    def test_unknown_automodel_and_remote_override_are_gaps_not_substitutions(self):
        source = '''
            from transformers import AutoModel
            from torch import nn
            class Model:
                def __init__(self, config):
                    self.head = nn.Linear(4, 4)
                    self.tower = AutoModel.from_config(config.text_config)
        '''
        for config, reason in [({'model_type': 'not_registered'}, 'automodel_mapping_unresolved:not_registered'),
                               ({'model_type': 'vit', 'auto_map': {'AutoModel': 'custom.Model'}}, 'nested_automodel_remote_override_unresolved')]:
            with self.subTest(config=config):
                tree = fixture(source)
                members = expand(tree, {'text_config': config})
                self.assertIs(members['tower'], _UNKNOWN)
                self.assertTrue(members['head'].name.endswith('.Linear'))
                self.assertIn(reason, tree.gaps)

    def test_shared_aliases_and_evaluable_slice_preserve_bindings(self):
        tree = fixture('''
            from torch import nn
            class Model:
                def __init__(self, config):
                    shared = nn.Linear(4, 4)
                    self.first = shared
                    self.second = shared
                    widths = config.widths[1:3]
                    if hasattr(config, 'widths'):
                        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(len(widths))])
        ''')
        members = expand(tree, {'widths': [1, 2, 3, 4]})
        self.assertIs(members['first'], members['second'])
        self.assertEqual(sequence_length(members['layers']), 2)
        self.assertIsInstance(members['layers'][0], _Repeat)

    def test_missing_config_attribute_cannot_select_absent_branch(self):
        tree = fixture('''
            from torch import nn
            class Model:
                def __init__(self, config):
                    if hasattr(config, 'not_serialized_default'):
                        self.first = nn.Linear(4, 4)
                    else:
                        self.second = nn.Linear(4, 4)
        ''')
        members = expand(tree, {})
        self.assertNotIn('first', members)
        self.assertNotIn('second', members)
        self.assertTrue(any('unresolved_constructor_branch' in reason for reason in tree.gaps))

    def test_num_labels_conflict_not_silently_resolved(self):
        config = {'model_type': 'vit', 'num_labels': 2, 'id2label': {'0': 'a', '1': 'b', '2': 'c'}}
        result, evidence, gaps = prepare_config(config)
        self.assertNotIn('num_labels', result)
        self.assertIn('conflicting_num_labels_and_id2label_count', gaps)
        self.assertEqual(config['num_labels'], 2)

    def test_actual_vit_configuration_retains_source_proven_label_count_head(self):
        if not package_loader('transformers.models.vit.modeling_vit'):
            self.skipTest('installed Transformers unavailable')
        config = {'model_type': 'vit', 'hidden_size': 16, 'num_attention_heads': 2,
                  'num_hidden_layers': 2, 'intermediate_size': 32, 'num_channels': 3,
                  'image_size': 16, 'patch_size': 4, 'qkv_bias': True, 'hidden_act': 'gelu',
                  'layer_norm_eps': 1e-12, 'hidden_dropout_prob': 0., 'attention_probs_dropout_prob': 0.,
                  'id2label': {'0': 'a', '1': 'b', '2': 'c'}}
        prepared, evidence, gaps = prepare_config(config)
        tree = NetworkStructure(lambda module: torch_source_loader(module) if module.startswith('torch.') else package_loader(module))
        instance = _Instance('transformers.models.vit.modeling_vit.ViTForImageClassification', [prepared], {})
        tree.expand(instance, member_path='model')
        classifier = tree.context(instance)['env']['self']['classifier']
        self.assertEqual(tree.context(classifier)['env']['self']['out_features'], 3)
        self.assertEqual(prepared['num_labels'], 3)
        self.assertNotIn('num_labels', config)
        self.assertTrue(any(e['reason'] == 'installed_num_labels_property_from_id2label' for e in evidence))
        self.assertFalse(gaps)

    def test_actual_qwen_old_vision_model_type_rewrite_is_source_backed(self):
        if not package_loader('transformers.models.qwen3_5.configuration_qwen3_5'):
            self.skipTest('installed Qwen3.5 configuration unavailable')
        original = {'model_type': 'qwen3_5', 'vision_config': {'model_type': 'qwen3_5'}, 'text_config': {'model_type': 'qwen3_5_text'}}
        config, evidence, _ = prepare_config(original)
        self.assertEqual(config['vision_config']['model_type'], 'qwen3_5_vision')
        self.assertEqual(original['vision_config']['model_type'], 'qwen3_5')
        self.assertTrue(any(e['reason'] == 'explicit_configuration_compatibility_assignment' for e in evidence))


if __name__ == '__main__':
    unittest.main()
