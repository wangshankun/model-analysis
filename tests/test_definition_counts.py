"""Regressions for the shared source-only constructor expression interpreter."""
import ast
import textwrap
import unittest

from model_analysis.definition_counts import _Definitions, _Instance, _Repeat, _UNKNOWN


MODULE = 'repo_fixture.modeling_model'


def parser(source):
    text = textwrap.dedent(source)
    loader = lambda name: {'module': name, 'text': text, 'path': '/fixture.py'} if name == MODULE else None
    tree = _Definitions(loader)
    return tree, tree.load(MODULE)


class ConstructorValueTests(unittest.TestCase):
    def test_nested_configuration_controls_its_own_repeated_members(self):
        tree, source = parser('from torch import nn\nclass Block: pass')
        expression = ast.parse('nn.ModuleList([Block(config) for _ in range(config.depth)])', mode='eval').body
        for config in ({'depth': 3}, {'depth': 5}):
            layers = tree.evaluate(expression, {'config': config, 'num_hidden_layers': 99}, source)
            self.assertEqual(len(layers), 1)
            self.assertIsInstance(layers[0], _Repeat)
            self.assertEqual(layers[0].count, config['depth'])
            self.assertEqual(layers[0].value.args, [config])
            self.assertEqual(layers[0].value.name, MODULE + '.Block')

    def test_index_dependent_layers_are_not_homogeneous_repeats(self):
        tree, source = parser('class Block: pass')
        expression = ast.parse('[Block(config, i) for i in range(config.depth)]', mode='eval').body
        layers = tree.evaluate(expression, {'config': {'depth': 3}}, source)
        self.assertEqual([layer.args[1] for layer in layers], [0, 1, 2])
        self.assertEqual(len({id(layer) for layer in layers}), 3)

    def test_unknown_repeat_and_branch_do_not_manufacture_members(self):
        tree, source = parser('''
            from torch import nn
            class Model:
                def __init__(self, config):
                    self.head = nn.Linear(8, 2)
                    if config.optional_branch:
                        self.other = nn.Linear(8, 8)
                    self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(config.missing_layers)])
        ''')
        constructor = source['classes']['Model'].body[0]
        env = {'self': {}, 'config': {'num_hidden_layers': 100}}
        tree.statements(constructor.body, env, source)
        self.assertNotIn('other', env['self'])
        self.assertTrue(any('unresolved_constructor_branch' in reason for reason in tree.gaps))
        self.assertIs(env['self']['layers'][0], _UNKNOWN)
        self.assertEqual(env['self']['head'].args, [8, 2])

    def test_shared_list_members_preserve_object_identity(self):
        tree, source = parser('from torch import nn')
        shared = _Instance('torch.nn.Linear', [8, 8], {})
        result = tree.evaluate(ast.parse('nn.ModuleList([shared] * 3)', mode='eval').body,
                               {'shared': shared}, source)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(value is shared for value in result))

    def test_relative_import_binding_and_source_hash_without_execution(self):
        tree, source = parser('''
            raise RuntimeError('source must not execute')
            from .layers import Block as Layer
            import torch.nn as nn
            class Model: pass
        ''')
        self.assertEqual(tree.symbol(ast.parse('Layer', mode='eval').body, source), 'repo_fixture.layers.Block')
        self.assertEqual(tree.symbol(ast.parse('nn.Linear', mode='eval').body, source), 'torch.nn.Linear')
        self.assertEqual(len(source['sha256']), 64)
        self.assertIs(tree.load(MODULE), source)

    def test_repeat_budget_and_missing_configuration_stay_unknown(self):
        tree, source = parser('class Block: pass')
        for expression in ('range(100001)', '[Block() for _ in range(config.missing)]', '[Block() for i in range(513) if i]'):
            with self.subTest(expression=expression):
                self.assertIs(tree.evaluate(ast.parse(expression, mode='eval').body, {'config': {}}, source), _UNKNOWN)


if __name__ == '__main__':
    unittest.main()
