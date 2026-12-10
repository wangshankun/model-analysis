from hashlib import sha256
import json

import pytest

from model_analysis.io_utils import write_jsonl
from model_analysis.whole_network_counts import (
    _normalize_model_counts, aggregate_network_counts, run_whole_network_counts,
)


def entry(role, path, count, *, api='torch.nn.Linear', operator='Linear', method='Block.forward',
          scope='resolved_component_subset'):
    return {'role': role, 'component': path, 'entry_key': method, 'complete': scope == 'component_entry',
            'rows': [(path, method, scope, api, operator, count, None, {})]}


def result(mid, *entries, status='confirmed_subset'):
    return {'model_id': mid, 'entries': list(entries), 'status': status}


def test_normalization_keeps_roles_components_methods_and_scope_independent():
    sample = result('org/vlm', entry('vision', 'visual', 3), entry('connector', 'visual.merger', 2),
                    entry('language', 'language_model', 7), entry('other', 'vae', 5, method='VAE.encode'),
                    entry('other', 'vae', 6, method='VAE.decode'),
                    entry('other', 'vae', 8, method='VAE.decode', scope='component_entry'))
    normalized, audit = _normalize_model_counts(sample, {})
    assert len(normalized) == 6
    assert normalized[('vision', 'visual', 'Block.forward', 'resolved_component_subset', 'Linear')] == 3
    assert normalized[('connector', 'visual.merger', 'Block.forward', 'resolved_component_subset', 'Linear')] == 2
    assert normalized[('other', 'vae', 'VAE.encode', 'resolved_component_subset', 'Linear')] == 5
    assert normalized[('other', 'vae', 'VAE.decode', 'resolved_component_subset', 'Linear')] == 6
    assert normalized[('other', 'vae', 'VAE.decode', 'component_entry', 'Linear')] == 8
    assert audit['raw_count_rows'] == 6


def test_frequency_deduplicates_models_merges_api_aliases_and_uses_confirmed_denominator():
    first = result('first', entry('vision', 'vision', 2),
                   entry('vision', 'vision', 3, api='torch.nn.functional.linear'),
                   entry('connector', 'projector', 2, scope='component_entry'),
                   entry('language', 'text', 8, api='torch.nn.Softmax', operator='Softmax'))
    second = result('second', entry('vision', 'vision', 4))
    unknown = result('unknown', status='unconfirmed')
    payload = aggregate_network_counts([unknown, second, first], ['first', 'second', 'unknown'])
    rows = {row['operator']: row for row in payload['operators']}
    assert rows['Linear'] == {'operator': 'Linear', 'model_count': 2, 'parsed_model_count': 2,
                              'model_frequency_pct': 100.0, 'confirmed_source_occurrences': 11}
    assert rows['Softmax']['confirmed_source_occurrences'] == 8
    assert rows['Softmax']['model_frequency_pct'] == 50.0
    assert payload['summary']['model_count'] == 3
    assert payload['summary']['models_without_counts'] == 1
    assert payload['summary']['raw_count_rows'] == 5
    assert payload['summary']['count_rows'] == 4
    assert aggregate_network_counts([first, second, unknown], ['first', 'second', 'unknown']) == payload


def test_equal_raw_duplicates_count_once_and_conflicts_are_permanent_tombstones():
    duplicate = entry('vision', 'model', 4)
    normalized, audit = _normalize_model_counts(result('equal', duplicate, duplicate), {})
    assert sum(normalized.values()) == 4 and audit['raw_count_rows'] == 1
    conflict = result('conflict', entry('vision', 'model', 2), entry('vision', 'model', 3), entry('vision', 'model', 2))
    payload = aggregate_network_counts([conflict], ['conflict'])
    assert payload['operators'] == []
    assert payload['summary']['parsed_model_count'] == 0
    assert payload['summary']['conflicting_duplicate_rows'] == 1
    assert payload['summary']['raw_count_rows'] == 0


def test_resolved_empty_and_invalid_or_unmapped_records_do_not_enter_denominator():
    empty = result('empty', {'role': 'language', 'component': 'model', 'entry_key': 'Assistant:forward',
                            'complete': True, 'rows': []}, status='resolved_selected_components')
    invalid = result('invalid', entry('vision', 'a', True), entry('vision', 'b', 0),
                     entry('vision', 'c', 1.5), entry('vision', 'd', 4, api='torch.compiler.is_compiling'),
                     entry('vision', 'e', 4, operator='Conv2D'),
                     entry('vision', 'f', 4, scope='reference_forward'))
    known = result('known', entry('vision', 'model', 2))
    payload = aggregate_network_counts([empty, invalid, known], ['empty', 'invalid', 'known'])
    assert payload['summary']['parsed_model_count'] == 1
    assert payload['summary']['models_without_counts'] == 2
    assert payload['summary']['rejected_count_rows'] == 6
    assert payload['operators'][0]['model_frequency_pct'] == 100.0


def test_percentage_rounding_is_half_up_to_two_decimals_and_order_is_stable():
    samples = [result(str(i), entry('vision', 'model', 1)) for i in range(160)]
    samples[0]['entries'].append(entry('vision', 'model', 1, api='torch.nn.Softmax', operator='Softmax'))
    payload = aggregate_network_counts(samples, [str(i) for i in range(160)])
    assert [row['operator'] for row in payload['operators']] == ['Linear', 'Softmax']
    assert payload['operators'][1]['model_frequency_pct'] == 0.63


def test_missing_duplicate_and_unknown_model_results_cannot_silently_change_catalog():
    with pytest.raises(ValueError, match='Missing analysis'):
        aggregate_network_counts([], ['missing'])
    with pytest.raises(ValueError, match='Duplicate model result'):
        aggregate_network_counts([result('same'), result('same')], ['same'])
    with pytest.raises(ValueError, match='Unexpected model result'):
        aggregate_network_counts([result('other')], ['expected'])
    assert aggregate_network_counts([], [])['operators'] == []
    assert aggregate_network_counts([], [])['summary']['parsed_model_count'] == 0


def test_whole_multimodal_expansion_counts_nested_connector_separately(tmp_path):
    revision = "a" * 40
    source = """from torch import nn
class Connector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(config.width, config.width)
    def forward(self, hidden_states):
        return self.proj(hidden_states)
class VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, config.width, 2)
        self.merger = Connector(config)
    def forward(self, pixel_values):
        return self.merger(self.patch_embed(pixel_values))
class LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, config.width)
        self.layers = nn.ModuleList([nn.Linear(config.width, config.width) for _ in range(config.depth)])
    def forward(self, input_ids=None, inputs_embeds=None):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            x = layer(x)
        return x
class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.visual = VisionEncoder(config.vision_config)
        self.language_model = LanguageModel(config.text_config)
        self.lm_head = nn.Linear(config.text_config.width, 32)
    def forward(self, input_ids, pixel_values=None):
        if pixel_values is not None:
            image_features = self.visual(pixel_values)
        hidden_states = self.language_model(input_ids)
        return self.lm_head(hidden_states)
"""
    known = {"model_id": "org/vlm", "primary_scene": "多模态理解", "variant": "base", "snapshot_sha": revision,
             "hub": {"library_name": "transformers", "pipeline_tag": "image-text-to-text",
                     "siblings": [{"rfilename": "modeling_vlm.py"}]},
             "configs": {"config.json": {"architectures": ["Network"], "auto_map": {"AutoModel": "modeling_vlm.Network"},
                                          "vision_config": {"width": 8}, "text_config": {"width": 8,"depth": 2}}},
             "sources": {"modeling_vlm.py": {"text": source,"sha": revision,"url": "https://example.test/modeling_vlm.py"}}}
    write_jsonl(tmp_path / "models.jsonl", [known])
    manifest = run_whole_network_counts(tmp_path, {"expected_count": 1, "workers": 1}, offline=True)
    rows = {row['operator']: row for row in manifest['operators']}
    assert rows['Conv2D']['confirmed_source_occurrences'] == 1
    assert rows['Linear']['confirmed_source_occurrences'] == 4  # connector 1 + language 2 + head 1.
    assert rows['Embedding']['confirmed_source_occurrences'] == 1
    assert manifest['summary']['parsed_model_count'] == 1
    assert manifest['summary']['operator_type_count'] == len(rows)
    assert manifest['input_models_sha256'] == sha256((tmp_path / 'models.jsonl').read_bytes()).hexdigest()
    assert set(manifest) == {'summary', 'operators', 'input_models_sha256'}
    assert json.loads(json.dumps(manifest)) == manifest
    assert sorted(path.name for path in tmp_path.iterdir()) == ['models.jsonl']
