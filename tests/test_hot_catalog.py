"""Fixed-candidate checks for the attached project's actual roster rules."""
from copy import deepcopy

import pytest

from model_analysis.model_list import _models_from_roster
from model_analysis.hot_catalog import (HotCatalogSelectionError, LEGACY_COLUMNS, TASKS,
                                        readme_scope_signals, select_hot_catalog)


SHA = 'a' * 40
NEW_SHA = 'b' * 40


def candidate(name, *, task='text-to-image', likes=10, downloads=10, **extra):
    return {'id': 'org/' + name, 'pipeline_tag': task, 'likes': likes, 'downloads': downloads,
            'sha': SHA, **extra}


def ranked(n=20, task='text-to-image'):
    return [candidate(str(i), task=task, likes=n-i) for i in range(n)]


def review(mid, *, sha=SHA, **extra):
    return {'id': mid, 'sha': sha, 'decision': 'exclude_nonvisual',
            'status': 'reviewed', 'reason': 'Explicit audio-only scope in the pinned model card', **extra}


def test_original_task_order_global_ranking_and_deterministic_ties():
    assert len(TASKS) == 27
    assert list(TASKS).index('text-to-3d') < list(TASKS).index('object-detection')
    by_task = {'image-to-3d': [candidate('three', task='image-to-3d', likes=8)],
               'text-to-image': [candidate('z', likes=10, downloads=5), candidate('B', likes=10),
                                 candidate('a', likes=10), candidate('most', likes=11, downloads=1)]}
    original = deepcopy(by_task)
    result = select_hot_catalog(by_task, target=5, strict_top20=False)
    assert [r['model_id'] for r in result['rows']] == ['org/most', 'org/a', 'org/B', 'org/z', 'org/three']
    assert [r['rank'] for r in result['rows']] == [1, 2, 3, 4, 5]
    assert result['audit']['scene_quotas'] is None
    assert result['audit']['scene_counts'] == {'图像生成': 4, '3D生成': 1}
    assert by_task == original


def test_positive_filters_first_observation_dedup_and_missing_not_zero():
    rows = [candidate('x', downloads=0), candidate('x', likes=99, downloads=20),
            candidate('unknown', likes=None), candidate('zero', likes=0),
            candidate('missing_downloads', downloads=None), candidate('ok')]
    result = select_hot_catalog({'text-to-image': rows}, target=1)
    assert [r['model_id'] for r in result['rows']] == ['org/ok']
    assert result['audit']['duplicate_positive_like_observations'] == 1
    assert result['audit']['positive_like_unique_count'] == 3
    assert result['audit']['unknown_heat_observations'] == 2
    assert {r['reason'] for r in result['rejections']} == {
        'nonpositive_likes', 'nonpositive_downloads', 'unknown_likes', 'unknown_downloads'}
    assert next(r for r in result['rejections'] if r['model_id'] == 'org/missing_downloads')['observed_value'] is None


def test_repository_names_with_leading_underscore_are_valid():
    rows = [candidate('_license_plates', likes=100), *ranked()]
    result = select_hot_catalog({'text-to-image': rows}, target=1)
    assert result['rows'][0]['model_id'] == 'org/_license_plates'


def test_strict_top_fifth_and_scope_replacements_remain_inside_pool():
    rows = ranked()
    selected = select_hot_catalog({'text-to-image': rows}, target=3, reviews=[review('org/0')])
    assert [r['rank'] for r in selected['rows']] == [2, 3, 4]
    assert [r['project_rank'] for r in selected['rows']] == [1, 2, 3]
    assert selected['audit']['strict_top20']['count'] == 4
    assert selected['audit']['replacements'] == 1
    assert len(selected['exclusions']) == 1
    with pytest.raises(HotCatalogSelectionError) as error:
        select_hot_catalog({'text-to-image': rows}, target=3, reviews=[review('org/0'), review('org/1')])
    result = error.value.result
    assert [r['rank'] for r in result['rows']] == [3, 4]
    assert result['audit']['target_shortfall'] == 1
    assert result['audit']['selection_status'] == 'insufficient_candidates'


def test_effective_metadata_revision_controls_review_and_scene_override():
    rows = [candidate('edited', task='any-to-any', metadata_sha=NEW_SHA, observed_at='2026-12-10T00:00:00Z')]
    stale = review('org/edited', decision='visual_signal', project_scene='图像生成')
    result = select_hot_catalog({'any-to-any': rows}, target=1, reviews=[stale])
    record = result['rows'][0]
    assert record['scene'] == '多模态理解'
    assert record['scope_decision'] == 'needs_review'
    assert record['verified_scope_review'] is None
    assert record['sha'] == NEW_SHA and record['census_sha'] == SHA
    assert result['issues'][0]['reason'] == 'scope_review_revision_mismatch'
    current = {**stale, 'sha': NEW_SHA}
    selected = select_hot_catalog({'any-to-any': rows}, target=1, reviews=[current])
    assert selected['rows'][0]['scene'] == '图像生成'
    assert selected['selected_hub'][0]['verified_scope_review'] == current
    assert selected['selected_hub'][0]['ranking_observed_at'] == '2026-12-10T00:00:00Z'
    assert selected['selected_hub'][0]['rank'] == selected['selected_hub'][0]['project_rank'] == 1


def test_unknown_any_to_any_kept_and_audio_hint_is_not_exclusion():
    rows = [candidate('audio', task='any-to-any'), candidate('visual', task='any-to-any', tags=['any-to-any', 'vision'])]
    snippets = {'org/audio': {'sha': SHA, 'text': 'This is an audio-only generation model for spoken dialogue.'}}
    result = select_hot_catalog({'any-to-any': rows}, target=2, strict_top20=False, scope_evidence=snippets)
    assert {r['model_id']: r['scope_decision'] for r in result['rows']} == {
        'org/audio': 'needs_review', 'org/visual': 'visual_signal'}
    assert not result['exclusions']


def test_intro_signals_ignore_code_badges_frontmatter_and_negative_claims():
    text = '''---
license: mit
tags: [vision]
---
![image badge](https://example.invalid/image.png)
```python
image = generate_image()
```
The model does not support images or vision input.
This checkpoint provides spoken dialogue and audio-only generation.
'''
    signals = readme_scope_signals(text)
    assert not signals['visual_snippet']
    assert signals['audio_snippet']
    rows = [candidate('m', task='any-to-any')]
    supplied = {'org/m': {'sha': NEW_SHA, 'text': 'The model supports visual images and videos.'}}
    result = select_hot_catalog({'any-to-any': rows}, target=1, scope_evidence=supplied)
    assert result['rows'][0]['scope_decision'] == 'needs_review'
    assert result['issues'][0]['reason'] == 'scope_readme_revision_mismatch'
    supplied['org/m']['sha'] = SHA
    assert select_hot_catalog({'any-to-any': rows}, target=1, scope_evidence=supplied)['rows'][0]['scope_decision'] == 'visual_signal'


def test_in_memory_handoff_does_not_invent_original_nine_column_values():
    result = select_hot_catalog({'image-classification': [candidate('vision', task='image-classification', author='org', library_name='timm')]}, target=1)
    record = result['rows'][0]
    assert set(LEGACY_COLUMNS) <= set(record)
    assert record['Field'] == record['scene'] == '视觉感知'
    for key in ('Family', 'Institution', 'Model_cls', 'Infer_frame', 'Structure', 'Model_Size_Gb'):
        assert record[key] is None
        assert record['field_status'][key] == 'unknown_not_inferred'
    imported = _models_from_roster(result['rows'])
    assert imported[0]['model_id'] == 'org/vision'
    assert imported[0]['primary_scene'] == '视觉感知'
    assert imported[0]['legacy']['publisher'] == 'org'


def test_snapshot_completeness_is_explicit_and_unknown_tasks_stay_outside():
    supplied = {task: [] for task in TASKS}
    supplied['text-to-image'] = [candidate('m')]
    supplied['new-unknown-task'] = [{'id': 'org/not-selected'}]
    partial = select_hot_catalog(supplied, target=1)
    assert not partial['audit']['census_complete']
    assert partial['issues'][0]['reason'] == 'unrecognized_task_not_selected'
    complete = select_hot_catalog(supplied, target=1, census_complete=True)
    assert complete['audit']['census_complete']
    assert complete['audit']['ranking_scope'] == 'supplied_candidate_snapshot'
    assert not select_hot_catalog({'text-to-image': supplied['text-to-image']}, target=1, census_complete=True)['audit']['census_complete']


def test_mismatched_primary_tags_conflicting_reviews_and_case_id_collisions_rejected():
    with pytest.raises(ValueError, match='pipeline_tag'):
        select_hot_catalog({'text-to-image': [candidate('wrong', task='image-to-image')]}, target=1)
    with pytest.raises(ValueError, match='only by case'):
        select_hot_catalog({'text-to-image': [candidate('Name'), candidate('name')]}, target=1)
    with pytest.raises(ValueError, match='Conflicting scope reviews'):
        select_hot_catalog({'text-to-image': [candidate('x')]}, target=1,
                           reviews=[review('org/x'), review('org/x', decision='visual_signal')])


def test_insufficient_inputs_return_explicit_audit_when_requested():
    result = select_hot_catalog({'text-to-image': []}, target=4000, require_target=False)
    assert result['rows'] == []
    assert result['audit']['target_shortfall'] == 4000
    assert result['audit']['strict_top20']['likes'] is None
