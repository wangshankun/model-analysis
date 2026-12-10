"""Deterministic project-roster selection from already acquired Hub candidates.

Carries the attached capture_hf/project_roster/run_refresh selection rules:
27 primary tasks, positive likes and 30-day downloads, a global heat ordering,
and reviewed exclusions with replacement inside the strict top fifth. This
module performs no crawling, model execution, family inference or file writes.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re
from typing import Mapping

from .catalog import SCENES, TASKS

LEGACY_COLUMNS = ('Field', 'sub_task_type', 'Family', 'Institution', 'model_id', 'Model_cls',
                  'Infer_frame', 'Structure', 'Model_Size_Gb')
RULE_SOURCES = ('legacy/scripts/capture_hf.py:rank_key/run',
                'legacy/scripts/classify_lineage.py:scope_check/readme_signals',
                'legacy/scripts/project_roster.py:build', 'legacy/scripts/run_refresh.py:main')
_VISUAL = re.compile(r'\b(?:vision|visual|visions?|images?|video|photos?|pictures?|ocr)\b|视觉|图片|视频|图像', re.I)
_AUDIO = re.compile(r'speech[- ]to[- ]speech|speech language model|audio[- ](?:first|only|generation)|spoken dialogue|text[- ]to[- ]speech|语音对话', re.I)
_REPO = re.compile(r'\w[\w.-]*/\w[\w.-]*')
_COMMIT = re.compile(r'[a-f0-9]{40}', re.I)


class HotCatalogSelectionError(ValueError):
    """The requested target was not met; result retains the complete audit."""
    def __init__(self, result):
        self.result = result
        audit = result['audit']
        super().__init__(f"Hot catalog target {audit['target']} was not met: selected {audit['selected_count']} "
                         f"within {audit['selection_pool_count']} ranked candidates")


def _commit(value):
    return value if isinstance(value, str) and _COMMIT.fullmatch(value) else None


def readme_scope_signals(text):
    """Original introductory-prose rules; signals never prove nonvisual scope."""
    body = re.sub(r'\A\s*---\s*\r?\n.*?\r?\n---\s*\r?\n', '', str(text), count=1, flags=re.S)
    result = {'visual_snippet': '', 'audio_snippet': ''}
    fenced, length = False, 0
    for line in body.splitlines()[:160]:
        if line.strip().startswith(('```', '~~~')):
            fenced = not fenced
            continue
        if fenced or line.strip().startswith(('<', '[!', '![')) or '.svg' in line or 'shields.io' in line:
            continue
        plain = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', line)
        plain = ' '.join(re.sub(r'<[^>]+>|https?://\S+', ' ', plain).split())
        if len(plain) < 12 or re.search(r'\b(?:no|without|lack of|does not support|not support|excluding) (?:native |any )?(?:images?|vision|visual|video)', plain, re.I):
            continue
        for key, matcher in (('visual_snippet', _VISUAL), ('audio_snippet', _AUDIO)):
            match = matcher.search(plain)
            if match and not result[key]:
                result[key] = plain[max(0, match.start()-70):match.end()+85]
        length += len(plain)
        if length > 4200:
            break
    return result


def _review_index(reviews, issues):
    index = {}
    for review in reviews or ():
        if not isinstance(review, dict) or not isinstance(review.get('id'), str) or not _commit(review.get('sha')):
            issues.append({'reason': 'scope_review_missing_identity_or_commit', 'review': deepcopy(review)})
            continue
        key = (review['id'].casefold(), review['sha'])
        if key in index and index[key] != review:
            raise ValueError(f'Conflicting scope reviews for {review["id"]}@{review["sha"]}')
        index[key] = deepcopy(review)
    return index


def _scope(row, reviews, evidence, issues):
    mid, task = row['id'], row['pipeline_tag']
    sha = _commit(row.get('metadata_sha') or row.get('sha'))
    review = reviews.get((mid.casefold(), sha), {}) if sha else {}
    if not review and any(key[0] == mid.casefold() for key in reviews):
        issues.append({'model_id': mid, 'reason': 'scope_review_revision_mismatch', 'observed_sha': sha})
    scene = review.get('project_scene') or TASKS[task]
    scene = '视觉感知' if scene == '传统视觉' else scene
    if scene not in SCENES:
        raise ValueError(f'Unsupported reviewed scene for {mid}: {scene}')
    decision = review.get('decision')
    if decision:
        if decision not in {'exclude_nonvisual', 'visual_signal', 'needs_review', 'keep_pipeline'}:
            raise ValueError(f'Unsupported scope review decision for {mid}: {decision}')
        return scene, decision, {'source': 'commit_matched_scope_review', 'sha': sha, 'review': review}
    if task != 'any-to-any':
        return scene, 'keep_pipeline', {'source': 'primary_pipeline_tag', 'pipeline_tag': task}
    tags = row.get('tags') or []
    visual = [tag for tag in tags if isinstance(tag, str) and tag != 'any-to-any' and ':' not in tag and _VISUAL.search(tag.replace('_', '-'))]
    if visual:
        return scene, 'visual_signal', {'source': 'hub_tags', 'tags': visual[:7]}
    supplied = (evidence or {}).get(mid) or {}
    signals = {}
    if supplied:
        if sha and _commit(supplied.get('sha')) == sha:
            signals = readme_scope_signals(supplied['text']) if isinstance(supplied.get('text'), str) else supplied
        else:
            issues.append({'model_id': mid, 'reason': 'scope_readme_revision_mismatch', 'observed_sha': sha,
                           'readme_sha': supplied.get('sha')})
    if signals.get('visual_snippet'):
        return scene, 'visual_signal', {'source': 'commit_matched_readme', 'sha': sha,
                                       'url': supplied.get('url'), 'excerpt': signals['visual_snippet']}
    return scene, 'needs_review', {'source': 'scope_unknown', 'sha': sha,
                                  'excerpt': signals.get('audio_snippet') or None,
                                  'note': 'Broad any-to-any tag; absent visual evidence does not establish nonvisual scope.'}


def _boundary(rows, count):
    if not count:
        return {'count': 0, 'likes': None, 'higher': 0, 'same': 0, 'selected_same': 0, 'excluded_same': 0}
    likes = rows[count-1]['likes']
    higher = sum(row['likes'] > likes for row in rows)
    same = sum(row['likes'] == likes for row in rows)
    return {'count': count, 'likes': likes, 'higher': higher, 'same': same,
            'selected_same': count-higher, 'excluded_same': higher+same-count}


def select_hot_catalog(candidates_by_task: Mapping[str, list[dict]], *, target=4000, reviews=(),
                       scope_evidence=None, strict_top20=True, require_target=True,
                       census_complete=False):
    """Select a global target from acquired raw Hub listings, without I/O.

    Each task's rows must carry matching pipeline_tag plus id/likes/downloads.
    Input sequence determines the first observation for exact duplicate IDs,
    following the original fixed task order. No per-scene quota is invented.
    Review and README evidence must match metadata_sha (or sha). Unknown scope
    remains included with needs_review, just as the original project roster.
    rows pass directly to the model-list stage in memory;
    selected_hub retains the original supplied metadata separately.
    """
    if not isinstance(target, int) or isinstance(target, bool) or target < 1:
        raise ValueError('target must be a positive integer')
    if not isinstance(candidates_by_task, Mapping):
        raise TypeError('candidates_by_task must be a task-to-row mapping')
    issues, rejections, by_id = [], [], {}
    observations, duplicates = 0, 0
    for task in candidates_by_task:
        if task not in TASKS:
            issues.append({'reason': 'unrecognized_task_not_selected', 'task': task,
                           'candidate_count': len(candidates_by_task[task])})
    for task in TASKS:
        for original in candidates_by_task.get(task, ()):
            observations += 1
            if not isinstance(original, dict):
                raise ValueError(f'Expected a raw model mapping for {task}')
            row = deepcopy(original)
            mid = row.get('id')
            if not isinstance(mid, str) or not _REPO.fullmatch(mid):
                raise ValueError(f'Invalid repository ID for {task}: {mid!r}')
            if row.get('pipeline_tag') != task:
                raise ValueError(f'Primary pipeline_tag differs from acquired task for {mid}')
            likes = row.get('likes')
            if not isinstance(likes, int) or isinstance(likes, bool) or likes <= 0:
                reason = 'nonpositive_likes' if type(likes) is int else 'unknown_likes'
                rejections.append({'model_id': mid, 'task': task, 'reason': reason, 'observed_value': likes})
                continue
            if mid in by_id:
                duplicates += 1
                continue
            by_id[mid] = row
    eligible = []
    for mid, row in by_id.items():
        value = row.get('downloads')
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            rejections.append({'model_id': mid, 'task': row['pipeline_tag'],
                               'reason': 'nonpositive_downloads' if type(value) is int else 'unknown_downloads',
                               'observed_value': value})
        else:
            eligible.append(row)
    eligible.sort(key=lambda row: (-row['likes'], -row['downloads'], row['id'].casefold(), row['id']))
    if len({row['id'].casefold() for row in eligible}) != len(eligible):
        raise ValueError('Repository IDs differ only by case; resolve identity before project-roster selection')
    for rank, row in enumerate(eligible, 1):
        row.update(rank=rank, scenario=TASKS[row['pipeline_tag']])
    top20 = max(1, len(eligible)//5) if eligible else 0
    pool = eligible[:top20] if strict_top20 else eligible
    indexed_reviews = _review_index(reviews, issues)
    rows, selected_hub, exclusions = [], [], []
    for row in pool:
        scene, decision, proof = _scope(row, indexed_reviews, scope_evidence, issues)
        if decision == 'exclude_nonvisual':
            exclusions.append({'model_id': row['id'], 'rank': row['rank'], 'scope_decision': decision, 'scope_evidence': proof})
            continue
        record = dict.fromkeys(LEGACY_COLUMNS)
        effective_sha = _commit(row.get('metadata_sha') or row.get('sha'))
        verified_review = deepcopy(indexed_reviews.get((row['id'].casefold(), effective_sha))) if effective_sha else None
        ranking_observed_at = row.get('observed_at') or row.get('observed_utc')
        record.update(Field=scene, sub_task_type=row['pipeline_tag'], model_id=row['id'],
                      scene=scene, tag_scene=TASKS[row['pipeline_tag']], pipeline_tag=row['pipeline_tag'],
                      rank=row['rank'], project_rank=len(rows)+1, likes=row['likes'], downloads=row['downloads'],
                      publisher=row.get('author'), library_name=row.get('library_name'),
                      sha=row.get('metadata_sha') or row.get('sha'), census_sha=row.get('sha'),
                      scope_decision=decision, scope_evidence=proof, verified_scope_review=verified_review,
                      ranking_observed_at=ranking_observed_at,
                      field_status={key: 'unknown_not_inferred' for key in LEGACY_COLUMNS if key not in {'Field', 'sub_task_type', 'model_id'}})
        rows.append(record)
        selected_hub.append({**deepcopy(row), 'project_rank': record['project_rank'], 'scene': scene,
                             'scope_decision': decision, 'scope_evidence': deepcopy(proof),
                             'verified_scope_review': verified_review, 'ranking_observed_at': ranking_observed_at})
        if len(rows) == target:
            break
    supplied_tasks = set(candidates_by_task) & set(TASKS)
    audit = {'target': target, 'selected_count': len(rows), 'target_shortfall': target-len(rows),
             'selection_status': 'target_met' if len(rows) == target else 'insufficient_candidates',
             'candidate_observations': observations, 'positive_like_unique_count': len(by_id),
             'duplicate_positive_like_observations': duplicates, 'eligible_count': len(eligible),
             'selection_pool_count': len(pool), 'strict_top20_enabled': bool(strict_top20),
             'strict_top20': _boundary(eligible, top20), 'selected_boundary': _boundary(eligible, rows[-1]['rank'] if rows else 0),
             'excluded_before_target': len(exclusions), 'replacements': sum(row['rank'] > target for row in rows),
             'scene_counts': dict(Counter(row['scene'] for row in rows)),
             'scope_status_counts': dict(Counter(row['scope_decision'] for row in rows)),
             'unknown_heat_observations': sum(row['reason'].startswith('unknown_') for row in rejections),
             'census_complete': bool(census_complete and supplied_tasks == set(TASKS)),
             'missing_tasks': [task for task in TASKS if task not in supplied_tasks],
             'ranking_scope': 'supplied_candidate_snapshot',
             'ranking_rule': 'likes DESC, downloads DESC, id casefold ASC, id ASC',
             'downloads_window': 'Hub reported recent 30 days; not annual downloads',
             'scene_quotas': None, 'scene_quota_note': 'Original workflow selects one global target; no per-scene quotas.',
             'rule_sources': list(RULE_SOURCES), 'network_requested': False, 'source_executed': False}
    result = {'rows': rows, 'selected_hub': selected_hub, 'eligible': eligible,
              'exclusions': exclusions, 'rejections': rejections, 'issues': issues, 'audit': audit}
    if require_target and len(rows) != target:
        raise HotCatalogSelectionError(result)
    return result
