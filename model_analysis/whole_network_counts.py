"""Count declared multimodal network components from source, independently."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from .io_utils import read_jsonl
from .network_count_utils import _digest_file, _model_input, _network_model_result
from .network_operators import operator_for_api


ROLES = ("vision", "connector", "language", "other")
INITIAL_CONSTRUCTOR_BUDGET = 1200
RETRY_CONSTRUCTOR_BUDGET = 4800


def _component_name(root):
    return root.get("instance_path") or root.get("path") or root.get("component") or "model"


def _role(root):
    role = root.get("component_role") or root.get("role")
    aliases = {"vision_encoder": "vision", "vision_tower": "vision", "language_model": "language",
               "multimodal_connector": "connector", "projector": "connector", "text_encoder": "language"}
    role = aliases.get(role, role)
    return role if role in ROLES else "other"


class _ComponentWorker:
    def __init__(self, settings, cache_dir, offline):
        from .collector import HubClient
        from .source_inventory import RepositorySources

        self.settings = {"network_max_constructors": INITIAL_CONSTRUCTOR_BUDGET,
                         "network_resolve_literal_text_config": True, **settings}
        self.retry_constructors = "network_max_constructors" not in settings
        self.max_calls = int(settings.get("network_max_calls", 5000))
        limit = int(settings.get("source_trace_max_files", 12))
        client = HubClient(cache_dir, offline, 1, timeout=15) if cache_dir and limit else None
        self.sources = RepositorySources(client, limit)

    def analyze(self, model):
        from .network_components import discover_components
        from .network_forward import trace_resolved_root
        from .network_structure import resolve_network
        from .source_resolver import resolve_sources

        mid = model["model_id"]
        try:
            resolved = resolve_sources(model, self.settings, load_repository_file=self.sources)
            network = resolve_network(model, resolved=resolved, settings=self.settings)
            if self.retry_constructors and network["structure"].visits >= INITIAL_CONSTRUCTOR_BUDGET:
                network = resolve_network(model, resolved=resolved,
                                          settings={**self.settings, "network_max_constructors": RETRY_CONSTRUCTOR_BUDGET})
            discovery = discover_components(model, network)
        except (RecursionError, OverflowError):
            return {"model_id": mid, "entries": []}
        entries = []
        for root in discovery.get("roots") or []:
            name, role = _component_name(root), _role(root)
            root = {**root, "component": name}
            try:
                result = trace_resolved_root(root, network["load_module"], model_id=mid, max_calls=self.max_calls)
            except (RecursionError, OverflowError):
                continue
            expanded = _network_model_result(model, [root], result, [])
            # Each discovered entry owns one physical component scope. No
            # wrapper/root count is added over independently counted children.
            coverage = result.get("coverage") or {}
            method_coverage = list((coverage.get("methods") or {}).values()) or [coverage]
            roots_complete = (all(item.get("status") == "resolved_static_paths" for item in method_coverage)
                              and not expanded["has_issues"] and not root.get("scope_partial"))
            multiplier = root.get("component_multiplier", 1)
            if not isinstance(multiplier, int) or isinstance(multiplier, bool) or not 1 <= multiplier <= 100_000:
                multiplier, roots_complete = 1, False
            rows = [(name, entry, "component_entry" if roots_complete else "resolved_component_subset",
                     raw, operator, count * multiplier, None, None)
                    for _, entry, _, raw, operator, count, _, _ in expanded["rows"]]
            entries.append({"role": role, "rows": rows})
        return {"model_id": mid, "entries": entries}


_WORKER = None


def _init_worker(settings, cache_dir, offline):
    global _WORKER
    _WORKER = _ComponentWorker(settings, cache_dir, offline)


def _batch(models):
    return [_WORKER.analyze(model) for model in models]


def _analyze(models, settings, cache_dir, offline):
    workers = min(8, max(1, int(settings.get("workers", 8))))
    args = (settings, cache_dir, offline)
    if len(models) <= 16 or workers == 1:
        worker = _ComponentWorker(*args)
        for model in models:
            yield worker.analyze(model)
        return
    stride = 48
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=args) as pool:
        tasks = [pool.submit(_batch, models[index:index + stride]) for index in range(0, len(models), stride)]
        done = 0
        for future in as_completed(tasks):
            batch = future.result()
            yield from batch
            done += len(batch)
            if done // 250 != (done - len(batch)) // 250 or done == len(models):
                print(f"whole network counts: {done}/{len(models)} models checked", flush=True)



def _normalize_model_counts(result, mapping):
    """Deduplicate raw identities, then merge aliases within one physical scope.

    The evaluator already expands each API for its entry. Equivalent repeated
    evidence must not add uses; a disagreement invalidates that raw identity.
    This function retains component, entry and completeness boundaries until
    aggregation and never applies a second structural multiplier.
    """
    candidates = {}
    rejected = 0
    for entry in result.get('entries') or []:
        role = entry.get('role')
        for row in entry.get('rows') or []:
            if not isinstance(row, (tuple, list)) or len(row) != 8:
                rejected += 1
                continue
            component, method, scope, api, declared, count, _url, _evidence = row
            if (role not in ROLES or not all(isinstance(value, str) and value for value in (component, method, api))
                    or scope not in {'component_entry', 'resolved_component_subset'}
                    or not isinstance(count, int) or isinstance(count, bool) or count <= 0):
                rejected += 1
                continue
            operator = operator_for_api(api, explicit_dtype=declared == 'Convert')
            if not operator or operator != declared:
                rejected += 1
                continue
            key = (role, component, method, scope, api)
            value = (operator, count)
            if key not in candidates:
                candidates[key] = value
            elif candidates[key] is not None and candidates[key][1] != count:
                # None is a permanent tombstone, including later matching rows.
                candidates[key] = None
    normalized = Counter()
    valid_raw = 0
    for (role, component, method, scope, api), value in candidates.items():
        if value is None:
            continue
        operator, count = value
        if mapping.setdefault(api, operator) != operator:
            raise ValueError(f'Conflicting operator alias: {api}')
        valid_raw += 1
        normalized[(role, component, method, scope, operator)] += count
    return normalized, {'raw_count_rows': valid_raw, 'rejected_count_rows': rejected,
                        'conflicting_duplicate_rows': sum(value is None for value in candidates.values())}


def aggregate_network_counts(results, model_ids):
    """Return only aggregate counts; per-model records are consumed and released.

    A model enters parsed_model_count only after a positive, mapped record
    survives raw-identity conflict handling. This means confirmed partial
    parsing, not a fully resolved model. Empty or merely 'resolved' entries do
    not enlarge the frequency denominator.
    """
    expected = list(model_ids)
    if len(expected) != len(set(expected)):
        raise ValueError('Duplicate input model IDs')
    expected = set(expected)
    seen, parsed, mapping, frequency = set(), set(), {}, {}
    audit = Counter()
    for result in results:
        mid = result.get('model_id')
        if mid not in expected:
            raise ValueError(f'Unexpected model result: {mid}')
        if mid in seen:
            raise ValueError(f'Duplicate model result: {mid}')
        seen.add(mid)
        normalized, counts = _normalize_model_counts(result, mapping)
        audit.update(counts)
        if normalized:
            parsed.add(mid)
        audit['count_rows'] += len(normalized)
        for (_role_name, _component, _entry, _scope, operator), count in normalized.items():
            item = frequency.setdefault(operator, {'models': set(), 'confirmed_source_occurrences': 0})
            item['models'].add(mid)
            item['confirmed_source_occurrences'] += count
    if seen != expected:
        raise ValueError(f'Missing analysis results for {len(expected-seen)} models')
    denominator = len(parsed)
    operators = []
    for operator, item in frequency.items():
        model_count = len(item['models'])
        percentage = (Decimal(model_count) * 100 / Decimal(denominator)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        operators.append({'operator': operator, 'model_count': model_count, 'parsed_model_count': denominator,
                          'model_frequency_pct': float(percentage),
                          'confirmed_source_occurrences': item['confirmed_source_occurrences']})
    operators.sort(key=lambda row: (-row['model_count'], row['operator']))
    summary = {'model_count': len(expected), 'parsed_model_count': denominator,
               'models_with_counts': denominator, 'models_without_counts': len(expected)-denominator,
               'operator_type_count': len(operators), 'count_rows': audit['count_rows'],
               'raw_count_rows': audit['raw_count_rows'], 'rejected_count_rows': audit['rejected_count_rows'],
               'conflicting_duplicate_rows': audit['conflicting_duplicate_rows']}
    return {'summary': summary, 'operators': operators}


def run_whole_network_counts(analysis_dir, settings, *, offline=False, cache_dir=None):
    """Read model definitions and return aggregates without persisting analysis.

    No operator-detail, database, TXT, report or manifest output is created.
    Source acquisition and the existing parallel constructor/forward parser
    remain unchanged; the caller owns presentation of the returned aggregate.
    """
    root = Path(analysis_dir).resolve()
    input_path = root / 'models.jsonl'
    models = [_model_input(model) for model in read_jsonl(input_path)]
    expected = int(settings.get('expected_count', len(models)))
    model_ids = [model['model_id'] for model in models]
    if len(models) != expected or len(set(model_ids)) != expected:
        raise ValueError(f'Expected {expected} distinct model definitions')
    max_calls = int(settings.get('network_max_calls', 5000))
    if not 1 <= max_calls <= 100_000:
        raise ValueError('network_max_calls must be between 1 and 100000')
    input_hash = _digest_file(input_path)
    print(f'whole network counts: resolving actual component definitions for {len(models)} models', flush=True)
    result = aggregate_network_counts(_analyze(models, settings, cache_dir, offline), model_ids)
    result['input_models_sha256'] = input_hash
    return result
