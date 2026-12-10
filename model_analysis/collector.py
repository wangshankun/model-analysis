"""Read-only HF collection, pinned files, bounded concurrency and disk cache.

List endpoints prefill the exact catalog by primary task. This avoids thousands
of individual API calls. Missing IDs alone use model_info. No weights or remote
Python are executed. Downloaded Python is treated as source text only.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, quote, urljoin, urlparse
import requests
from .catalog import TASKS as CAPTURE_TASKS
from .io_utils import digest, utc_now

EXPAND = ["sha", "baseModels", "config", "cardData", "tags", "likes", "downloads", "downloadsAllTime", "library_name", "siblings", "createdAt", "lastModified", "pipeline_tag", "gated"]
CAPTURE_API = "https://huggingface.co/api/models"
# Keep the attachment's lightweight census fields separate from metadata enrichment.
CAPTURE_FIELDS = ("likes", "downloads", "pipeline_tag", "author", "createdAt", "lastModified", "library_name", "sha")
CAPTURE_PAGE_SIZE = 1000
_PAGE_REQUEST_HINTS = {
    "ProxyError": "请检查 VPN、HTTPS_PROXY 和代理认证。",
    "InvalidProxyURL": "请检查 HTTPS_PROXY 的 URL 格式。",
    "ConnectTimeout": "连接超时，请检查到 Hugging Face 的网络或代理。",
    "ReadTimeout": "读取响应超时，请检查网络或稍后重试。",
    "Timeout": "请求超时，请检查网络或稍后重试。",
    "ConnectionError": "请检查 VPN、HTTPS_PROXY 和到 huggingface.co 的连通性。",
    "SSLError": "请检查代理证书及 REQUESTS_CA_BUNDLE。",
    "ChunkedEncodingError": "响应传输中断，请检查网络或代理后重试。",
    "file_size_limit": "榜单分页响应超过大小限制。",
    "invalid_utf8_page": "榜单分页响应无法按 UTF-8 解码。",
    "offline_cache_miss": "离线缓存中缺少该页。",
}


class HubClient:
    def __init__(self, cache_dir, offline=False, workers=12, timeout=35):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline, self.workers, self.timeout = offline, workers, timeout
        self.local = threading.local()
        self.lock = threading.Lock()
        self.blocked_until = {"api": 0., "resolvers": 0.}
        self.stats = {"cache_hits": 0, "requests": 0, "rate_limit_retries": 0, "failures": 0}

    def session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers.update({"User-Agent": "multimodal-static-analysis/0.1 (metadata-only)"})
        return self.local.session

    def public_session(self):
        if not hasattr(self.local, "public_session"):
            session = requests.Session()
            session.auth = lambda request: request  # Suppress implicit netrc authentication.
            session.headers.update({"User-Agent": "multimodal-static-analysis/0.1 (metadata-only)"})
            self.local.public_session = session
        return self.local.public_session

    def get(self, url, params=None, max_bytes=2_000_000, *, public=False):
        key = digest([url, params, "public"] if public else [url, params])
        path = self.cache_dir / key[:2] / (key + ".json.gz")
        if path.exists():
            try:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    cached = json.load(handle)
                if public and (not isinstance(cached.get("text"), str)
                               or cached.get("body_sha256") != sha256(cached["text"].encode("utf-8")).hexdigest()):
                    raise ValueError("Anonymous page cache checksum mismatch")
                is_api = "/api/" in url
                stamp = cached.get("observed_at")
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds() if stamp else float("inf")
                status = cached.get("status")
                if status in (200, 404, 401, 403) and (self.offline or not is_api and status == 200 or 0 <= age < 86400):
                    with self.lock: self.stats["cache_hits"] += 1
                    return cached
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if self.offline:
            return {"status": 0, "error": "offline_cache_miss", "url": url}
        bucket = "api" if "/api/" in url else "resolvers"
        for attempt in range(4):
            while True:
                with self.lock: delay = self.blocked_until[bucket] - time.monotonic()
                if delay <= 0: break
                time.sleep(min(delay, 5))
            try:
                with self.lock: self.stats["requests"] += 1
                session = self.public_session() if public else self.session()
                response = session.get(url, params=params, timeout=self.timeout, stream=True,
                                       **({"allow_redirects": False} if public else {}))
                status = response.status_code
                rate = response.headers.get("RateLimit", "")
                remaining = re.search(r";r=(\d+)", rate)
                reset = re.search(r";t=(\d+)", rate)
                if remaining and int(remaining.group(1)) < self.workers and reset:
                    with self.lock:
                        self.blocked_until[bucket] = max(self.blocked_until[bucket], time.monotonic() + int(reset.group(1)) + 1)
                if status == 429:
                    result = {"status": 429, "error": "retry_exhausted", "url": url, "observed_at": utc_now()}
                    try: delay = float(response.headers.get("Retry-After", "0") or 0)
                    except ValueError: delay = 0
                    delay = max(delay, int(reset.group(1)) + 1 if reset else min(30, 2 ** (attempt + 1)))
                    response.close()
                    with self.lock:
                        self.stats["rate_limit_retries"] += 1
                        self.blocked_until[bucket] = max(self.blocked_until[bucket], time.monotonic() + delay)
                    continue
                if status >= 500 and attempt < 3:
                    response.close()
                    time.sleep(2 ** attempt)
                    continue
                chunks, size = [], 0
                for chunk in response.iter_content(65536):
                    size += len(chunk)
                    if size > max_bytes:
                        response.close()
                        return {"status": 0, "error": "file_size_limit", "url": url}
                    chunks.append(chunk)
                raw = b"".join(chunks)
                try:
                    text = raw.decode("utf-8", errors="strict" if public else "replace")
                except UnicodeDecodeError:
                    response.close()
                    return {"status": 0, "error": "invalid_utf8_page", "url": url, "observed_at": utc_now()}
                result = {"status": status, "text": text,
                          "body_sha256": sha256(raw).hexdigest(),
                          "url": response.url, "observed_at": utc_now(), "next": response.links.get("next", {}).get("url"),
                          "http_date": response.headers.get("Date"), "request_id": response.headers.get("X-Request-Id")}
                response.close()
                break
            except requests.RequestException as error:
                # Exception strings may contain proxy credentials; store only the type.
                result = {"status": 0, "error": type(error).__name__, "url": url, "observed_at": utc_now()}
                if attempt < 3: time.sleep(2 ** attempt)
        if result["status"] in (200, 404, 401, 403):
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with gzip.open(temp, "wt", encoding="utf-8") as handle:
                    json.dump(result, handle, ensure_ascii=False)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if result["status"] != 200:
            with self.lock: self.stats["failures"] += 1
        return result

    def model_info(self, model_id):
        return self.get("https://huggingface.co/api/models/" + quote(model_id, safe="/"), [("expand[]", field) for field in EXPAND])

    def file(self, model_id, sha, filename):
        return self.get(f"https://huggingface.co/{quote(model_id, safe='/')}/resolve/{quote(sha, safe='')}/{quote(filename, safe='/')}", max_bytes=1_000_000)


class CandidateCollectionError(RuntimeError):
    """An incomplete census must never masquerade as a complete ranked pool."""
    def __init__(self, task, reason, audit=None):
        self.task, self.reason, self.audit = task, reason, audit or {}
        message = f"Candidate census failed for {task}: {reason}"
        if reason == "page_request_failed":
            page = len(self.audit.get("pages", ())) + 1
            status, error = self.audit.get("status"), self.audit.get("error")
            message += f"，huggingface.co/api/models 第 {page} 页"
            if type(status) is int and 100 <= status <= 599:
                message += f"，HTTP {status}"
                if status == 429:
                    message += "。请求触发频率限制，请稍后重试。"
                elif status in (401, 403, 407):
                    message += "。请求被拒绝，请检查网络代理的访问策略和认证。"
                elif status >= 500:
                    message += "。上游服务或代理返回错误，请稍后重试。"
            elif isinstance(error, str) and error in _PAGE_REQUEST_HINTS:
                message += f"，{error}。{_PAGE_REQUEST_HINTS[error]}"
        super().__init__(message)


def _candidate_page_url(url, task):
    if not isinstance(url, str):
        raise CandidateCollectionError(task, "unsafe_pagination_url")
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.netloc != "huggingface.co" or parsed.path != "/api/models"
            or parsed.fragment or parsed.username or parsed.password):
        raise CandidateCollectionError(task, "unsafe_pagination_url")
    query = parse_qs(parsed.query, keep_blank_values=True)
    expected = {"pipeline_tag": [task], "sort": ["likes"], "direction": ["-1"],
                "limit": [str(CAPTURE_PAGE_SIZE)]}
    if any(query.get(key) != values for key, values in expected.items()):
        raise CandidateCollectionError(task, "pagination_filter_or_order_changed")
    if (set(query) - set(expected) - {"expand", "cursor"}
            or sorted(query.get("expand", [])) != sorted(CAPTURE_FIELDS)
            or "cursor" in query and (len(query["cursor"]) != 1 or not query["cursor"][0])):
        raise CandidateCollectionError(task, "unsafe_pagination_parameters")
    return tuple((key, tuple(values)) for key, values in sorted(query.items()))


def collect_candidate_pool(client, *, tasks=None, max_pages=None):
    """Acquire the attached script's complete positive-like census, without selecting.

    ``rows`` retain zero/missing-download observations and duplicate IDs across
    primary tasks in the original task order. Selection and tie-breaking belong
    to the caller. Audit hashes identify the pages read from the Hub.
    A page cap is only a safety bound: reaching it with a next page raises.
    """
    tasks = dict(CAPTURE_TASKS if tasks is None else tasks)
    if not tasks or any(task not in CAPTURE_TASKS for task in tasks):
        raise ValueError("Candidate tasks must be a nonempty subset of the attached primary tasks")
    if max_pages is not None and (isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1):
        raise ValueError("max_pages must be a positive integer or None")
    started = utc_now()

    def scan(task):
        params = [("pipeline_tag", task), ("sort", "likes"), ("direction", -1), ("limit", CAPTURE_PAGE_SIZE)]
        url = requests.Request("GET", CAPTURE_API, params=params + [("expand", field) for field in CAPTURE_FIELDS]).prepare().url
        rows, pages, seen_urls, seen_ids = [], [], set(), set()
        previous = None
        while True:
            identity = _candidate_page_url(url, task)
            if identity in seen_urls:
                raise CandidateCollectionError(task, "repeated_cursor", {"pages": pages})
            seen_urls.add(identity)
            response = client.get(url, max_bytes=25_000_000, public=True)
            if response.get("status") != 200:
                raise CandidateCollectionError(task, "page_request_failed", {"pages": pages, "status": response.get("status"), "error": response.get("error")})
            if _candidate_page_url(response.get("url") or url, task) != identity:
                raise CandidateCollectionError(task, "response_request_identity_changed", {"pages": pages})
            try:
                raw = json.loads(response["text"])
                if not isinstance(response.get("observed_at"), str):
                    raise ValueError("Missing observation time")
                stamp = datetime.fromisoformat(response["observed_at"].replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    raise ValueError("Unpinned observation time")
                stamp = stamp.astimezone(timezone.utc).isoformat()
            except (KeyError, TypeError, ValueError):
                raise CandidateCollectionError(task, "invalid_page_or_observation_time", {"pages": pages}) from None
            if not isinstance(raw, list) or len(raw) > CAPTURE_PAGE_SIZE:
                raise CandidateCollectionError(task, "invalid_page_shape", {"pages": pages})
            values = []
            for item in raw:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                    raise CandidateCollectionError(task, "invalid_model_record", {"pages": pages})
                likes = item.get("likes") if item.get("likes") is not None else 0
                downloads = item.get("downloads") if item.get("downloads") is not None else 0
                if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (likes, downloads)):
                    raise CandidateCollectionError(task, "invalid_ranking_metric", {"pages": pages})
                if item.get("pipeline_tag") != task:
                    raise CandidateCollectionError(task, "primary_task_changed", {"pages": pages})
                if item["id"] in seen_ids:
                    raise CandidateCollectionError(task, "duplicate_id_within_task", {"pages": pages})
                seen_ids.add(item["id"])
                values.append(likes)
            if values != sorted(values, reverse=True) or previous is not None and values and values[0] > previous:
                raise CandidateCollectionError(task, "likes_order_changed", {"pages": pages})
            previous = values[-1] if values else previous
            next_url = response.get("next")
            if next_url:
                if not isinstance(next_url, str):
                    raise CandidateCollectionError(task, "unsafe_pagination_url", {"pages": pages})
                next_url = urljoin(url, next_url)
                _candidate_page_url(next_url, task)
            if not raw and next_url:
                raise CandidateCollectionError(task, "empty_page_with_next", {"pages": pages})
            page_hash = sha256(response["text"].encode("utf-8")).hexdigest()
            if response.get("body_sha256") and response["body_sha256"] != page_hash:
                raise CandidateCollectionError(task, "page_checksum_mismatch", {"pages": pages})
            page = {"page": len(pages) + 1, "url": response.get("url") or url, "request_url": url,
                    "next": next_url, "source_page_sha256": page_hash,
                    "cache_key": digest([url, None, "public"]), "observed_at": stamp,
                    "http_date": response.get("http_date"), "request_id": response.get("request_id"),
                    "records": len(raw), "positive_likes_observations": sum(value > 0 for value in values),
                    "first_likes": values[0] if values else None, "last_likes": values[-1] if values else None}
            pages.append(page)
            rows.extend({**item, "obs_at": stamp, "observed_at": stamp, "snapshot_sha": item.get("sha"),
                         "source_task": task, "source_page_sha256": page_hash, "source_page_url": page["url"]}
                        for item, likes in zip(raw, values) if likes > 0)
            if 0 in values:
                reason = "reached_zero"
                break
            if not next_url:
                reason = "exhausted"
                break
            if max_pages is not None and len(pages) >= max_pages:
                raise CandidateCollectionError(task, "page_limit_before_complete_census", {"pages": pages})
            url = next_url
        audit = {"pages": pages, "reason": reason, "complete": True,
                 "raw_observations": sum(page["records"] for page in pages),
                 "positive_likes_observations": len(rows),
                 "zero_or_missing_downloads_observations": sum((row.get("downloads") or 0) == 0 for row in rows),
                 "missing_snapshot_sha_observations": sum(not row.get("snapshot_sha") for row in rows)}
        print(f"candidates {task}: {len(rows)} positive-like records; {len(pages)} pages; {reason}", flush=True)
        return {"task": task, "rows": rows, "audit": audit}

    with ThreadPoolExecutor(max_workers=min(5, client.workers)) as pool:
        results = list(pool.map(scan, tasks))
    rows = [row for result in results for row in result["rows"]]
    task_audit = {result["task"]: result["audit"] for result in results}
    unique = len({row["id"] for row in rows})
    summary = {"complete": True, "census_complete": True, "task_count": len(tasks),
               "page_count": sum(len(audit["pages"]) for audit in task_audit.values()),
               "raw_observations": sum(audit["raw_observations"] for audit in task_audit.values()),
               "positive_likes_observations": len(rows), "unique_positive_like_ids": unique,
               "duplicate_positive_like_observations": len(rows) - unique,
               "zero_or_missing_downloads_observations": sum((row.get("downloads") or 0) == 0 for row in rows)}
    return {"api": CAPTURE_API, "tasks": tasks, "capture_started_at": started, "capture_completed_at": utc_now(),
            "census_complete": True, "rows": rows, "task_audit": task_audit, "summary": summary}


def _attach_info(model, response, item=None):
    if response.get("status") != 200:
        model["metadata_status"] = "unavailable"
        model["errors"].append({"stage": "metadata", "status": response.get("status"), "reason": response.get("error", "http_error")})
        return
    try:
        data = item if item is not None else json.loads(response["text"])
        if not isinstance(data, dict) or not isinstance(data.get("id"), str):
            raise ValueError("Expected a model object")
        model["hub"] = data
        model["snapshot_sha"] = data.get("sha")
        model["observed_at"] = response.get("observed_at")
        model["metadata_status"] = "ok" if data.get("sha") and isinstance(data.get("siblings"), list) else "partial"
        model["errors"] = [error for error in model.get("errors", []) if error.get("stage") != "metadata"]
        if data.get("id") != model["model_id"]:
            model["resolved_model_id"] = data.get("id")
        review = model.get("scene_review") or {}
        model["scene_review_current_revision_verified"] = bool(review.get("sha") and review["sha"] == data.get("sha"))
    except (ValueError, TypeError) as error:
        model["metadata_status"] = "invalid_response"
        model["errors"].append({"stage": "metadata", "reason": type(error).__name__})


def collect_metadata(models, client, max_pages=8):
    def complete(model):
        hub = model.get("hub") or {}
        return model.get("metadata_status") == "ok" and bool(hub.get("sha")) and isinstance(hub.get("siblings"), list)
    pending = [model for model in models if not complete(model)]
    tasks = {}
    for model in pending:
        task = model.get("legacy", {}).get("sub_task_type") or model.get("legacy", {}).get("pipeline_tag")
        if task: tasks.setdefault(task, []).append(model)
    def scan(task, targets):
        wanted = {model["model_id"].casefold(): model for model in targets}
        url = "https://huggingface.co/api/models"
        params = [("pipeline_tag", task), ("sort", "likes"), ("direction", "-1"), ("limit", "500")] + [("expand[]", field) for field in EXPAND]
        for page in range(max_pages):
            response = client.get(url, params, max_bytes=25_000_000)
            if response.get("status") != 200: break
            try: items = json.loads(response["text"])
            except ValueError: break
            if not isinstance(items, list): break
            for item in items:
                if not isinstance(item, dict): continue
                model = wanted.pop(str(item.get("id", "")).casefold(), None)
                if model is not None: _attach_info(model, response, item)
            if not wanted or not items or not response.get("next"): break
            if all((item.get("likes") or 0) == 0 for item in items if isinstance(item, dict)): break
            url, params = response["next"], None
        return task, len(targets) - len(wanted), len(targets)
    with ThreadPoolExecutor(max_workers=min(6, client.workers)) as pool:
        futures = [pool.submit(scan, task, rows) for task, rows in tasks.items()]
        for future in as_completed(futures):
            task, found, total = future.result()
            print(f"metadata {task}: {found}/{total}", flush=True)
    remaining = [model for model in models if not complete(model)]
    def single(model):
        _attach_info(model, client.model_info(model["model_id"]))
    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        for i, _ in enumerate(pool.map(single, remaining), 1):
            if i % 50 == 0:
                print(f"metadata fallback: {i}/{len(remaining)}", flush=True)
    return models


def _read_file(model, client, filename):
    if filename in model.get("configs", {}) or filename in model.get("sources", {}): return
    sha = model.get("snapshot_sha")
    if not sha: return
    response = client.file(model.get("resolved_model_id") or model["model_id"], sha, filename)
    if response.get("status") != 200:
        issue = {"stage": "file", "file": filename, "status": response.get("status"), "reason": response.get("error", "http_error")}
        if issue not in model["errors"]: model["errors"].append(issue)
        return
    evidence = {"url": response["url"], "sha": sha, "observed_at": response.get("observed_at")}
    if filename.endswith(".json"):
        try:
            data = json.loads(response["text"])
            if not isinstance(data, dict): raise ValueError("configuration must be an object")
            model["configs"][filename] = data
            model.setdefault("config_evidence", {})[filename] = evidence
            model["errors"] = [error for error in model.get("errors", []) if not (error.get("stage") == "file" and error.get("file") == filename)]
        except ValueError:
            model["errors"].append({"stage": "file", "file": filename, "reason": "invalid_json"})
    else:
        model["sources"][filename] = {**evidence, "text": response["text"]}
        model["errors"] = [error for error in model.get("errors", []) if not (error.get("stage") == "file" and error.get("file") == filename)]


def collect_configs(models, client, readmes=True, source_limit=2):
    def one(model):
        plan = {"readmes": readmes, "source_limit": source_limit, "sha": model.get("snapshot_sha")}
        if model.get("files_complete") and model.get("file_collection_plan") == plan: return
        if not model.get("snapshot_sha") or "siblings" not in model.get("hub", {}):
            model["files_complete"] = False
            return
        siblings = {item.get("rfilename") for item in model.get("hub", {}).get("siblings", []) if isinstance(item, dict)}
        wanted = {name for name in siblings if name and name.endswith(("/config.json", "/adapter_config.json")) and name.count("/") <= 2}
        wanted.update(name for name in ["config.json", "model_index.json", "adapter_config.json", "preprocessor_config.json", "processor_config.json", "scheduler/scheduler_config.json"] if name in siblings)
        # Explicit model_index components, never any weight files.
        for name in sorted(wanted): _read_file(model, client, name)
        for name, component in model.get("configs", {}).get("model_index.json", {}).items():
            if not name.startswith("_") and isinstance(component, list):
                path = name + "/config.json"
                if path in siblings: _read_file(model, client, path)
        if readmes and "README.md" in siblings: _read_file(model, client, "README.md")
        pyfiles = sorted(name for name in siblings if name and name.endswith(".py") and ("model" in name or "pipeline" in name))[:source_limit]
        for name in pyfiles: _read_file(model, client, name)
        collected = set(model.get("configs", {})) | set(model.get("sources", {}))
        model["errors"] = [error for error in model.get("errors", []) if not (error.get("stage") == "file" and error.get("file") in collected)]
        model["files_complete"] = model.get("metadata_status") == "ok" and not any(
            error.get("stage") == "file" and error.get("reason") not in {"file_size_limit", "invalid_json"}
            and error.get("status", 0) in (0, 429, 500, 502, 503, 504) for error in model.get("errors", []))
        model["file_collection_plan"] = plan
    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        futures = {pool.submit(one, model): model for model in models}
        for i, future in enumerate(as_completed(futures), 1):
            try: future.result()
            except Exception as error:
                futures[future]["errors"].append({"stage": "files", "reason": type(error).__name__})
            if i % 100 == 0 or i == len(models):
                print(f"configs: {i}/{len(models)}; HTTP {client.stats['requests']}; cached {client.stats['cache_hits']}", flush=True)
    return models
