"""Collection regressions use mocked responses only; never contact the Hub."""
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

import requests

from model_analysis.collector import (
    CAPTURE_FIELDS, CAPTURE_TASKS, CandidateCollectionError,
    HubClient, _attach_info, _read_file, collect_candidate_pool, collect_configs, collect_metadata,
)


def row(mid="org/model"):
    return {"model_id": mid, "legacy": {"sub_task_type": "image-text-to-text"},
            "primary_scene": "多模态理解", "supported_scenes": ["多模态理解"],
            "hub": {}, "configs": {}, "sources": {}, "errors": [],
            "metadata_status": "not_collected", "snapshot_sha": None, "observed_at": None}


def response(status=200, value=None, *, text=None):
    return {"status": status, "text": json.dumps(value) if text is None else text,
            "url": "https://huggingface.co/example", "observed_at": "2026-12-09T00:00:00Z"}


def http_response(status=200, text="{}"):
    result = Mock()
    result.status_code = status
    result.headers = {}
    result.url = "https://huggingface.co/api/models/org/model"
    result.links = {}
    result.iter_content.return_value = [text.encode()]
    return result


class ClientCacheTests(unittest.TestCase):
    def test_anonymous_census_has_separate_cache_and_no_redirects(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory)
            normal, public = Mock(), Mock()
            normal.get.return_value = http_response(text='{"private":"existing"}')
            public.get.return_value = http_response(text='[]')
            url = "https://huggingface.co/api/models/org/model"
            with patch.object(client, "session", return_value=normal), patch.object(client, "public_session", return_value=public):
                client.get(url)
                captured = client.get(url, public=True)
            self.assertEqual(captured["text"], "[]")
            self.assertFalse(public.get.call_args.kwargs["allow_redirects"])
            self.assertNotIn("allow_redirects", normal.get.call_args.kwargs)
            offline = HubClient(directory, offline=True)
            self.assertEqual(offline.get(url, public=True), captured)
            self.assertEqual(len(list(Path(directory).rglob("*.json.gz"))), 2)

    def test_anonymous_session_suppresses_netrc_credentials(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory)
            with patch("requests.sessions.get_netrc_auth", return_value=("private", "secret")) as netrc:
                request = client.public_session().prepare_request(requests.Request("GET", "https://huggingface.co/api/models"))
            netrc.assert_not_called()
            self.assertNotIn("Authorization", request.headers)

    def test_success_is_cached_and_can_be_read_offline(self):
        with TemporaryDirectory() as directory:
            online = HubClient(directory)
            session = Mock()
            session.get.return_value = http_response(text='{"id":"org/model"}')
            with patch.object(online, "session", return_value=session):
                first = online.model_info("org/model")
            offline = HubClient(directory, offline=True)
            with patch.object(offline, "session", side_effect=AssertionError("network forbidden")):
                second = offline.model_info("org/model")
            self.assertEqual(first, second)
            self.assertEqual(offline.stats["cache_hits"], 1)

    def test_offline_cache_miss_preserves_explicit_reason(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory, offline=True)
            with patch.object(client, "session", side_effect=AssertionError("network forbidden")):
                result = client.model_info("org/missing")
            self.assertEqual(result["error"], "offline_cache_miss")
            self.assertEqual(client.stats["requests"], 0)

    def test_transient_error_retries_and_is_not_cached_as_success(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory)
            session = Mock()
            session.get.side_effect = [http_response(503), http_response(200)]
            with patch.object(client, "session", return_value=session), patch("model_analysis.collector.time.sleep"):
                result = client.model_info("org/model")
            self.assertEqual(result["status"], 200)
            self.assertEqual(session.get.call_count, 2)

    def test_exception_strings_do_not_disclose_proxy_credentials(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory)
            session = Mock()
            session.get.side_effect = requests.exceptions.ProxyError("https://private-user:secret-token@proxy.test")
            with patch.object(client, "session", return_value=session), patch("model_analysis.collector.time.sleep"):
                result = client.model_info("org/model")
            serialized = json.dumps(result)
            self.assertNotIn("secret-token", serialized)
            self.assertNotIn("private-user", serialized)
            self.assertEqual(result["error"], "ProxyError")
            self.assertEqual(list(Path(directory).rglob("*.json.gz")), [])

    def test_exhausted_rate_limits_supersede_earlier_connection_error(self):
        with TemporaryDirectory() as directory:
            client = HubClient(directory)
            session = Mock()
            session.get.side_effect = [requests.exceptions.ProxyError()] + [http_response(429) for _ in range(3)]
            with (patch.object(client, "session", return_value=session),
                  patch("model_analysis.collector.time.sleep"),
                  patch("model_analysis.collector.time.monotonic", side_effect=count(step=60))):
                result = client.model_info("org/model")
            self.assertEqual(result["status"], 429)
            self.assertEqual(result["error"], "retry_exhausted")


class CollectionTests(unittest.TestCase):
    def client(self):
        client = Mock()
        client.workers = 2
        client.stats = {"requests": 0, "cache_hits": 0}
        return client

    def test_list_prefill_preserves_exact_catalog_and_missing_falls_back(self):
        models = [row("org/a"), row("org/b")]
        original_ids = [m["model_id"] for m in models]
        client = self.client()
        client.get.return_value = response(value=[
            {"id": "not/in-catalog", "likes": 9000, "sha": "0" * 40},
            {"id": "org/a", "likes": 20, "downloads": 30, "sha": "a" * 40, "siblings": []},
        ])
        client.model_info.return_value = response(value={"id": "org/b", "sha": "b" * 40, "siblings": []})
        with patch("builtins.print"):
            collect_metadata(models, client)
        self.assertEqual([m["model_id"] for m in models], original_ids)
        self.assertEqual(models[0]["hub"]["likes"], 20)
        self.assertEqual(models[0]["snapshot_sha"], "a" * 40)
        self.assertEqual(models[0]["observed_at"], "2026-12-09T00:00:00Z")
        client.model_info.assert_called_once_with("org/b")

    def test_existing_metadata_is_not_requested_again(self):
        models = [row()]
        models[0].update(metadata_status="ok", snapshot_sha="a" * 40,
                         hub={"id": "org/model", "sha": "a" * 40, "siblings": []})
        client = self.client()
        collect_metadata(models, client)
        client.get.assert_not_called()
        client.model_info.assert_not_called()

    def test_unavailable_model_keeps_membership_and_failure_record(self):
        models = [row()]
        client = self.client()
        client.get.return_value = response(503)
        client.model_info.return_value = response(404)
        with patch("builtins.print"):
            collect_metadata(models, client)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["metadata_status"], "unavailable")
        self.assertEqual(models[0]["errors"][-1]["status"], 404)

    def test_non_object_model_info_is_recorded_instead_of_crashing(self):
        for bad in ([], None, "unexpected"):
            with self.subTest(payload=bad):
                model = row()
                _attach_info(model, response(value=bad))
                self.assertNotEqual(model["metadata_status"], "ok")
                self.assertTrue(model["errors"])

    def test_non_object_list_entry_does_not_abort_other_models(self):
        models = [row()]
        client = self.client()
        client.get.return_value = response(value=[None, "garbage", {"id": "org/model", "sha": "a" * 40, "siblings": []}])
        with patch("builtins.print"):
            collect_metadata(models, client)
        self.assertEqual(models[0]["metadata_status"], "ok")
        client.model_info.assert_not_called()

    def test_incomplete_list_prefill_uses_single_model_fallback(self):
        models = [row()]
        client = self.client()
        client.get.return_value = response(value=[{"id": "org/model", "likes": 20}])
        client.model_info.return_value = response(value={"id": "org/model", "sha": "a" * 40, "siblings": []})
        with patch("builtins.print"):
            collect_metadata(models, client)
        client.model_info.assert_called_once_with("org/model")
        self.assertEqual(models[0]["snapshot_sha"], "a" * 40)

    def test_incomplete_existing_metadata_is_retried(self):
        models = [row()]
        models[0].update(metadata_status="ok", hub={"id": "org/model"})
        client = self.client()
        client.get.return_value = response(value=[])
        client.model_info.return_value = response(value={"id": "org/model", "sha": "a" * 40, "siblings": []})
        with patch("builtins.print"):
            collect_metadata(models, client)
        client.model_info.assert_called_once_with("org/model")
        self.assertEqual(models[0]["snapshot_sha"], "a" * 40)

    def test_config_accepts_only_json_object_and_never_executes_python(self):
        model = row()
        model["snapshot_sha"] = "a" * 40
        client = self.client()
        client.file.return_value = response(value=[])
        _read_file(model, client, "config.json")
        self.assertNotIn("config.json", model["configs"])
        self.assertEqual(model["errors"][-1]["reason"], "invalid_json")
        source = "raise RuntimeError('must never execute downloaded Python')"
        client.file.return_value = response(text=source)
        _read_file(model, client, "modeling_custom.py")
        self.assertEqual(model["sources"]["modeling_custom.py"]["text"], source)

    def test_successful_file_retry_can_complete_after_transient_failure(self):
        model = row()
        model.update(metadata_status="ok", snapshot_sha="a" * 40,
                     hub={"siblings": [{"rfilename": "config.json"}]})
        client = self.client()
        client.file.side_effect = [response(503), response(value={"hidden_size": 64})]
        with patch("builtins.print"):
            collect_configs([model], client, readmes=False)
            self.assertFalse(model["files_complete"])
            collect_configs([model], client, readmes=False)
        self.assertEqual(model["configs"]["config.json"]["hidden_size"], 64)
        self.assertTrue(model["files_complete"])

    def test_missing_sha_or_file_listing_does_not_claim_complete(self):
        for sha, hub in [(None, {"siblings": [{"rfilename": "config.json"}]}), ("a" * 40, {})]:
            with self.subTest(sha=sha, hub=hub):
                model = row()
                model.update(metadata_status="ok", snapshot_sha=sha, hub=hub)
                client = self.client()
                with patch("builtins.print"):
                    collect_configs([model], client)
                self.assertFalse(model.get("files_complete", False))


class CandidatePoolTests(unittest.TestCase):
    task = "image-text-to-text"

    def item(self, model_id, likes, downloads=1, task=None):
        return {"id": model_id, "likes": likes, "downloads": downloads,
                "pipeline_tag": task or self.task, "sha": "a" * 40}

    def next_url(self, url, cursor):
        parsed = urlparse(url)
        query = [(key, value) for key, value in parse_qsl(parsed.query) if key != "cursor"]
        return parsed._replace(query=urlencode(query + [("cursor", cursor)])).geturl()

    def client(self, pages):
        client = Mock()
        client.workers = 1
        observed = []
        def get(url, **kwargs):
            observed.append((url, kwargs))
            spec = pages[len(observed) - 1]
            data = spec.get("rows", [])
            result = {"status": spec.get("status", 200), "text": json.dumps(data), "url": url,
                      "observed_at": "2026-12-09T01:00:00Z", "next": None}
            if "cursor" in spec:
                result["next"] = self.next_url(url, spec["cursor"])
            if "next" in spec:
                result["next"] = spec["next"](url) if callable(spec["next"]) else spec["next"]
            result.update(spec.get("override", {}))
            return result
        client.get.side_effect = get
        return client, observed

    def capture(self, client, **kwargs):
        with patch("builtins.print"):
            return collect_candidate_pool(client, tasks={self.task: "多模态理解"}, **kwargs)

    def test_exact_attached_tasks_fields_ties_and_zero_downloads_are_preserved(self):
        self.assertEqual(len(CAPTURE_TASKS), 27)
        self.assertEqual(list(CAPTURE_TASKS)[:2], ["image-text-to-text", "visual-question-answering"])
        client, calls = self.client([
            {"rows": [self.item("org/a", 10, 0), self.item("org/b", 5, 2)], "cursor": "page2"},
            {"rows": [self.item("org/c", 5, 90), self.item("org/zero", 0)], "cursor": "unused"},
        ])
        result = self.capture(client)
        self.assertEqual([row["id"] for row in result["rows"]], ["org/a", "org/b", "org/c"])
        self.assertEqual(result["rows"][0]["downloads"], 0)
        self.assertEqual(result["rows"][0]["snapshot_sha"], "a" * 40)
        self.assertEqual(result["rows"][0]["obs_at"], "2026-12-09T01:00:00+00:00")
        self.assertEqual(result["rows"][0]["obs_at"], result["rows"][0]["observed_at"])
        self.assertEqual(len(result["rows"][0]["source_page_sha256"]), 64)
        query = parse_qs(urlparse(calls[0][0]).query)
        self.assertEqual(query["limit"], ["1000"])
        self.assertEqual(query["sort"], ["likes"])
        self.assertEqual(query["direction"], ["-1"])
        self.assertEqual(query["expand"], list(CAPTURE_FIELDS))
        self.assertTrue(all(call[1]["public"] for call in calls))
        self.assertEqual(result["task_audit"][self.task]["reason"], "reached_zero")
        self.assertEqual(result["summary"]["zero_or_missing_downloads_observations"], 1)
        self.assertEqual(result["summary"]["raw_observations"], 4)
        self.assertTrue(result["census_complete"])

    def test_cap_cannot_silently_truncate_a_tie_band(self):
        client, _ = self.client([{"rows": [self.item("org/a", 5)], "cursor": "more"}])
        with self.assertRaises(CandidateCollectionError) as caught:
            self.capture(client, max_pages=1)
        self.assertEqual(caught.exception.reason, "page_limit_before_complete_census")

    def test_no_next_and_empty_task_are_explicit_complete_boundaries(self):
        for rows in ([self.item("org/a", 1)], []):
            with self.subTest(rows=rows):
                client, _ = self.client([{"rows": rows}])
                result = self.capture(client)
                self.assertEqual(result["task_audit"][self.task]["reason"], "exhausted")
                self.assertTrue(result["summary"]["complete"])

    def test_unsafe_incomplete_or_inconsistent_pages_fail(self):
        cases = [
            ([{"status": 503}], "page_request_failed"),
            ([{"rows": {"id": "org/a"}}], "invalid_page_shape"),
            ([{"rows": [None]}], "invalid_model_record"),
            ([{"rows": [self.item("org/a", True)]}], "invalid_ranking_metric"),
            ([{"rows": [self.item("org/a", 2, task="image-to-3d")]}], "primary_task_changed"),
            ([{"rows": [self.item("org/a", 1), self.item("org/b", 2)]}], "likes_order_changed"),
            ([{"rows": [self.item("org/a", 2)], "cursor": "next"}, {"rows": [self.item("org/b", 3)]}], "likes_order_changed"),
            ([{"rows": [self.item("org/a", 2)], "cursor": "next"}, {"rows": [self.item("org/a", 2)]}], "duplicate_id_within_task"),
            ([{"rows": [self.item("org/a", 2)], "next": lambda url: url}], "repeated_cursor"),
            ([{"rows": [], "cursor": "next"}], "empty_page_with_next"),
            ([{"rows": [], "next": "https://example.test/api/models"}], "unsafe_pagination_url"),
            ([{"rows": [], "next": lambda url: url.replace("sort=likes", "sort=downloads")}], "pagination_filter_or_order_changed"),
            ([{"rows": [], "next": lambda url: url + "&search=hidden"}], "unsafe_pagination_parameters"),
            ([{"rows": [], "override": {"body_sha256": "0" * 64}}], "page_checksum_mismatch"),
            ([{"rows": [], "override": {"observed_at": None}}], "invalid_page_or_observation_time"),
        ]
        for pages, reason in cases:
            with self.subTest(reason=reason):
                client, _ = self.client(pages)
                with self.assertRaises(CandidateCollectionError) as caught:
                    self.capture(client)
                self.assertEqual(caught.exception.reason, reason)

    def test_page_request_diagnostics_include_safe_details(self):
        cases = [
            ({"status": 0, "error": "ProxyError"}, "ProxyError"),
            ({"status": 429, "error": "retry_exhausted"}, "HTTP 429"),
            ({"status": 503}, "HTTP 503"),
            ({"status": 0, "error": "https://user:secret@example.test"}, "page_request_failed"),
        ]
        for failure, expected in cases:
            with self.subTest(expected=expected):
                client, _ = self.client([
                    {"rows": [self.item("org/a", 2)], "cursor": "next"},
                    {"override": failure},
                ])
                with self.assertRaises(CandidateCollectionError) as caught:
                    self.capture(client)
                message = str(caught.exception)
                self.assertIn("huggingface.co/api/models 第 2 页", message)
                self.assertIn(expected, message)
                self.assertNotIn("secret", message)

    def test_cross_task_duplicates_remain_for_caller_selection_in_task_order(self):
        second = "visual-question-answering"
        client, _ = self.client([
            {"rows": [self.item("org/same", 9)]},
            {"rows": [self.item("org/same", 8, task=second)]},
        ])
        with patch("builtins.print"):
            result = collect_candidate_pool(client, tasks={self.task: "多模态理解", second: "多模态理解"})
        self.assertEqual([row["source_task"] for row in result["rows"]], [self.task, second])
        self.assertEqual(result["summary"]["unique_positive_like_ids"], 1)
        self.assertEqual(result["summary"]["duplicate_positive_like_observations"], 1)


if __name__ == "__main__":
    unittest.main()
