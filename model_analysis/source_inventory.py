"""Read repository source files at the model snapshot."""

from collections import defaultdict
from hashlib import sha256
from pathlib import PurePosixPath
import re
from urllib.parse import quote

class RepositorySources:
    """Fetch only declared Python paths at the model snapshot, as UTF-8 text."""

    def __init__(self, client, max_files):
        self.client = client
        self.max_files = max_files
        self.records = {}
        self.attempted = defaultdict(set)

    def __call__(self, model, filename):
        path = PurePosixPath(filename)
        if path.is_absolute() or ".." in path.parts or str(path) != filename or path.suffix != ".py":
            return None
        revision = model.get("snapshot_sha") or ""
        repo_id = model.get("resolved_model_id") or model["model_id"]
        if not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            return None
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", repo_id) or any(part in {".", ".."} for part in repo_id.split("/")):
            return None
        if not any(isinstance(file, dict) and file.get("rfilename") == filename
                   for file in (model.get("hub") or {}).get("siblings", [])):
            return None
        key = (model["model_id"], revision, filename)
        if key in self.records:
            return self.records[key]
        attempts = self.attempted[model["model_id"]]
        if not self.client or filename in attempts or len(attempts) >= self.max_files:
            return None
        attempts.add(filename)
        response = self.client.file(repo_id, revision, filename)
        if response.get("status") != 200 or not isinstance(response.get("text"), str):
            return None
        text = response["text"]
        if text.startswith("version https://git-lfs.github.com/spec/v1"):
            return None
        row = {"model_id": model["model_id"], "file": filename, "sha": revision,
               "url": f"https://huggingface.co/{quote(repo_id, safe='/')}/blob/{revision}/{quote(filename, safe='/')}",
               "text": text, "content_sha256": sha256(text.encode()).hexdigest()}
        self.records[key] = row
        return row

