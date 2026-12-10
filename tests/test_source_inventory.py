from unittest.mock import Mock

from model_analysis.source_inventory import RepositorySources


def test_repository_loader_requires_declared_pinned_python_and_reuses_text():
    client = Mock()
    client.file.return_value = {"status": 200, "text": "import torch\n"}
    revision = "a" * 40
    model = {"model_id": "org/model", "snapshot_sha": revision, "hub": {"siblings": [
        {"rfilename": "pkg/modeling.py"}, {"rfilename": "pkg/other.py"},
        {"rfilename": "../escape.py"}, {"rfilename": "model.safetensors"},
    ]}}
    loader = RepositorySources(client, max_files=1)
    for rejected in ("../escape.py", "model.safetensors", "not_declared.py"):
        assert loader(model, rejected) is None
    assert loader(dict(model, snapshot_sha="main"), "pkg/modeling.py") is None
    source = loader(model, "pkg/modeling.py")
    client.file.assert_called_once_with("org/model", revision, "pkg/modeling.py")
    assert loader(model, "pkg/other.py") is None
    assert loader(model, "pkg/modeling.py") == source
    assert loader(dict(model, snapshot_sha="b" * 40), "pkg/modeling.py") is None
    client.file.assert_called_once()
