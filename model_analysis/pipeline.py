"""Build the current Hub roster and publish its two deliverables together."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .io_utils import utc_now

BEIJING = timezone(timedelta(hours=8))


def default_output(now=None):
    """Use a new directory for each run, including repeat runs on the same day."""
    moment = now or datetime.now(BEIJING)
    date = moment.astimezone(BEIJING).date().isoformat()
    root = Path("results")
    output = root / date
    suffix = 2
    while output.exists():
        output = root / f"{date}-{suffix}"
        suffix += 1
    return output


def run_pipeline(output_dir=None, *, cache_dir=None, workers=None, expected_count=4000):
    from .model_list import build_model_list
    from .report import write_report
    from .report_catalog import build_report_catalog
    from .whole_network_counts import run_whole_network_counts

    workers = min(8, os.cpu_count() or 1) if workers is None else workers
    if not 1 <= workers <= 32:
        raise ValueError("并发数必须在 1 到 32 之间。")
    output = Path(output_dir or default_output()).resolve()
    cache = Path(cache_dir or ".cache/model-analysis").resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"输出目录已有内容，请指定新目录：{output}")
    if cache.is_relative_to(output):
        raise ValueError("缓存目录需位于输出目录之外。")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".model-analysis-", dir=output.parent) as temporary:
        work = Path(temporary) / "work"
        work.mkdir()
        print("[1/2] 更新榜单并生成模型清单", flush=True)
        build_model_list(work, expected_count=expected_count, workers=workers, cache_dir=cache)
        catalog = build_report_catalog(work, expected_count=expected_count)
        print("[2/2] 统计同一名单的算子并生成报告", flush=True)
        counts = run_whole_network_counts(
            work, {"expected_count": expected_count, "workers": workers}, cache_dir=cache,
        )
        if catalog["catalog_metadata"]["models_sha256"] != counts["input_models_sha256"]:
            raise ValueError("两份产物使用的模型快照不一致。")

        deliverables = Path(temporary) / "deliverables"
        deliverables.mkdir()
        (work / "model_list.xlsx").replace(deliverables / "model_list.xlsx")
        fields = ("operator", "model_frequency_pct", "confirmed_source_occurrences")
        operators = [{key: row[key] for key in fields} for row in counts["operators"]]
        write_report(deliverables, {**catalog, "operators": operators, "generated_at": utc_now()})
        if output.exists():
            output.rmdir()
        deliverables.rename(output)

    for name in ("model_list.xlsx", "report.html"):
        print(output / name, flush=True)
    return output
