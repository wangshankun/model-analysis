import argparse

from .collector import CandidateCollectionError
from .pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="更新 Hugging Face 热点模型清单和算子报告")
    parser.add_argument("--output", help="结果目录，默认为 results/当天日期")
    parser.add_argument("--cache", help="HTTP 缓存目录，默认为 .cache/model-analysis")
    parser.add_argument("--workers", type=int, help="采集和解析并发数（1–32）")
    args = parser.parse_args()
    try:
        run_pipeline(args.output, cache_dir=args.cache, workers=args.workers)
    except (CandidateCollectionError, ValueError, OSError) as error:
        parser.exit(2, f"生成失败：{error}\n")


if __name__ == "__main__":
    main()
