#!/usr/bin/env python
"""
脚本 2: 科研级沙箱评测运行器

用途：
  - 使用本地 BGE-M3 在完全隔离的临时沙箱中运行基准评测与 8 组消融实验
  - 绝不读写正式 data/chroma/、data/memory_graph.json 与 data/call_logs.db
  - 输出结构化 JSON 报告与 ablation_comparison.md 到 output/evaluations/

运行方式：
    python tools/run_evaluation.py --dataset chinese_longmem --ablation
    python tools/run_evaluation.py --dataset locomo_subset --ablation
    python tools/run_evaluation.py --dataset all --ablation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 修复 Windows SSL 证书与离线加载问题
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding.model import EmbeddingModel
from src.evaluation.benchmark import BenchmarkMetrics, BenchmarkRunner

logger = logging.getLogger(__name__)

ALL_DATASETS: tuple[str, ...] = ("chinese_longmem", "locomo_subset", "builtin", "extended")


def _write_combined_ablation_markdown(output_dir: Path) -> Path:
    """将 output/evaluations/ 中所有最新消融套件报告合并写入 ablation_comparison.md。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    sections: list[str] = [
        "# LongMem Agent 五信号混合检索消融实验报告",
        "",
        f"> 生成时间 (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
    ]

    suite_files = sorted(output_dir.glob("ablation_suite_*.json"))
    for suite_file in suite_files:
        try:
            payload = json.loads(suite_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("读取消融套件报告失败 (%s): %s", suite_file.name, exc)
            continue

        dataset_name = str(payload.get("dataset", suite_file.stem))
        raw_ablations = payload.get("ablations", [])
        if not isinstance(raw_ablations, list) or not raw_ablations:
            continue

        metrics_objs = [
            BenchmarkMetrics(
                dataset_name=str(item.get("dataset_name", dataset_name)),
                method_name=str(item.get("method_name", "")),
                recall_at_1=float(item.get("recall_at_1", 0.0)),
                recall_at_5=float(item.get("recall_at_5", 0.0)),
                recall_at_10=float(item.get("recall_at_10", 0.0)),
                mrr=float(item.get("mrr", 0.0)),
                ndcg_at_5=float(item.get("ndcg_at_5", 0.0)),
                ndcg_at_10=float(item.get("ndcg_at_10", 0.0)),
                token_efficiency=float(item.get("token_efficiency", 0.0)),
                avg_latency_ms=float(item.get("avg_latency_ms", 0.0)),
                total_queries=int(item.get("num_queries", item.get("total_queries", 0))),
                timestamp=str(item.get("timestamp", "")),
                category_breakdown=dict(item.get("category_breakdown", {})),
            )
            for item in raw_ablations
        ]
        sections.append(
            BenchmarkRunner.render_ablation_markdown(
                metrics_objs,
                title=f"## 数据集: {dataset_name}",
            )
        )

    md_path = output_dir / "ablation_comparison.md"
    md_path.write_text("\n".join(sections), encoding="utf-8")
    logger.info("已更新汇总消融对比表: %s", md_path)
    return md_path


def run_evaluation(
    dataset: str = "chinese_longmem",
    run_ablation: bool = False,
    embedder: EmbeddingModel | None = None,
) -> dict[str, Any]:
    """
    在隔离沙箱中运行单个或全部数据集评测，并输出可复现 JSON 报告与 Markdown 对比表。

    Args:
        dataset: 数据集名称 ("builtin" | "extended" | "chinese_longmem" | "locomo_subset" | "all")
        run_ablation: 是否运行完整 8 组消融与基线实验
        embedder: 可选复用已加载的嵌入模型实例

    Returns:
        按数据集名称索引的报告字典
    """
    targets = list(ALL_DATASETS) if dataset == "all" else [dataset]
    model = embedder or EmbeddingModel()
    runner = BenchmarkRunner()
    output_dir = runner.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    runner.output_dir = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 64)
    logger.info("[LongMem Agent] 隔离沙箱科研评测运行器 | 目标数据集: %s | ablation=%s", targets, run_ablation)
    logger.info("=" * 64)

    all_reports: dict[str, Any] = {}
    for name in targets:
        logger.info("开始沙箱评测数据集: %s", name)
        if run_ablation:
            ablation_results = runner.run_isolated_ablation(
                embedder=model,
                dataset_name=name,
                include_baselines=True,
                save_reports=False,
            )
            primary = next(
                (m for m in ablation_results if m.method_name == "ablation_full"),
                ablation_results[0],
            )
            primary_dict = primary.to_dict()
            summary = BenchmarkRunner.build_summary(name, primary, ablation_results)
            report = {
                "id": f"ablation_suite_{name}",
                "dataset": name,
                "metrics": primary_dict,
                "ablations": [m.to_dict() for m in ablation_results],
                "category_breakdown": primary_dict.get("category_breakdown", {}),
                "summary": summary,
                "timestamp": primary.timestamp,
            }
            suite_path = output_dir / f"ablation_suite_{name}.json"
            suite_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            runner.export_csv(ablation_results, filename=f"ablation_{name}.csv")
            logger.info("已保存消融报告: %s", suite_path)

            logger.info("---- 消融结果汇总 (%s) ----", name)
            logger.info(
                "%-22s %7s %7s %7s %7s %7s %7s %9s",
                "配置", "R@1", "R@5", "R@10", "MRR", "NDCG@5", "NDCG@10", "Delay(ms)",
            )
            for m in ablation_results:
                logger.info(
                    "%-22s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %9.2f",
                    m.method_name,
                    m.recall_at_1,
                    m.recall_at_5,
                    m.recall_at_10,
                    m.mrr,
                    m.ndcg_at_5,
                    m.ndcg_at_10,
                    m.avg_latency_ms,
                )
            all_reports[name] = report
        else:
            metrics = runner.run_isolated_benchmark(
                embedder=model,
                dataset_name=name,
                method_name="hybrid_full",
                save_report=False,
            )
            metrics_dict = metrics.to_dict()
            summary = BenchmarkRunner.build_summary(name, metrics, [])
            report = {
                "id": f"benchmark_{name}",
                "dataset": name,
                "metrics": metrics_dict,
                "ablations": [],
                "category_breakdown": metrics_dict.get("category_breakdown", {}),
                "summary": summary,
                "timestamp": metrics.timestamp,
            }
            report_path = output_dir / f"benchmark_{name}.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            logger.info(
                "评测完成 [%s]: R@1=%.4f R@5=%.4f R@10=%.4f MRR=%.4f NDCG@5=%.4f NDCG@10=%.4f (%.2fms)",
                name,
                metrics.recall_at_1,
                metrics.recall_at_5,
                metrics.recall_at_10,
                metrics.mrr,
                metrics.ndcg_at_5,
                metrics.ndcg_at_10,
                metrics.avg_latency_ms,
            )
            all_reports[name] = report

    if run_ablation:
        _write_combined_ablation_markdown(output_dir)

    logger.info("全部评测完成，报告目录: %s", output_dir)
    return all_reports


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="LongMem Agent 科研级沙箱评测运行器")
    parser.add_argument(
        "--dataset",
        "-d",
        default="chinese_longmem",
        choices=["builtin", "extended", "chinese_longmem", "locomo_subset", "all"],
        help="评测数据集 (默认: chinese_longmem)",
    )
    parser.add_argument(
        "--ablation",
        "-a",
        action="store_true",
        help="是否运行完整 8 组消融与基线实验",
    )
    args = parser.parse_args(argv)
    run_evaluation(dataset=args.dataset, run_ablation=args.ablation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
