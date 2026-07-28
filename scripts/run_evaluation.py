#!/usr/bin/env python
"""
脚本 2: 评测运行器

用途：
  - 一键运行完整基准评测流程
  - 自动执行消融实验并生成对比报告
  - 结果保存到 outputs/evaluations/

运行方式：
    python scripts/run_evaluation.py [--dataset locomo] [--ablation]
"""

import sys
import os
import argparse
from pathlib import Path

# 修复 Windows SSL 证书问题
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_evaluation(dataset: str = "builtin", run_ablation: bool = False):
    """
    运行评测流程
    
    Args:
        dataset: 数据集名称
        run_ablation: 是否同时运行消融实验
    """
    print("=" * 60)
    print("📊 Agent Memory System — 评测运行器")
    print("=" * 60)
    
    # 初始化组件
    print("\n[1/4] 初始化系统组件...")
    from src.agent.conversation import ConversationAgent
    agent = ConversationAgent()
    
    store = agent._get_store()
    retriever = agent._get_retriever()
    
    stats = agent.get_memory_stats()
    print(f"   情景记忆: {stats['store_counts'].get('episodic', 0)} 条")
    print(f"   语义记忆: {stats['store_counts'].get('semantic', 0)} 条")
    print(f"   图谱节点: {stats['graph_stats'].get('node_count', 0)} 个")
    
    # 如果记忆为空，提示用户先对话产生记忆
    if stats['store_counts'].get('episodic', 0) < 3:
        print("\n[注] 记忆库较空，建议先通过 Demo 对话产生记忆后再评测")
        print("    继续使用内置测试集评测...")
    
    # 运行基准评测
    print(f"\n[2/4] 运行基准评测 (数据集: {dataset})...")
    from src.evaluation.benchmark import BenchmarkRunner
    runner = BenchmarkRunner()
    
    metrics = runner.run_benchmark(
        retriever=retriever,
        dataset_name=dataset,
        method_name="hybrid_full",
    )
    
    print(f"\n--- 评测结果 ---")
    print(f"  Recall@1:     {metrics.recall_at_1:.4f}")
    print(f"  Recall@5:     {metrics.recall_at_5:.4f}")
    print(f"  Recall@10:    {metrics.recall_at_10:.4f}")
    print(f"  MRR:          {metrics.mrr:.4f}")
    print(f"  NDCG@5:       {metrics.ndcg_at_5:.4f}")
    print(f"  NDCG@10:      {metrics.ndcg_at_10:.4f}")
    print(f"  Token 效率:   {metrics.token_efficiency:.2f} token/回忆")
    print(f"  平均延迟:     {metrics.avg_latency_ms:.1f}ms")
    print(f"  总查询数:     {metrics.total_queries}")
    
    # 可选：运行消融实验
    if run_ablation:
        print(f"\n[3/4] 运行消融实验...")
        ablation_results = runner.run_ablation_study(
            retriever=retriever,
            dataset_name=dataset,
        )
        
        print(f"\n--- 消融对比 ---")
        print(f"{'配置':<20} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'MRR':>8}")
        print("-" * 56)
        for m in ablation_results:
            name = m.method_name.replace("ablation_", "")
            print(f"{name:<20} {m.recall_at_1:>8.4f} {m.recall_at_5:>8.4f} "
                  f"{m.recall_at_10:>8.4f} {m.mrr:>8.4f}")
    
    # 导出 CSV
    print(f"\n[4/4] 导出结果...")
    output_dir = Path("outputs/evaluations")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"   结果已保存到: {output_dir}/")
    
    print("\n" + "=" * 60)
    print("✅ 评测完成！")
    print("=" * 60)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Agent Memory System 评测运行器")
    parser.add_argument(
        "--dataset", "-d",
        default="builtin",
        choices=["builtin", "locomo", "longmemeval_s", "custom"],
        help="评测数据集 (默认: builtin)",
    )
    parser.add_argument(
        "--ablation", "-a",
        action="store_true",
        help="是否运行消融实验",
    )
    args = parser.parse_args()
    
    run_evaluation(dataset=args.dataset, run_ablation=args.ablation)


if __name__ == "__main__":
    main()
