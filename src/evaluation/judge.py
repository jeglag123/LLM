"""
模块 H1: LLM 裁判 — 用 LLM 作为裁判评估检索质量

功能：
  - 对检索结果进行相关性打分（1~5 分）
  - 支持批量评估（多组查询）
  - 输出结构化评估报告

设计原则：
  - LLM 裁判作为快速验证手段，不替代公开基准
  - 评分标准明确写入 prompt，减少随机性
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class JudgeResult:
    """单条裁判结果"""
    query_id: str = ""
    query_text: str = ""
    memory_id: str = ""
    memory_content: str = ""
    relevance_score: float = 0.0       # 1~5 分
    reasoning: str = ""                # 裁判理由


@dataclass
class EvaluationReport:
    """评估报告"""
    total_queries: int = 0
    total_results: int = 0
    avg_relevance: float = 0.0
    results: list[JudgeResult] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "total_queries": self.total_queries,
            "total_results": self.total_results,
            "avg_relevance": round(self.avg_relevance, 4),
            "results": [asdict(r) for r in self.results],
        }


JUDGE_PROMPT_TEMPLATE = """你是一个专业的信息检索质量评估员。请对以下检索结果的相关性进行评分。

## 评分标准
- **5分**：完全相关，记忆内容直接回答了查询问题
- **4分**：高度相关，记忆内容与查询高度匹配，有少量冗余
- **3分**：部分相关，记忆内容与查询有一定关联但不完全匹配
- **2分**：弱相关，记忆内容与查询仅有间接关联
- **1分**：不相关，记忆内容与查询无关

## 查询
{query}

## 检索到的记忆
{memory_content}

## 要求
请以 JSON 格式输出评分结果：
{{"relevance_score": <1-5的整数>, "reasoning": "<简短理由>"}}

只输出 JSON，不要输出其他内容。"""


class LLMJudge:
    """
    LLM 裁判器

    用法:
        judge = LLMJudge(llm_client=llm)
        report = await judge.evaluate_batch(queries, retrieved_results)
        print(f"平均相关性: {report.avg_relevance:.2f}")
    """

    def __init__(self, llm_client=None):
        self.llm = llm_client

    async def judge_single(
        self,
        query: str,
        memory_content: str,
        query_id: str = "",
        memory_id: str = "",
    ) -> JudgeResult:
        """
        对单条检索结果进行裁判

        Args:
            query: 用户查询
            memory_content: 检索到的记忆内容
            query_id: 查询 ID（用于追踪）
            memory_id: 记忆 ID

        Returns:
            JudgeResult 包含分数和理由
        """
        if not self.llm:
            logger.warning("未配置 LLMClient，返回默认分数")
            return JudgeResult(
                query_id=query_id,
                query_text=query,
                memory_id=memory_id,
                memory_content=memory_content,
                relevance_score=3.0,
                reasoning="无 LLM 配置，返回默认分",
            )

        prompt = JUDGE_PROMPT_TEMPLATE.format(
            query=query,
            memory_content=memory_content,
        )

        resp = await self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,  # 低温度保证一致性
        )

        try:
            result = json.loads(resp.text.strip())
            score = float(result.get("relevance_score", 3))
            score = max(1.0, min(5.0, score))
            reasoning = result.get("reasoning", "")
            
            logger.debug(f"裁判完成: query='{query[:30]}...' → {score} 分")
            
            return JudgeResult(
                query_id=query_id or f"q_{hash(query) % 10000}",
                query_text=query,
                memory_id=memory_id or "unknown",
                memory_content=memory_content[:200],
                relevance_score=score,
                reasoning=reasoning,
            )
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(f"解析裁判结果失败: {e}, 原始文本: '{resp.text[:100]}'")
            return JudgeResult(
                query_id=query_id,
                query_text=query,
                memory_id=memory_id,
                memory_content=memory_content,
                relevance_score=3.0,
                reasoning=f"解析失败: {str(e)}",
            )

    async def evaluate_batch(
        self,
        queries: list[dict],
        max_concurrent: int = 5,
    ) -> EvaluationReport:
        """
        批量评估多组查询

        Args:
            queries: 查询列表，每项包含:
                     {"query_id": "...", "query_text": "...", 
                      "memory_id": "...", "memory_content": "..."}
            max_concurrent: 最大并发数

        Returns:
            EvaluationReport 完整报告
        """
        import asyncio
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def _judge_with_limit(q: dict) -> JudgeResult:
            async with semaphore:
                return await self.judge_single(
                    query=q["query_text"],
                    memory_content=q["memory_content"],
                    query_id=q.get("query_id", ""),
                    memory_id=q.get("memory_id", ""),
                )
        
        tasks = [_judge_with_limit(q) for q in queries]
        results = await asyncio.gather(*tasks)
        
        # 统计
        scores = [r.relevance_score for r in results]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        
        report = EvaluationReport(
            total_queries=len(set(q["query_id"] for q in queries)),
            total_results=len(results),
            avg_relevance=avg_score,
            results=list(results),
        )
        
        logger.info(f"批量评估完成: {len(results)} 条结果, 平均分={avg_score:.3f}")
        return report
    
    @staticmethod
    def build_test_queries() -> list[dict]:
        """
        构建内置测试查询集（用于快速验证）

        Returns:
            标准测试查询列表
        """
        return [
            {
                "query_id": "test_001",
                "query_text": "用户的目标院校是什么？",
                "memory_content": "我想在2027年考上211大学的研究生",
                "expected_score": 5.0,
            },
            {
                "query_id": "test_002",
                "query_text": "用户喜欢什么编程语言？",
                "memory_content": "我最近在学习 Python 和 Rust",
                "expected_score": 5.0,
            },
            {
                "query_id": "test_003",
                "query_text": "用户的考研目标？",
                "memory_content": "今天天气不错，适合出去散步",
                "expected_score": 1.0,
            },
            {
                "query_id": "test_004",
                "query_text": "关于学习计划的信息",
                "memory_content": "我每天早上6点起床背单词，晚上复习数学",
                "expected_score": 4.0,
            },
        ]
