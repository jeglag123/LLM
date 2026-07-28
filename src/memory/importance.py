"""
模块 D1: 重要性打分 — 判断每条记忆的价值等级

两种策略：
  1. 规则打分（零成本）：关键词匹配 + 启发式规则
  2. LLM 打分（高成本但更准）：让 LLM 按 1~10 评分

设计决策：默认启用规则打分，LLM 打分作为可选增强。
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# 默认关键词加分映射
DEFAULT_KEYWORD_BOOSTS = {
    "目标": 3, "偏好": 2, "身份": 3, "重要": 2, "必须": 2,
    "计划": 1, "决定": 1, "承诺": 2, "约定": 2, "截止": 2,
}


class ImportanceScorer:
    """
    重要性打分器

    用法:
        scorer = ImportanceScorer()
        score = scorer.score("我想在2027年考上211大学的研究生")
        print(score)  # 可能返回 8 或 9（含"目标""计划"等关键词）
    """

    def __init__(self, keyword_boosts: Optional[dict] = None, default_score: float = 5.0):
        self.keyword_boosts = keyword_boosts or DEFAULT_KEYWORD_BOOSTS.copy()
        self.default_score = default_score

    def score(self, text: str) -> float:
        """
        规则打分：基于关键词匹配计算重要性分

        Args:
            text: 记忆正文

        Returns:
            重要性分 (1~10)
        """
        base = self.default_score
        boost = 0

        text_lower = text.lower()
        for keyword, points in self.keyword_boosts.items():
            if keyword.lower() in text_lower:
                boost += points
                logger.debug(f"命中关键词 '{keyword}': +{points}")

        raw_score = base + boost
        final_score = max(1.0, min(10.0, raw_score))

        logger.info(f"重要性打分: text='{text[:50]}...' → {final_score} (base={base}, boost={boost})")
        return final_score

    async def llm_score(self, text: str, llm_client=None) -> float:
        """
        LLM 打分（可选增强策略）

        让 LLM 按 1~10 对记忆内容的重要性进行评估。
        成本较高，仅在需要时调用。

        Args:
            text: 记忆正文
            llm_client: LLMClient 实例（如不传则仅返回规则分数）
        """
        if llm_client is None:
            logger.warning("LLM 打分需要传入 LLMClient，回退到规则打分")
            return self.score(text)

        prompt = f"""请对以下用户陈述的重要性进行评分（1~10分）。
评分标准：
- 10分：人生重大目标、核心身份信息、不可替代的偏好
- 7~9分：重要计划、关键约束、强偏好
- 4~6分：一般性信息、日常事务
- 1~3分：琐碎闲聊、临时信息

用户陈述：{text}

请只输出一个数字（1~10的整数），不要输出其他内容。"""

        resp = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0)

        try:
            score = float(resp.text.strip())
            score = max(1.0, min(10.0, score))
            logger.info(f"LLM 重要性打分: {score}")
            return score
        except ValueError:
            logger.warning(f"LLM 返回无法解析: '{resp.text}'，回退到规则打分")
            return self.score(text)
