"""
模块 F2: BM25 关键词检索信号

参考：Mem0 (2025) — 混合检索 = 语义 + BM25 + Entity Boost
BM25提供精确关键词匹配能力，弥补纯语义检索对专有名词/术语的不足

实现：轻量级 BM25，无需额外依赖
"""

from __future__ import annotations

import math
import logging
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)


class BM25Scorer:
    """
    BM25 关键词检索评分器

    用法:
        scorer = BM25Scorer()
        scorer.add_document("mem_001", "我想考上211大学的研究生")
        scorer.add_document("mem_002", "今天天气不错")

        scores = scorer.score("211大学 考研")
        # {"mem_001": 1.23, "mem_002": 0.0}
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Args:
            k1: 词频饱和参数（默认1.5，控制词频增长收益递减）
            b: 文档长度归一化参数（默认0.75，0=忽略长度，1=完全归一化）
        """
        self.k1 = k1
        self.b = b

        # 文档存储
        self.docs: dict[str, list[str]] = {}  # doc_id -> token列表
        self.doc_lengths: dict[str, int] = {}  # doc_id -> token数
        self.avg_dl: float = 0.0              # 平均文档长度

        # 倒排索引
        self.df: dict[str, int] = Counter()   # term -> 出现的文档数
        self.tf: dict[str, dict[str, int]] = {}  # term -> {doc_id: 词频}

        self.N: int = 0  # 文档总数

    def _tokenize(self, text: str) -> list[str]:
        """简单中文分词：按字符+空格切分，过滤停用词"""
        # 中文按字切分，英文按空格切分
        tokens = []
        for char in text:
            if '一' <= char <= '鿿':  # 中文字符
                tokens.append(char)
            elif char.isalnum():  # 英文/数字
                tokens.append(char.lower())

        # 简单停用词过滤
        stopwords = {'的', '了', '是', '在', '我', '你', '他', '她', '它',
                     '们', '这', '那', '有', '没', '不', '也', '都', '就',
                     '要', '会', '能', '说', '对', '为', '与', '到', '从'}
        tokens = [t for t in tokens if t not in stopwords]

        return tokens

    def add_document(self, doc_id: str, content: str):
        """添加文档到BM25索引"""
        tokens = self._tokenize(content)
        self.docs[doc_id] = tokens
        self.doc_lengths[doc_id] = len(tokens)
        self.N += 1

        # 更新词频和文档频率
        term_counts = Counter(tokens)
        for term, count in term_counts.items():
            self.df[term] = self.df.get(term, 0) + 1
            if term not in self.tf:
                self.tf[term] = {}
            self.tf[term][doc_id] = count

        # 更新平均文档长度
        total_length = sum(self.doc_lengths.values())
        self.avg_dl = total_length / self.N if self.N > 0 else 0

    def remove_document(self, doc_id: str):
        """从BM25索引中移除文档"""
        if doc_id not in self.docs:
            return

        tokens = self.docs[doc_id]
        term_counts = Counter(tokens)

        for term, count in term_counts.items():
            self.df[term] = self.df.get(term, 0) - 1
            if self.df[term] <= 0:
                del self.df[term]
            if term in self.tf and doc_id in self.tf[term]:
                del self.tf[term][doc_id]
                if not self.tf[term]:
                    del self.tf[term]

        del self.docs[doc_id]
        del self.doc_lengths[doc_id]
        self.N -= 1

        if self.N > 0:
            total_length = sum(self.doc_lengths.values())
            self.avg_dl = total_length / self.N
        else:
            self.avg_dl = 0

    def score(self, query: str, top_k: int = 50) -> dict[str, float]:
        """
        计算BM25分数

        Args:
            query: 查询文本
            top_k: 返回前K个结果

        Returns:
            {doc_id: bm25_score} 按分数降序排列
        """
        if self.N == 0 or self.avg_dl == 0:
            return {}

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return {}

        scores: dict[str, float] = {}

        for term in query_tokens:
            if term not in self.df or term not in self.tf:
                continue

            # IDF = ln((N - df + 0.5) / (df + 0.5) + 1)
            df_val = self.df[term]
            idf = math.log((self.N - df_val + 0.5) / (df_val + 0.5) + 1)

            for doc_id, tf_val in self.tf[term].items():
                dl = self.doc_lengths.get(doc_id, 0)

                # BM25公式: IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))
                numerator = tf_val * (self.k1 + 1)
                denominator = tf_val + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                tf_component = numerator / denominator

                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += idf * tf_component

        # 归一化到 [0, 1]（sigmoid归一化，参考Mem0）
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}

        # 按分数排序，取top_k
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores[:top_k])

    def get_stats(self) -> dict:
        """获取BM25索引统计"""
        return {
            "num_documents": self.N,
            "vocab_size": len(self.df),
            "avg_doc_length": round(self.avg_dl, 1),
        }
