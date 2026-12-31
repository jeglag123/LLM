"""
模块 F2: BM25 关键词检索信号

参考：Mem0 (2025) — 混合检索 = 语义 + BM25 + Entity Boost
BM25提供精确关键词匹配能力，弥补纯语义检索对专有名词/术语的不足

实现：轻量级 BM25，无需额外依赖
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..memory.storage import MemoryEntry

_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
_TERMS = re.compile(rf"(?P<han>{_HAN}+)|[a-z0-9]+(?:[._+-][a-z0-9]+)*")
_HAN_STOPWORDS = frozenset("的了是在我你他她它们这那有没不也都就要会能说对为与到从")


class BM25Scorer:
    """
    BM25 关键词检索评分器

    用法:
        scorer = BM25Scorer()
        scorer.add_document("mem_001", "我想考上211大学的研究生")
        scorer.add_document("mem_002", "今天天气不错")

        scores = scorer.score("211大学 考研")
        # {"mem_001": <calibrated score>}
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, saturation_ratio: float = 0.5) -> None:
        """
        Args:
            k1: 词频饱和参数（默认1.5，控制词频增长收益递减）
            b: 文档长度归一化参数（默认0.75，0=忽略长度，1=完全归一化）
            saturation_ratio: 查询参考分的饱和系数，必须为有限正数
        """
        if not math.isfinite(saturation_ratio) or saturation_ratio <= 0:
            raise ValueError("saturation_ratio must be finite and positive")
        self.k1 = k1
        self.b = b
        self.saturation_ratio = saturation_ratio

        # 文档存储
        self.docs: dict[str, list[str]] = {}  # doc_id -> token列表
        self._contents: dict[str, str] = {}
        self.doc_lengths: dict[str, int] = {}  # doc_id -> token数
        self.avg_dl: float = 0.0              # 平均文档长度
        self._total_dl = 0

        # 倒排索引
        self.df: dict[str, int] = Counter()   # term -> 出现的文档数
        self.tf: dict[str, dict[str, int]] = {}  # term -> {doc_id: 词频}

        self.N: int = 0  # 文档总数

    def _tokenize(self, text: str) -> list[str]:
        """Keep alphanumeric terms, Han unigrams and adjacent Han bigrams."""
        tokens = []
        for match in _TERMS.finditer(text.lower()):
            term = match.group()
            if match.group("han"):
                tokens.extend(char for char in term if char not in _HAN_STOPWORDS)
                tokens.extend(term[i:i + 2] for i in range(len(term) - 1))
            else:
                tokens.append(term)
        return tokens

    def add_document(self, doc_id: str, content: str) -> None:
        """添加文档到BM25索引"""
        tokens = self._tokenize(content)
        self.remove_document(doc_id)
        self.docs[doc_id] = tokens
        self._contents[doc_id] = content
        self.doc_lengths[doc_id] = len(tokens)
        self.N += 1
        self._total_dl += len(tokens)

        # 更新词频和文档频率
        term_counts = Counter(tokens)
        for term, count in term_counts.items():
            self.df[term] = self.df.get(term, 0) + 1
            if term not in self.tf:
                self.tf[term] = {}
            self.tf[term][doc_id] = count

        # 更新平均文档长度
        self.avg_dl = self._total_dl / self.N

    def remove_document(self, doc_id: str) -> None:
        """从BM25索引中移除文档"""
        if doc_id not in self.docs:
            return

        tokens = self.docs[doc_id]
        for term in set(tokens):
            self.df[term] = self.df.get(term, 0) - 1
            if self.df[term] <= 0:
                del self.df[term]
            if term in self.tf and doc_id in self.tf[term]:
                del self.tf[term][doc_id]
                if not self.tf[term]:
                    del self.tf[term]

        del self.docs[doc_id]
        del self._contents[doc_id]
        self._total_dl -= self.doc_lengths.pop(doc_id)
        self.N -= 1
        self.avg_dl = self._total_dl / self.N if self.N else 0.0

    def rebuild_from_entries(self, entries: Iterable[MemoryEntry]) -> None:
        """Replace the index with the supplied memory entries."""
        self.docs.clear()
        self._contents.clear()
        self.doc_lengths.clear()
        self.df.clear()
        self.tf.clear()
        self.N = self._total_dl = 0
        self.avg_dl = 0.0
        for entry in entries:
            self.add_document(entry.id, entry.content)

    def sync_from_entries(self, entries: Iterable[MemoryEntry]) -> None:
        """Reconcile the index with the active snapshot, retokenizing changed entries only."""
        current: dict[str, str] = {}
        for entry in entries:
            if entry.status == "active":
                current.setdefault(entry.id, entry.content)
        for doc_id in self._contents.keys() - current.keys():
            self.remove_document(doc_id)
        for doc_id, content in current.items():
            if self._contents.get(doc_id) != content:
                self.add_document(doc_id, content)

    def score(self, query: str, top_k: int | None = 50) -> dict[str, float]:
        """
        计算BM25分数

        Args:
            query: 查询文本
            top_k: 返回前 K 个结果，None 返回所有命中

        Returns:
            按分数降序排列的匹配，以查询词的 IDF 总和作为参考分
        """
        if self.N == 0 or self.avg_dl == 0:
            return {}

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return {}

        scores: dict[str, float] = {}
        query_reference = 0.0

        for term in query_tokens:
            # IDF = ln((N - df + 0.5) / (df + 0.5) + 1)
            df_val = self.df.get(term, 0)
            idf = math.log1p((self.N - df_val + 0.5) / (df_val + 0.5))
            query_reference += idf

            for doc_id, tf_val in self.tf.get(term, {}).items():
                dl = self.doc_lengths.get(doc_id, 0)

                # BM25公式: IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))
                numerator = tf_val * (self.k1 + 1)
                denominator = tf_val + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                tf_component = numerator / denominator

                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += idf * tf_component

        if query_reference <= 0:
            return {}
        calibrated = {
            doc_id: self._saturate(raw / query_reference)
            for doc_id, raw in scores.items()
        }

        # 极端饱和系数可能让不同分数在浮点精度内相等，仍保留原始 BM25 顺序。
        ordered = sorted(calibrated, key=lambda doc_id: (-calibrated[doc_id], -scores[doc_id], doc_id))
        return {doc_id: calibrated[doc_id] for doc_id in ordered[:top_k]}

    def _saturate(self, relative_score: float) -> float:
        """Map positive matches into the open unit interval without overflow."""
        if relative_score >= self.saturation_ratio:
            score = 1.0 / (1.0 + self.saturation_ratio / relative_score)
        else:
            ratio = relative_score / self.saturation_ratio
            score = ratio / (1.0 + ratio)
        return min(score, math.nextafter(1.0, 0.0))

    def get_stats(self) -> dict:
        """获取BM25索引统计"""
        return {
            "num_documents": self.N,
            "vocab_size": len(self.df),
            "avg_doc_length": round(self.avg_dl, 1),
        }
