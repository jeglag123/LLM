"""
模块 B: BGE-M3 向量化模型 — 本地免费推理

特点：
  - MIT 许可证，完全开源免费
  - 支持 100+ 语言，中文能力极强
  - 输出 1024 维向量
  - CPU 推理即可，无需 GPU
  - MD5 缓存避免重复计算
  - HuggingFace → ModelScope 自动 fallback
"""

from __future__ import annotations

import hashlib
import logging
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)

# 延迟加载标记
_model_instance = None


class EmbeddingModel:
    """
    BGE-M3 向量化模型封装

    用法:
        embedder = EmbeddingModel()
        vecs = embedder.encode(["Hello world", "你好世界"])
        print(vecs.shape)  # (2, 1024)
    """

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self._model = None          # 延迟加载
        self._cache: dict[str, np.ndarray] = {}  # MD5 → vector
        self._cache_order: list[str] = []  # 访问顺序
        self._cache_max_size = 10000  # LRU 上限

    @property
    def model(self):
        """延迟加载模型实例"""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        """加载 BGE-M3 模型，自动 fallback 到镜像源"""
        from sentence_transformers import SentenceTransformer
        import os

        # 修复 Windows SSL 证书问题
        os.environ.setdefault("CURL_CA_BUNDLE", "")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 优先使用本地缓存

        # 尝试0: 优先加载本地缓存（模型已预先下载）
        try:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            logger.info(f"正在从本地缓存加载模型: {self.model_name}")
            model = SentenceTransformer(self.model_name)
            logger.info("模型加载成功（本地缓存）")
            return model
        except Exception as e:
            logger.warning(f"本地缓存加载失败 ({e})，尝试在线下载...")

        # 尝试1: 使用 HF-Mirror 镜像（国内最稳定）
        try:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            logger.info(f"正在从 HF-Mirror 加载模型: {self.model_name}")
            model = SentenceTransformer(self.model_name)
            logger.info("模型加载成功（HF-Mirror）")
            return model
        except Exception as e:
            logger.warning(f"HF-Mirror 加载失败 ({e})，尝试直连 HuggingFace...")

        # 尝试2: 直连 HuggingFace
        try:
            if "HF_ENDPOINT" in os.environ:
                del os.environ["HF_ENDPOINT"]
            logger.info(f"正在从 HuggingFace 加载模型: {self.model_name}")
            model = SentenceTransformer(self.model_name)
            logger.info("模型加载成功（HuggingFace）")
            return model
        except Exception as e:
            logger.warning(f"HuggingFace 加载失败 ({e})")

        # 尝试3: ModelScope 镜像
        try:
            ms_name = f"Xorbits/{self.model_name.split('/')[-1]}"
            logger.info(f"正在从 ModelScope 加载模型: {ms_name}")
            model = SentenceTransformer(ms_name)
            logger.info("模型加载成功（ModelScope）")
            return model
        except Exception as e:
            logger.error(f"所有镜像源均加载失败: {e}")
            raise RuntimeError(f"无法加载嵌入模型 {self.model_name}，请检查网络连接")

    def encode(
        self,
        texts: Union[str, list[str]],
        normalize: bool = True,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        文本编码为向量

        Args:
            texts: 单个字符串或字符串列表
            normalize: 是否 L2 归一化（用于余弦相似度）
            batch_size: 批处理大小

        Returns:
            numpy 数组，形状 (n, 1024)
        """
        # 统一转为列表输入
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False

        results = []
        cache_hits = 0
        misses = []

        for i, text in enumerate(texts):
            key = hashlib.md5(text.encode("utf-8")).hexdigest()
            if key in self._cache:
                results.append((i, self._cache[key]))
                cache_hits += 1
                if key in self._cache_order:
                    self._cache_order.remove(key)
                self._cache_order.append(key)
            else:
                misses.append((i, text, key))

        # 批量编码未命中的文本
        if misses:
            miss_texts = [t for _, t, _ in misses]
            vectors = self.model.encode(
                miss_texts,
                normalize_embeddings=normalize,
                batch_size=batch_size,
                show_progress_bar=False,
            )

            for idx, (orig_idx, text, key) in enumerate(misses):
                vec = vectors[idx]
                if len(self._cache) >= self._cache_max_size:
                    oldest_key = self._cache_order.pop(0)
                    del self._cache[oldest_key]
                self._cache[key] = vec
                self._cache_order.append(key)
                results.append((orig_idx, vec))

        # 按原始顺序排列
        results.sort(key=lambda x: x[0])
        final_vectors = np.array([r[1] for r in results])

        if cache_hits > 0:
            logger.debug(f"编码完成: {len(texts)}条文本, 缓存命中{cache_hits}, 实际计算{len(misses)}")

        if single_input:
            return final_vectors[0]
        return final_vectors

    def similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """计算两个向量的余弦相似度"""
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        self._cache_order.clear()
        logger.info("向量缓存已清空")

    @property
    def dimension(self) -> int:
        """返回向量维度"""
        return 1024  # BGE-M3 固定 1024 维

    @property
    def cache_stats(self) -> dict:
        """缓存统计"""
        return {
            "size": len(self._cache),
            "max_size": self._cache_max_size,
        }
