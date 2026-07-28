"""
模块 C: 分层存储引擎 — 三层记忆存储（工作记忆 / 情景记忆 / 语义记忆）

认知科学依据：Tulving (1972) 记忆分类理论
  - 工作记忆 → Baddeley 工作记忆模型（短期、容量有限）
  - 情景记忆 → Episodic Memory（带时间戳的事件）
  - 语义记忆 → Semantic Memory（蒸馏出的事实与偏好）

存储选型：
  - ChromaDB：向量+元数据持久化，零部署
  - SQLite：调用日志
  - NetworkX：记忆图谱（见 graph.py）
"""

from __future__ import annotations

import uuid
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import chromadb
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """记忆条目数据结构（17 个字段）"""
    id: str = ""
    content: str = ""
    layer: str = "episodic"          # "episodic" | "semantic"
    timestamp: str = ""
    last_recalled: str = ""
    importance: float = 5.0           # 1~10
    recall_count: int = 0
    stability: float = 1.0            # S 值（记忆稳定性）
    retrievability: float = 1.0       # R 值（可提取度）
    embedding: list[float] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)  # [{target_id, relation_type}]
    status: str = "active"            # "active" | "archived" | "distilled"

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())[:12]
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if not self.last_recalled:
            self.last_recalled = self.timestamp

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryEntry":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class MemoryStore:
    """
    三层记忆存储引擎

    用法:
        store = MemoryStore(persist_dir="data/chroma")
        entry = MemoryEntry(content="我在准备2027考研", importance=8)
        store.add(entry)
        results = store.search(query_vec, n_results=5)
    """

    def __init__(self, persist_dir: str = ""):
        # 解析持久化目录路径
        from pathlib import Path as _Path
        if not persist_dir:
            project_root = _Path(__file__).parent.parent.parent  # src/memory/ → 项目根
            persist_dir = str(project_root / "data" / "chroma")
        elif not _Path(persist_dir).is_absolute():
            project_root = _Path(__file__).parent.parent.parent
            persist_dir = str(project_root / persist_dir)

        os.makedirs(persist_dir, exist_ok=True)
        self.persist_dir = persist_dir

        # ChromaDB 客户端
        self.client = chromadb.PersistentClient(path=persist_dir)

        # 集合定义
        self.collections = {}
        collection_names = [
            "episodic",      # 情景记忆
            "semantic",      # 语义记忆
            "archived",      # 归档区
        ]
        for name in collection_names:
            self.collections[name] = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

    def add(self, entry: MemoryEntry) -> str:
        """
        添加一条记忆到对应层级集合

        Returns:
            记忆 ID
        """
        coll_name = entry.layer if entry.layer in self.collections else "episodic"
        coll = self.collections[coll_name]

        doc_data = {
            "id": entry.id,
            "content": entry.content,
            "layer": entry.layer,
            "timestamp": entry.timestamp,
            "last_recalled": entry.last_recalled,
            "importance": str(entry.importance),
            "recall_count": str(entry.recall_count),
            "stability": str(entry.stability),
            "retrievability": str(entry.retrievability),
            "keywords": "|".join(entry.keywords),
            "tags": "|".join(entry.tags),
            "status": entry.status,
        }

        embedding = entry.embedding if entry.embedding else None

        coll.upsert(
            ids=[entry.id],
            documents=[entry.content],
            embeddings=[embedding] if embedding else None,
            metadatas=[doc_data],
        )

        logger.debug(f"记忆已添加: id={entry.id}, layer={coll_name}")
        return entry.id

    def get(self, memory_id: str) -> Optional[MemoryEntry]:
        """根据 ID 获取记忆条目"""
        for coll in self.collections.values():
            try:
                result = coll.get(ids=[memory_id], include=["metadatas", "documents", "embeddings"])
                if result["ids"]:
                    return self._result_to_entry(result, 0, is_query=False)
            except Exception as e:
                logger.debug(f"get 查询失败 ({coll.name}): {e}")
                continue
        return None

    def update_metadata(self, memory_id: str, **kwargs):
        """更新元数据（不重建整个对象）"""
        entry = self.get(memory_id)
        if not entry:
            logger.warning(f"未找到记忆: {memory_id}")
            return

        for key, value in kwargs.items():
            if hasattr(entry, key):
                setattr(entry, key, value)

        # 重新 upsert
        coll_name = entry.layer if entry.layer in self.collections else "episodic"
        coll = self.collections[coll_name]
        doc_data = {
            "id": entry.id,
            "content": entry.content,
            "layer": entry.layer,
            "timestamp": entry.timestamp,
            "last_recalled": entry.last_recalled,
            "importance": str(entry.importance),
            "recall_count": str(entry.recall_count),
            "stability": str(entry.stability),
            "retrievability": str(entry.retrievability),
            "keywords": "|".join(entry.keywords),
            "tags": "|".join(entry.tags),
            "status": entry.status,
        }
        coll.upsert(
            ids=[entry.id],
            documents=[entry.content],
            embeddings=[entry.embedding] if entry.embedding else None,
            metadatas=[doc_data],
        )
        logger.debug(f"元数据已更新: id={memory_id}, fields={list(kwargs.keys())}")

    def search(
        self,
        query_embedding: Optional[list] = None,
        query_text: Optional[str] = None,
        n_results: int = 10,
        layer: Optional[str] = None,
        where_filter: Optional[dict] = None,
    ) -> list[MemoryEntry]:
        """
        向量搜索或文本搜索记忆

        Args:
            query_embedding: 查询向量
            query_text: 查询文本（无向量时使用）
            n_results: 返回数量
            layer: 限定层级 ("episodic" | "semantic")
            where_filter: ChromaDB 元数据过滤条件
        """
        results = []

        # 确定搜索范围
        if layer and layer in self.collections:
            search_collections = [self.collections[layer]]
        else:
            search_collections = [self.collections["episodic"], self.collections["semantic"]]

        for coll in search_collections:
            try:
                if query_embedding:
                    result = coll.query(
                        query_embeddings=[query_embedding],
                        n_results=n_results,
                        where=where_filter,
                        include=["metadatas", "embeddings", "documents", "distances"],
                    )
                elif query_text:
                    result = coll.query(
                        query_texts=[query_text],
                        n_results=n_results,
                        where=where_filter,
                        include=["metadatas", "embeddings", "documents", "distances"],
                    )
                else:
                    continue

                # query() 返回二维列表，取第一个查询的结果
                ids = result["ids"][0] if result["ids"] else []
                for i in range(len(ids)):
                    entry = self._result_to_entry(result, i, is_query=True)
                    if entry:
                        results.append(entry)

            except Exception as e:
                logger.warning(f"搜索失败 ({coll.name}): {e}")

        return results

    def archive(self, memory_id: str):
        """归档记忆（不删除！移入 archived 集合）"""
        entry = self.get(memory_id)
        if not entry:
            return

        source_coll = self.collections.get(entry.layer, self.collections["episodic"])
        archive_coll = self.collections["archived"]

        # 从原集合删除
        try:
            source_coll.delete(ids=[memory_id])
        except Exception:
            pass

        # 更新状态并写入归档集合
        entry.status = "archived"
        entry.last_recalled = datetime.now(timezone.utc).isoformat()

        doc_data = {
            "id": entry.id,
            "content": entry.content,
            "layer": entry.layer,
            "timestamp": entry.timestamp,
            "last_recalled": entry.last_recalled,
            "importance": str(entry.importance),
            "recall_count": str(entry.recall_count),
            "stability": str(entry.stability),
            "retrievability": str(entry.retrievability),
            "keywords": "|".join(entry.keywords),
            "tags": "|".join(entry.tags),
            "status": "archived",
        }
        archive_coll.upsert(
            ids=[entry.id],
            documents=[entry.content],
            embeddings=[entry.embedding] if entry.embedding else None,
            metadatas=[doc_data],
        )
        logger.info(f"记忆已归档: id={memory_id}")

    def delete(self, memory_id: str):
        """物理删除（慎用！）"""
        for coll in self.collections.values():
            try:
                coll.delete(ids=[memory_id])
            except Exception:
                pass
        logger.warning(f"记忆已物理删除: id={memory_id}")

    def count_by_layer(self) -> dict[str, int]:
        """统计各层级记忆数量"""
        counts = {}
        for name, coll in self.collections.items():
            counts[name] = coll.count()
        return counts

    def get_all_active(self, layer: Optional[str] = None) -> list[MemoryEntry]:
        """获取所有活跃记忆（使用 ChromaDB get() 而非 query()）

        Args:
            layer: 筛选层级 ("episodic" | "semantic")，None=全部

        Returns:
            活跃记忆列表
        """
        where = {"status": "active"}

        # 确定搜索范围
        if layer and layer in self.collections:
            search_collections = [self.collections[layer]]
        else:
            search_collections = [self.collections["episodic"], self.collections["semantic"]]

        results = []
        for coll in search_collections:
            try:
                result = coll.get(
                    where=where,
                    include=["metadatas", "embeddings", "documents"],
                )
                ids = result.get("ids", [])
                for i in range(len(ids)):
                    entry = self._result_to_entry(result, i, is_query=False)
                    if entry:
                        results.append(entry)
            except Exception as e:
                logger.warning(f"获取活跃记忆失败 ({coll.name}): {e}")

        return results

    def search_by_keywords(self, query_text: str, layer=None, n_results: int = 50) -> list:
        """基于关键词的全文搜索"""
        return self.search(query_text=query_text, n_results=n_results, layer=layer)

    def get_all_tags(self) -> dict:
        """获取所有标签及其出现次数"""
        tag_counts = {}
        for name in ["episodic", "semantic"]:
            coll = self.collections[name]
            try:
                result = coll.get(include=["metadatas"])
                for meta in result.get("metadatas", []):
                    tags_str = meta.get("tags", "")
                    if tags_str:
                        for tag in tags_str.split("|"):
                            tag = tag.strip()
                            if tag:
                                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            except Exception:
                continue
        return dict(sorted(tag_counts.items(), key=lambda x: x[1], reverse=True))


    def delete_by_tag(self, tag: str) -> int:
        """删除所有包含指定标签的记忆"""
        count = 0
        for name, coll in self.collections.items():
            try:
                result = coll.get()
                ids_to_delete = []
                for i, mid in enumerate(result.get('ids', [])):
                    meta = result['metadatas'][i] if i < len(result.get('metadatas', [])) else {}
                    tags_str = meta.get('tags', '')
                    if tag in tags_str.split('|'):
                        ids_to_delete.append(mid)
                if ids_to_delete:
                    coll.delete(ids=ids_to_delete)
                    count += len(ids_to_delete)
            except Exception:
                continue
        if count:
            logger.info(f'已删除 {count} 条标签为 {tag} 的记忆')
        return count

    def export_to_json(self, filepath: str, layer=None) -> int:
        """导出记忆为 JSON 文件"""
        entries = self.get_all_active(layer=layer)
        data = [e.to_dict() for e in entries]
        import json
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已导出 {len(entries)} 条记忆到 {filepath}")
        return len(entries)

    def import_from_json(self, filepath: str) -> int:
        """从 JSON 文件导入记忆"""
        import json
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for item in data:
            try:
                entry = MemoryEntry.from_dict(item)
                import uuid
                entry.id = str(uuid.uuid4())[:12]
                entry.status = "active"
                self.add(entry)
                count += 1
            except Exception as e:
                logger.warning(f"导入记忆失败: {e}")
        logger.info(f"已导入 {count}/{len(data)} 条记忆从 {filepath}")
        return count

    def _result_to_entry(self, result: dict, idx: int, is_query: bool = False) -> Optional[MemoryEntry]:
        """将 ChromaDB 查询结果转为 MemoryEntry

        Args:
            result: ChromaDB 返回的原始结果
            idx: 索引位置
            is_query: 是否来自 query() 调用（query 返回二维列表，get 返回一维列表）
        """
        try:
            # query() 返回二维列表 [[...]]，get() 返回一维列表 [...]
            ids = result["ids"][0] if is_query else result["ids"]
            metas = result["metadatas"][0] if is_query else result["metadatas"]
            docs = result["documents"][0] if is_query else result["documents"]
            embeddings = None
            raw_embeddings = result.get("embeddings")
            if raw_embeddings is not None:
                embeddings = raw_embeddings[0] if is_query else raw_embeddings

            meta = metas[idx]
            keywords_str = meta.get("keywords", "")
            tags_str = meta.get("tags", "")

            entry_embedding = []
            if embeddings is not None:
                emb = embeddings[idx]
                if emb is not None:
                    # 处理 numpy array 或 list
                    entry_embedding = emb.tolist() if hasattr(emb, 'tolist') else list(emb)

            return MemoryEntry(
                id=ids[idx],
                content=docs[idx],
                layer=meta.get("layer", "episodic"),
                timestamp=meta.get("timestamp", ""),
                last_recalled=meta.get("last_recalled", ""),
                importance=float(meta.get("importance", "5")),
                recall_count=int(meta.get("recall_count", "0")),
                stability=float(meta.get("stability", "1.0")),
                retrievability=float(meta.get("retrievability", "1.0")),
                embedding=entry_embedding,
                keywords=keywords_str.split("|") if keywords_str else [],
                tags=tags_str.split("|") if tags_str else [],
                links=[],  # 链接信息单独管理
                status=meta.get("status", "active"),
            )
        except (IndexError, KeyError, ValueError, TypeError) as e:
            # 忽略 numpy array 真值判断的警告
            if "ambiguous" in str(e):
                logger.debug(f"解析查询结果时numpy数组处理: {e}")
            else:
                logger.warning(f"解析查询结果失败: {e}")
            return None
