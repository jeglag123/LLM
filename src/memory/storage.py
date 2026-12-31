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
import json
from threading import RLock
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
        self._mutation_lock = RLock()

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

    def _location(self, memory_id: str) -> tuple[str, MemoryEntry] | None:
        """Find the physical collection of a memory independently of its logical layer."""
        for name, collection in self.collections.items():
            result = collection.get(ids=[memory_id], include=["metadatas", "documents", "embeddings"])
            if result["ids"]:
                entry = self._result_to_entry(result, 0)
                if entry is not None:
                    return name, entry
        return None

    def _upsert(self, entry: MemoryEntry, destination: str) -> None:
        """Persist the entry in one collection, retaining archive vectors losslessly."""
        metadata = {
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
            "tags_json": json.dumps(entry.tags, ensure_ascii=False),
            "links_json": json.dumps(entry.links, ensure_ascii=False),
            "status": entry.status,
        }
        collection = self.collections[destination]
        embedding = entry.embedding
        if destination == "archived":
            # The archive is read by ID, not vector distance. Keep the original vector
            # in metadata so old collections with different dimensions can share it.
            existing = collection.get(limit=1, include=["embeddings"])
            vectors = existing.get("embeddings")
            dimension = len(vectors[0]) if vectors is not None and len(vectors) else None
            if dimension is None and hasattr(collection, "get_model"):
                dimension = collection.get_model().dimension
            embedding = [1.0] + [0.0] * ((dimension or 1) - 1)
            metadata["archived_embedding"] = json.dumps(entry.embedding)
        collection.upsert(ids=[entry.id], documents=[entry.content],
                          embeddings=[embedding] if embedding else None, metadatas=[metadata])

    def _save_entry(self, entry: MemoryEntry, source: str | None) -> None:
        """Move safely by writing the destination before removing the source."""
        if entry.layer not in {"episodic", "semantic"}:
            raise ValueError("invalid memory layer")
        destination = "archived" if entry.status == "archived" else entry.layer
        self._upsert(entry, destination)
        if source is not None and source != destination:
            try:
                self.collections[source].delete(ids=[entry.id])
            except Exception:
                # The source remains authoritative if the move cannot complete.
                self.collections[destination].delete(ids=[entry.id])
                raise

    def add(self, entry: MemoryEntry) -> str:
        """Insert or replace an entry without leaving a second copy in another layer."""
        with self._mutation_lock:
            located = self._location(entry.id)
            self._save_entry(entry, located[0] if located else None)
            return entry.id

    def get(self, memory_id: str) -> Optional[MemoryEntry]:
        """Return a persisted memory regardless of its status or layer."""
        with self._mutation_lock:
            located = self._location(memory_id)
            return located[1] if located else None

    def update_metadata(self, memory_id: str, **kwargs: object) -> MemoryEntry | None:
        """Update an entry by ID, moving collections only when its destination changes."""
        with self._mutation_lock:
            located = self._location(memory_id)
            if located is None:
                return None
            source, entry = located
            for key, value in kwargs.items():
                if key in MemoryEntry.__dataclass_fields__ and key != "id":
                    setattr(entry, key, value)
            self._save_entry(entry, source)
            return entry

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

    def archive(self, memory_id: str) -> MemoryEntry | None:
        """Archive an entry without changing its saved recall time or logical layer."""
        return self.update_metadata(memory_id, status="archived")

    def get_archived(self) -> list[MemoryEntry]:
        """Return archived entries with their original vectors and logical layers."""
        with self._mutation_lock:
            result = self.collections["archived"].get(include=["metadatas", "documents", "embeddings"])
            return [entry for i in range(len(result["ids"]))
                    if (entry := self._result_to_entry(result, i)) is not None]

    def restore_from_archive(self, memory_id: str) -> MemoryEntry | None:
        """Move an archived ID back to its saved logical layer."""
        with self._mutation_lock:
            located = self._location(memory_id)
            if located is None or located[0] != "archived":
                return None
            return self.update_metadata(memory_id, status="active")

    def delete(self, memory_id: str) -> bool:
        """Physically delete an ID from every collection, including legacy duplicates."""
        with self._mutation_lock:
            if self._location(memory_id) is None:
                return False
            for collection in self.collections.values():
                collection.delete(ids=[memory_id])
            return True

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
                    tags = json.loads(meta['tags_json']) if 'tags_json' in meta else meta.get('tags', '').split('|')
                    if tag in tags:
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

            if "archived_embedding" in meta and meta.get("status") == "archived":
                entry_embedding = json.loads(meta["archived_embedding"])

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
                tags=json.loads(meta["tags_json"]) if "tags_json" in meta else (tags_str.split("|") if tags_str else []),
                links=json.loads(meta.get("links_json", "[]")),
                status=meta.get("status", "active"),
            )
        except (IndexError, KeyError, ValueError, TypeError) as e:
            # 忽略 numpy array 真值判断的警告
            if "ambiguous" in str(e):
                logger.debug(f"解析查询结果时numpy数组处理: {e}")
            else:
                logger.warning(f"解析查询结果失败: {e}")
            return None
