#!/usr/bin/env python3
"""
从 snap-research/locomo 官方公开仓库 (data/locomo10.json) 构建可复现的
结构化检索评测子集，输出格式完全兼容 src/evaluation/benchmark.py 的
_load_structured_json_dataset()。

重要说明（与官方评估脚本 snap-research/locomo/task_eval/evaluation.py 一致）：
  - category 1: multi_hop（多跳/多证据综合问答）
  - category 2: temporal（时间推理问答）
  - category 3: open_domain（开放域常识/推断问答）
  - category 4: single_hop（单跳事实问答）
  - category 5: adversarial（不可回答对抗样本，检索召回评测中剔除）

反泄露设计：
  - 所有记忆条目的 importance / recall_count / stability 保持统一默认值，
    不向记忆元数据注入任何 QA 标签信号；
  - 图谱边仅按真实同会话相邻轮次顺序构建（related, weight=0.70），
    不依据 QA evidence 列表人工连边，避免数据泄露。
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

OFFICIAL_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)
SOURCE_REPO = "https://github.com/snap-research/locomo"
PAPER_TITLE = "Evaluating Very Long-Term Conversational Memory of LLM Agents (ACL 2024)"

CATEGORY_MAP: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
}

_DATE_PATTERN = re.compile(
    r"^(?P<time>\d{1,2}:\d{2}\s*[ap]m)\s+on\s+(?P<date>\d{1,2}\s+[A-Za-z]+,?\s+\d{4})$",
    re.IGNORECASE,
)


def parse_locomo_datetime(raw: str) -> datetime:
    """解析官方 LoCoMo 会话时间戳（如 '1:56 pm on 8 May, 2023'）。"""
    cleaned = raw.strip()
    match = _DATE_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"无法解析 LoCoMo 会话时间: {raw!r}")
    time_part = re.sub(r"\s+", " ", match.group("time").upper())
    date_part = match.group("date").replace(",", "")
    return datetime.strptime(f"{date_part} {time_part}", "%d %B %Y %I:%M %p")


def download_official_locomo(dest: Path, url: str = OFFICIAL_URL) -> Path:
    """下载官方 locomo10.json 到指定路径。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "LongMem-Eval-Prep/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        payload = resp.read()
    dest.write_bytes(payload)
    return dest


def extract_sessions(sample: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, datetime]]:
    """提取单个对话样本的轮次索引、会话列表与会话时间戳。"""
    conv = sample["conversation"]
    session_nums = sorted(
        int(k.split("_")[1])
        for k in conv.keys()
        if re.fullmatch(r"session_\d+", k) and isinstance(conv[k], list)
    )
    turn_index: dict[str, dict[str, Any]] = {}
    sessions: dict[str, list[dict[str, Any]]] = {}
    session_times: dict[str, datetime] = {}

    for num in session_nums:
        sess_key = f"session_{num}"
        dt_key = f"session_{num}_date_time"
        dt_val = parse_locomo_datetime(conv[dt_key])
        session_times[sess_key] = dt_val
        turns: list[dict[str, Any]] = []
        for idx, turn in enumerate(conv[sess_key]):
            dia_id = str(turn.get("dia_id", "")).strip()
            text = str(turn.get("text", "")).strip()
            speaker = str(turn.get("speaker", "")).strip()
            if not dia_id or not text:
                continue
            record = {
                "dia_id": dia_id,
                "session_id": sess_key,
                "session_num": num,
                "turn_idx": idx,
                "speaker": speaker,
                "text": text,
                "datetime": dt_val,
                "raw_date_time": conv[dt_key],
            }
            turns.append(record)
            turn_index[dia_id] = record
        sessions[sess_key] = turns

    return turn_index, sessions, session_times


def select_compact_subset(
    samples: list[dict[str, Any]],
    sample_ids: list[str],
    max_memories: int = 128,
    max_queries: int = 56,
    context_window: int = 1,
) -> dict[str, Any]:
    """
    贪心紧凑选样：优先覆盖四大官方类别（1=multi_hop, 2=temporal, 3=open_domain, 4=single_hop），
    每轮按类别轮询选择新增记忆轮次最少的真实 QA 及其全部证据轮次，并保留同会话相邻真实上下文轮次作为干扰项。
    """
    sample_map = {str(s["sample_id"]): s for s in samples}
    chosen_samples = [sample_map[sid] for sid in sample_ids]

    meta_by_sample: dict[str, tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, datetime]]] = {}
    candidates_by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for sample in chosen_samples:
        sid = str(sample["sample_id"])
        turn_index, sessions, session_times = extract_sessions(sample)
        meta_by_sample[sid] = (turn_index, sessions, session_times)

        for qa_idx, qa in enumerate(sample.get("qa", [])):
            cat = qa.get("category")
            if cat not in CATEGORY_MAP:
                continue
            question = str(qa.get("question", "")).strip()
            answer = str(qa.get("answer", "")).strip()
            evidence = [str(e).strip() for e in qa.get("evidence", []) if str(e).strip()]
            if not question or not answer or not evidence:
                continue
            # 确认全部 evidence 均可精确映射回真实轮次，且拒绝含多图/缺失文本的引用
            if not all(ev in turn_index for ev in evidence):
                continue
            candidates_by_cat[cat].append(
                {
                    "sample_id": sid,
                    "qa_idx": qa_idx,
                    "category_id": cat,
                    "category": CATEGORY_MAP[cat],
                    "question": question,
                    "answer": answer,
                    "evidence": evidence,
                }
            )

    def expanded_turns(sample_id: str, dia_ids: list[str]) -> set[str]:
        turn_index, sessions, _ = meta_by_sample[sample_id]
        result: set[str] = set()
        for did in dia_ids:
            rec = turn_index[did]
            sess_turns = sessions[rec["session_id"]]
            pos = rec["turn_idx"]
            for offset in range(-context_window, context_window + 1):
                npos = pos + offset
                if 0 <= npos < len(sess_turns):
                    result.add(sess_turns[npos]["dia_id"])
        return result

    selected_turns: dict[str, set[str]] = {sid: set() for sid in sample_ids}
    selected_qas: list[dict[str, Any]] = []
    used_keys: set[tuple[str, int]] = set()

    # 目标配额：尽量均衡覆盖 4 类（open_domain 在前 2 样本中仅 13 条，先尽量纳入再由其余 3 类补齐）
    cat_order = [3, 1, 2, 4]

    def total_mem_count() -> int:
        return sum(len(v) for v in selected_turns.values())

    # 轮询贪心选择新增轮次最少且不超预算的 QA
    made_progress = True
    while made_progress and len(selected_qas) < max_queries:
        made_progress = False
        for cat in cat_order:
            if len(selected_qas) >= max_queries:
                break
            pool = [c for c in candidates_by_cat[cat] if (c["sample_id"], c["qa_idx"]) not in used_keys]
            if not pool:
                continue

            # 优先挑选：新增证据+上下文轮次最少，同时适度平衡两个 sample_id
            sample_counts = Counter(q["sample_id"] for q in selected_qas)
            best = min(
                pool,
                key=lambda c: (
                    len(expanded_turns(c["sample_id"], c["evidence"]) - selected_turns[c["sample_id"]]),
                    sample_counts[c["sample_id"]] if cat != 3 else 0,
                    len(c["evidence"]),
                    c["qa_idx"],
                ),
            )
            needed = expanded_turns(best["sample_id"], best["evidence"])
            new_total = total_mem_count() + len(needed - selected_turns[best["sample_id"]])
            if new_total <= max_memories:
                selected_turns[best["sample_id"]].update(needed)
                selected_qas.append(best)
                used_keys.add((best["sample_id"], best["qa_idx"]))
                made_progress = True

    # 构造 memories 与严格无泄露的同会话相邻边
    memories: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    time_spans: dict[str, float] = {}
    session_count_total = 0

    for sid in sample_ids:
        turn_index, sessions, session_times = meta_by_sample[sid]
        latest_dt = max(session_times.values())
        earliest_used_days = 0.0
        used_ids = selected_turns[sid]
        num_short = sid.replace("conv-", "")

        for sess_key, turns in sessions.items():
            kept = [t for t in turns if t["dia_id"] in used_ids]
            if not kept:
                continue
            session_count_total += 1
            sess_dt = session_times[sess_key]
            base_days_ago = max(0.5, (latest_dt - sess_dt).total_seconds() / 86400.0)
            earliest_used_days = max(earliest_used_days, base_days_ago)

            prev_mem_id: str | None = None
            for turn in kept:
                dia_safe = turn["dia_id"].replace(":", "_")
                mem_id = f"loco_{num_short}_{dia_safe}"
                days_ago = round(max(0.5, base_days_ago + (len(turns) - turn["turn_idx"]) * 0.001), 3)
                memories.append(
                    {
                        "id": mem_id,
                        "content": f"{turn['speaker']}: {turn['text']}",
                        "layer": "episodic",
                        "importance": 6,
                        "tags": [sid, sess_key, f"speaker:{turn['speaker']}", f"dia:{turn['dia_id']}"],
                        "days_ago": days_ago,
                        "recall_count": 0,
                        "last_recalled_days_ago": days_ago,
                        "stability": 1.0,
                        "session_id": f"{sid}_{sess_key}",
                    }
                )
                if prev_mem_id is not None:
                    edges.append(
                        {
                            "source": prev_mem_id,
                            "target": mem_id,
                            "relation": "related",
                            "weight": 0.70,
                        }
                    )
                prev_mem_id = mem_id

        time_spans[sid] = round(earliest_used_days, 1)

    # 构造 queries（ground_truth_ids 精确对应 mem_id）
    queries: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    for idx, qa in enumerate(selected_qas, 1):
        num_short = qa["sample_id"].replace("conv-", "")
        gt_ids = [f"loco_{num_short}_{ev.replace(':', '_')}" for ev in qa["evidence"]]
        # 去重保持顺序
        dedup_gt = list(dict.fromkeys(gt_ids))
        cat_name = qa["category"]
        cat_counts[cat_name] += 1
        difficulty = "hard" if qa["category_id"] in {1, 3} else "medium"
        queries.append(
            {
                "sample_id": f"loco_off_{idx:03d}",
                "category": cat_name,
                "official_category_id": qa["category_id"],
                "difficulty": difficulty,
                "query": qa["question"],
                "answer": qa["answer"],
                "source_sample_id": qa["sample_id"],
                "evidence_dia_ids": qa["evidence"],
                "ground_truth_ids": dedup_gt,
            }
        )

    return {
        "metadata": {
            "name": "locomo_official_subset",
            "version": "1.0.0",
            "schema": "LoCoMo-compatible benchmark schema",
            "source_repo": SOURCE_REPO,
            "source_file": "data/locomo10.json",
            "paper": PAPER_TITLE,
            "language": "en",
            "sample_ids": sample_ids,
            "num_sessions_covered": session_count_total,
            "time_span_days_by_sample": time_spans,
            "context_window_turns": context_window,
            "category_mapping": {str(k): v for k, v in CATEGORY_MAP.items()},
            "category_mapping_note": (
                "严格遵循官方 snap-research/locomo/task_eval/evaluation.py 类别定义："
                "1=multi_hop, 2=temporal, 3=open_domain, 4=single_hop；"
                "category 5 (adversarial 不可回答样本) 不纳入检索召回评测。"
            ),
            "edge_construction_note": (
                "仅按真实同会话相邻保留轮次顺序构建 related (weight=0.70) 边，"
                "不依据 QA evidence 标签连边，且统一设置 importance=6 / recall_count=0，避免评测泄露。"
            ),
            "num_memories": len(memories),
            "num_edges": len(edges),
            "num_queries": len(queries),
            "category_counts": dict(sorted(cat_counts.items())),
        },
        "memories": memories,
        "edges": edges,
        "queries": queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从官方 snap-research/locomo locomo10.json 构建可复现的本地检索评测子集"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="本地已下载的 locomo10.json 路径；未提供时自动从 GitHub 官方地址拉取到临时目录。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "locomo_official_subset.json",
        help="输出 JSON 路径（默认 data/benchmarks/locomo_official_subset.json）。",
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        default=["conv-26", "conv-30"],
        help="选取的官方 sample_id 列表（默认 conv-26 conv-30）。",
    )
    parser.add_argument("--max-memories", type=int, default=128, help="记忆条目上限（默认 128）。")
    parser.add_argument("--max-queries", type=int, default=56, help="查询条目上限（默认 56）。")
    parser.add_argument("--context-window", type=int, default=1, help="每条证据轮次前后保留的真实上下文轮次数（默认 1）。")
    args = parser.parse_args()

    if args.input is not None:
        raw_path = args.input
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    else:
        with tempfile.TemporaryDirectory(prefix="locomo-official-") as tmpdir:
            raw_path = download_official_locomo(Path(tmpdir) / "locomo10.json")
            with open(raw_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

    subset = select_compact_subset(
        samples=raw_data,
        sample_ids=args.samples,
        max_memories=args.max_memories,
        max_queries=args.max_queries,
        context_window=args.context_window,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)

    meta = subset["metadata"]
    print(
        f"生成完成: {args.output}\n"
        f"  sample_ids={meta['sample_ids']}\n"
        f"  memories={meta['num_memories']}, edges={meta['num_edges']}, queries={meta['num_queries']}\n"
        f"  categories={meta['category_counts']}\n"
        f"  time_span_days_by_sample={meta['time_span_days_by_sample']}"
    )


if __name__ == "__main__":
    main()
