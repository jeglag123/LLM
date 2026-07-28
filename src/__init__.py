# src package
"""
Agent Memory System — 面向长期交互的 LLM 智能体记忆系统

模块结构:
  - llm/          LLM 抽象层（多供应商可插拔）
  - embedding/    BGE-M3 向量化引擎
  - memory/       分层存储 + 重要性打分 + 遗忘机制 + 记忆图谱
  - retrieval/    四信号混合检索（★核心创新★）
  - agent/        对话 Agent 主控
  - evaluation/   LLM 裁判 + 基准评测运行器
"""

__version__ = "1.0.0"
__author__ = "GDUT CS 2027"
