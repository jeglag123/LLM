"""
模块 H: Agent 工具系统 — 可扩展的工具注册与调用框架

支持工具：
  - Calculator: 数学计算
  - WebSearch: 网络搜索（模拟/真实）
  - Weather: 天气查询
  - MemoryQuery: 记忆检索（接入现有五信号系统）
  - Reminder: 提醒管理

设计原则：
  - 每个工具继承 BaseTool，实现 execute() 和 get_schema()
  - ToolRegistry 统一注册和调度
  - 所有工具可被 ReAct 循环调用
"""

from __future__ import annotations

import ast
import operator
import re
import logging
import json
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from .session_store import DEFAULT_DATA_DIR, atomic_json, file_lock

logger = logging.getLogger(__name__)
DEFAULT_REMINDER_PATH = DEFAULT_DATA_DIR / "reminders.json"


# ============================================================
# 工具基类
# ============================================================

@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool = True
    output: str = ""
    error: str = ""
    data: dict = field(default_factory=dict)


class BaseTool(ABC):
    """工具基类 — 所有工具必须继承"""

    name: str = ""
    description: str = ""

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """执行工具逻辑"""
        ...

    def get_schema(self) -> dict:
        """获取工具描述（用于 LLM 理解）"""
        return {
            "name": self.name,
            "description": self.description,
        }

    def validate_params(self, **kwargs) -> tuple[bool, str]:
        """验证参数（可选重写）"""
        return True, ""


# ============================================================
# 计算器工具
# ============================================================

class CalculatorTool(BaseTool):
    """安全数学计算器 — 支持四则运算、幂、三角函数等"""

    name = "calculator"
    description = "执行数学计算，支持 +, -, *, /, **, sin, cos, sqrt 等。输入一个数学表达式，返回计算结果。"
    _allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }
    _allowed_functions = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "int": int,
        "float": float,
    }

    def execute(self, expression: str = "") -> ToolResult:
        try:
            # 清理表达式
            expr = expression.strip().replace("×", "*").replace("÷", "/")
            if not expr:
                return ToolResult(success=False, error="表达式不能为空")

            # 安全检查
            tree = ast.parse(expr, mode="eval")
            if not self._check_safe(tree):
                return ToolResult(success=False, error="表达式包含不安全的操作")

            # 执行
            result = self._eval(tree)
            output = f"{expr} = {result}"
            logger.info(f"计算器: {output}")
            return ToolResult(
                success=True,
                output=output,
                data={"expression": expr, "result": result},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"计算错误: {e}")

    def _check_safe(self, node: ast.AST, depth: int = 0) -> bool:
        """递归检查 AST 节点是否安全"""
        if depth > 10:
            return False
        if isinstance(node, ast.Expression):
            return self._check_safe(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float))
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.UAdd | ast.USub) and self._check_safe(node.operand, depth + 1)
        if isinstance(node, ast.BinOp):
            return (
                type(node.op) in self._allowed_ops
                and self._check_safe(node.left, depth + 1)
                and self._check_safe(node.right, depth + 1)
            )
        if isinstance(node, ast.Call):
            return (
                isinstance(node.func, ast.Name)
                and node.func.id in self._allowed_functions
                and all(self._check_safe(arg, depth + 1) for arg in node.args)
            )
        return False

    def _eval(self, node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return self._eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp):
            return self._allowed_ops[type(node.op)](self._eval(node.operand))
        if isinstance(node, ast.BinOp):
            return self._allowed_ops[type(node.op)](self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.Call):
            func = self._allowed_functions[node.func.id]
            args = [self._eval(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"不支持的表达式: {ast.dump(node)}")

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "expression": "要计算的数学表达式，例如 '2 + 3 * 4' 或 'sqrt(16)'"
            },
            "examples": [
                {"expression": "2 + 3 * 4", "result": "14"},
                {"expression": "2 ** 10", "result": "1024"},
            ],
        }


# ============================================================
# 网络搜索工具
# ============================================================

class WebSearchTool(BaseTool):
    """
    网络搜索工具

    模式：
      - real: 使用 DuckDuckGo 搜索（需安装 duckduckgo_search）
      - simulated: 返回模拟结果（默认，可离线演示）
    """

    name = "web_search"
    description = "搜索网络信息，返回与查询相关的摘要结果。支持搜索新闻、知识、事实等。"

    def __init__(self, mode: str = "simulated"):
        self.mode = mode
        # 模拟知识库（演示用）
        self._knowledge_base = {
            "考研": "2025年考研报名人数438万，国家线预计3月中旬公布。考研科目包括政治、英语、专业课。",
            "计算机图形学": "计算机图形学是研究计算机生成、处理和显示图形的学科。核心包括：光栅化、光线追踪、GPU编程、OpenGL/Vulkan。",
            "python": "Python 是一种广泛使用的高级编程语言，由 Guido van Rossum 创建。最新稳定版为 Python 3.13。",
            "人工智能": "人工智能是计算机科学的一个分支，致力于创建能够模拟人类智能的系统。包括机器学习、深度学习、自然语言处理等子领域。",
            "复试": "研究生复试一般包括笔试、面试和英语测试。面试中常见问题：自我介绍、为什么选择这个学校/专业、研究计划。",
            "transformer": "Transformer 是一种基于自注意力机制的深度学习架构，由 Vaswani 等人在 2017 年提出。核心组件：多头注意力、位置编码、前馈网络。",
        }

    def execute(self, query: str = "") -> ToolResult:
        if not query.strip():
            return ToolResult(success=False, error="搜索查询不能为空")

        query_lower = query.lower().strip()

        if self.mode == "real":
            return self._real_search(query)
        return self._simulated_search(query_lower)

    def _simulated_search(self, query: str) -> ToolResult:
        """模拟搜索 — 基于关键词匹配"""
        results = []
        for keyword, content in self._knowledge_base.items():
            if keyword.lower() in query:
                results.append(f"📖 [{keyword}] {content}")

        if not results:
            # 模糊匹配
            for keyword, content in self._knowledge_base.items():
                if any(word in keyword.lower() for word in query.split()):
                    results.append(f"📖 [{keyword}] {content}")

        if not results:
            results = [f"关于「{query}」的搜索结果：未找到精确匹配。建议更换关键词重试。"]

        output = "\n\n".join(results[:3])
        logger.info(f"搜索: {query} → {len(results)} 条结果")
        return ToolResult(
            success=True,
            output=output,
            data={"query": query, "results": results, "mode": "simulated"},
        )

    def _real_search(self, query: str) -> ToolResult:
        """真实搜索 — 使用 DuckDuckGo"""
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))
                if results:
                    output = "\n\n".join(
                        f"🔗 [{r['title']}]({r.get('href', '')})\n{r.get('body', '')}"
                        for r in results
                    )
                else:
                    output = f"未找到「{query}」的相关结果"
                return ToolResult(
                    success=True,
                    output=output,
                    data={"query": query, "results": results, "mode": "real"},
                )
        except ImportError:
            logger.warning("duckduckgo_search 未安装，回退到模拟搜索")
            return self._simulated_search(query.lower())
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            return self._simulated_search(query.lower())

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "query": "搜索关键词，例如 '2025年考研国家线'"
            },
        }


# ============================================================
# 天气查询工具
# ============================================================

class WeatherTool(BaseTool):
    """天气查询工具 — 模拟/真实天气数据"""

    name = "get_weather"
    description = "查询指定城市的当前天气和未来天气预报。参数：城市名。"
    _mock_data = {
        "北京": {"temp": 22, "condition": "晴", "humidity": 45, "wind": "3级"},
        "上海": {"temp": 26, "condition": "多云", "humidity": 65, "wind": "4级"},
        "广州": {"temp": 30, "condition": "阵雨", "humidity": 80, "wind": "3级"},
        "深圳": {"temp": 29, "condition": "多云", "humidity": 75, "wind": "3级"},
        "杭州": {"temp": 25, "condition": "阴", "humidity": 70, "wind": "2级"},
        "成都": {"temp": 23, "condition": "小雨", "humidity": 78, "wind": "2级"},
        "武汉": {"temp": 28, "condition": "晴", "humidity": 55, "wind": "3级"},
        "南京": {"temp": 24, "condition": "多云", "humidity": 60, "wind": "3级"},
        "西安": {"temp": 21, "condition": "晴", "humidity": 40, "wind": "3级"},
        "哈尔滨": {"temp": 15, "condition": "晴", "humidity": 35, "wind": "4级"},
    }

    def execute(self, city: str = "") -> ToolResult:
        if not city.strip():
            return ToolResult(success=False, error="城市名不能为空")

        city = city.strip()
        data = self._mock_data.get(city)

        if data is None:
            # 尝试模糊匹配
            for c, d in self._mock_data.items():
                if c in city or city in c:
                    data = d
                    city = c
                    break

        if data is None:
            available = "、".join(self._mock_data.keys())
            return ToolResult(
                success=False,
                error=f"暂不支持「{city}」的天气查询。支持的城市：{available}",
            )

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        output = (
            f"🌤 {city} 天气预报\n"
            f"📅 时间：{now}\n"
            f"🌡 温度：{data['temp']}°C\n"
            f"☁️ 天气：{data['condition']}\n"
            f"💧 湿度：{data['humidity']}%\n"
            f"🌬 风速：{data['wind']}"
        )

        return ToolResult(
            success=True,
            output=output,
            data={"city": city, **data},
        )

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "city": "城市名称，例如 '北京'、'上海'"
            },
        }


# ============================================================
# 记忆检索工具（接入现有记忆系统）
# ============================================================

class MemoryQueryTool(BaseTool):
    """
    记忆检索工具 — 接入现有五信号混合检索系统

    让 Agent 能主动查询自己的长期记忆，而不是被动等待记忆注入。
    """

    name = "query_memory"
    description = "从长期记忆中检索相关信息。输入你的问题，系统会搜索之前对话中积累的记忆。"

    def __init__(self, retriever=None):
        self._retriever = retriever

    def bind_retriever(self, retriever):
        """绑定混合检索器"""
        self._retriever = retriever

    def execute(self, query: str = "") -> ToolResult:
        if not query.strip():
            return ToolResult(success=False, error="查询不能为空")

        if self._retriever is None:
            return ToolResult(success=False, error="记忆检索器未初始化")

        try:
            results = self._retriever.retrieve(query, final_k=5)
            if results:
                lines = []
                for i, r in enumerate(results, 1):
                    lines.append(
                        f"{i}. [{r.layer}] {r.content[:200]} "
                        f"(相关度:{r.final_score:.2f})"
                    )
                output = "检索到以下相关记忆：\n" + "\n".join(lines)
                data = [
                    {"id": r.memory_id, "content": r.content, "score": r.final_score}
                    for r in results
                ]
            else:
                output = "未找到相关记忆。"
                data = []

            return ToolResult(success=True, output=output, data={"results": data})

        except Exception as e:
            return ToolResult(success=False, error=f"记忆检索失败: {e}")

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "query": "要查询的问题，例如 '我之前说过什么目标？'"
            },
        }


# ============================================================
# 提醒工具
# ============================================================

class ReminderTool(BaseTool):
    """提醒管理工具 — 设置和查询提醒"""

    name = "set_reminder"
    description = "设置一个提醒。参数：提醒内容和时间描述。"

    def __init__(self, path: str | Path | None = None) -> None:
        """Use file persistence when a path is supplied, or isolated in-memory state otherwise."""
        self.path = Path(path) if path is not None else None
        self._lock = file_lock(self.path) if self.path is not None else None
        self._next_id = 1
        if self.path is None:
            self._reminders: list[dict] = []
            return
        with self._lock:
            try:
                self._reminders, self._next_id = self._read()
            except (ValueError, OSError):
                logger.warning("无法读取提醒文件")
                self._reminders = []

    def _read(self) -> tuple[list[dict], int]:
        """Load the snapshot and its next ID while holding the persistence lock."""
        if self.path is None:
            return list(self._reminders), self._next_id
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return [], 1
        value = json.loads(raw) if raw.strip() else []
        reminders = value.get("reminders") if isinstance(value, dict) else value
        if not isinstance(reminders, list) or any(
            not isinstance(item, dict) or type(item.get("id")) is not int
            or not isinstance(item.get("text"), str) or not isinstance(item.get("time"), str)
            for item in reminders
        ):
            raise ValueError("invalid reminder store")
        minimum_id = max((item["id"] for item in reminders), default=0) + 1
        next_id = value.get("next_id", minimum_id) if isinstance(value, dict) else minimum_id
        if type(next_id) is not int or next_id < minimum_id:
            raise ValueError("invalid reminder ID")
        return reminders, next_id

    def execute(self, text: str = "", time: str = "") -> ToolResult:
        """Persist a reminder and return its generated identifier."""
        if not text.strip():
            return ToolResult(success=False, error="提醒内容不能为空")
        if self.path is None:
            reminder = {
                "id": self._next_id, "text": text.strip(), "time": time.strip() or "稍后",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._next_id += 1
            self._reminders.append(reminder)
            return ToolResult(
                success=True,
                output=f"已设置提醒 #{reminder['id']}：{reminder['text']}（{reminder['time']}）",
                data=reminder,
            )
        with self._lock:
            try:
                reminders, next_id = self._read()
                reminder = {
                    "id": next_id, "text": text.strip(), "time": time.strip() or "稍后",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                reminders.append(reminder)
                atomic_json(self.path, {"reminders": reminders, "next_id": next_id + 1})
                self._reminders = reminders
                self._next_id = next_id + 1
            except (ValueError, OSError):
                logger.warning("无法更新提醒文件")
                return ToolResult(success=False, error="提醒文件无法更新")
        return ToolResult(success=True, output=f"已设置提醒 #{next_id}：{reminder['text']}（{reminder['time']}）",
                          data=reminder)

    def delete_reminder(self, reminder_id: int) -> ToolResult:
        """Remove one reminder and persist the remaining entries."""
        if self.path is None:
            updated = [item for item in self._reminders if item["id"] != reminder_id]
            if len(updated) == len(self._reminders):
                return ToolResult(success=False, error="提醒不存在")
            self._reminders = updated
            return ToolResult(success=True, output="已删除提醒")
        with self._lock:
            try:
                reminders, next_id = self._read()
                updated = [item for item in reminders if item["id"] != reminder_id]
                if len(updated) == len(reminders):
                    return ToolResult(success=False, error="提醒不存在")
                atomic_json(self.path, {"reminders": updated, "next_id": next_id})
                self._reminders = updated
            except (ValueError, OSError):
                logger.warning("无法更新提醒文件")
                return ToolResult(success=False, error="提醒文件无法更新")
        return ToolResult(success=True, output="已删除提醒")

    def list_reminders(self) -> ToolResult:
        """Read the latest reminders across tool instances."""
        if self.path is None:
            reminders = list(self._reminders)
        else:
            with self._lock:
                try:
                    reminders = self._read()[0]
                except (ValueError, OSError):
                    logger.warning("无法读取提醒文件")
                    return ToolResult(success=False, error="提醒文件无法读取")
                self._reminders = reminders
        lines = [f"#{item['id']} {item['text']} ({item['time']})" for item in reminders]
        return ToolResult(success=True, output="\n".join(lines) or "暂无提醒", data={"reminders": reminders})

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "text": "提醒内容，例如 '下午3点开会'",
                "time": "提醒时间（可选），例如 '下午3点'、'明天上午9点'",
            },
        }


# ============================================================
# 工具注册中心
# ============================================================

class ToolRegistry:
    """工具注册中心 — 管理所有可用工具"""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        """注册一个工具"""
        if not tool.name:
            raise ValueError("工具必须设置 name")
        self._tools[tool.name] = tool
        logger.info(f"工具已注册: {tool.name}")

    def register_all(self, *tools: BaseTool):
        """批量注册工具"""
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Optional[BaseTool]:
        """获取工具"""
        return self._tools.get(name)

    def execute(self, name: str, **kwargs) -> ToolResult:
        """执行工具"""
        tool = self.get(name)
        if tool is None:
            return ToolResult(success=False, error=f"未知工具: {name}")
        return tool.execute(**kwargs)

    def list_tools(self) -> list[dict]:
        """列出所有工具的描述"""
        return [tool.get_schema() for tool in self._tools.values()]

    def get_tool_names(self) -> list[str]:
        """获取所有工具名称"""
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        """检查工具是否存在"""
        return name in self._tools


# ============================================================
# 默认工具注册
# ============================================================

def create_default_registry(retriever=None, reminder_path: str | Path | None = None) -> ToolRegistry:
    """创建默认工具注册中心"""
    registry = ToolRegistry()

    registry.register(CalculatorTool())
    registry.register(WebSearchTool(mode="simulated"))
    registry.register(WeatherTool())

    memory_tool = MemoryQueryTool(retriever=retriever)
    registry.register(memory_tool)
    registry.register(ReminderTool(reminder_path))

    return registry
