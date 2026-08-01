"""
模块 I: Streamlit Demo 演示界面

提供 Web UI 展示 Agent 记忆系统的核心功能：
  - 💬 对话交互（模拟用户对话）
  - 🧠 记忆浏览（查看存储的所有记忆）
  - 🔍 检索演示（输入查询看检索过程）
  - 🕸️ 图谱可视化（D3.js 交互式神经网络）
  - 📊 评测面板（运行 LLM 裁判和基准测试）

启动方式:
    streamlit run frontend/app.py
    或 python -m streamlit run frontend/app.py
"""

from __future__ import annotations

import streamlit as st
import sys
import os
import json
import uuid
import tempfile
import concurrent.futures
import asyncio
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

# 修复 Windows 环境
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# 加载 .env 环境变量（支持直接 streamlit run 启动）
from dotenv import load_dotenv
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# 将项目根目录加入 Python 路径
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 页面配置
# ============================================================

st.set_page_config(
    page_title="🧠 Agent Memory System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 全局深色主题 CSS
# ============================================================

# ============================================================
# 主题系统：CSS 变量 + 亮色/深色切换
# ============================================================

# 初始化主题状态
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# 在侧边栏添加主题切换（在页面内容之前定义，但切换按钮会放在侧边栏）
# 注意：切换逻辑在侧边栏部分实现

# 注入主题CSS
theme = st.session_state.theme
is_dark = theme == "dark"

st.markdown(f"""
<style>
/* ===== 🎨 专业配色系统 — 暖调石板+靛蓝 ===== */
:root {{
    /* 品牌色 */
    --primary: #6366f1;
    --primary-light: #818cf8;
    --primary-dark: #4f46e5;
    --primary-subtle: rgba(99, 102, 241, 0.12);
    --secondary: #8b5cf6;
    --secondary-light: #a78bfa;

    /* 功能色 */
    --accent-amber: #f59e0b;
    --accent-emerald: #10b981;
    --accent-rose: #f43f5e;
    --accent-cyan: #06b6d4;

    /* ================================================================
       主题色 — 深色模式保持冷峻科技感，亮色模式采用暖调自然风格
       亮色参考：Notion / Linear / Vercel 的暖白系配色
       ================================================================ */
    --bg-primary: {'#0c0a09' if is_dark else '#f7f5f2'};
    --bg-secondary: {'#1c1917' if is_dark else '#eeebe6'};
    --bg-card: {'#1c1917' if is_dark else '#ffffff'};
    --bg-card-hover: {'#292524' if is_dark else '#f4f2ee'};
    --bg-glass: {'rgba(28, 25, 23, 0.88)' if is_dark else 'rgba(255, 255, 255, 0.85)'};
    --bg-input: {'rgba(41, 37, 36, 0.8)' if is_dark else '#f0ece6'};
    --bg-metric: {'rgba(28, 25, 23, 0.6)' if is_dark else '#faf8f5'};
    --bg-tab: {'rgba(41, 37, 36, 0.6)' if is_dark else '#f0ece6'};
    --bg-tab-active: {'rgba(99, 102, 241, 0.12)' if is_dark else 'rgba(99, 102, 241, 0.08)'};

    /* 文字色 — 深色暖白/亮色暖黑，保证可读性 */
    --text-primary: {'#fafaf9' if is_dark else '#2d2a24'};
    --text-secondary: {'#a8a29e' if is_dark else '#6b6560'};
    --text-muted: {'#78716c' if is_dark else '#9a9490'};
    --text-on-primary: #ffffff;

    /* 边框 & 阴影 — 亮色使用温暖半透明边框 */
    --border-color: {'rgba(255, 255, 255, 0.08)' if is_dark else 'rgba(0, 0, 0, 0.08)'};
    --border-hover: {'rgba(255, 255, 255, 0.15)' if is_dark else 'rgba(99, 102, 241, 0.20)'};
    --border-glow: {'rgba(99, 102, 241, 0.4)' if is_dark else 'rgba(99, 102, 241, 0.30)'};
    --shadow-sm: {'0 1px 2px rgba(0,0,0,0.3)' if is_dark else '0 1px 3px rgba(0,0,0,0.06)'};
    --shadow-md: {'0 4px 16px rgba(0,0,0,0.3)' if is_dark else '0 4px 16px rgba(0,0,0,0.06)'};
    --shadow-lg: {'0 8px 32px rgba(0,0,0,0.4)' if is_dark else '0 8px 24px rgba(0,0,0,0.08)'};

    /* 渐变 */
    --gradient-bg: {'linear-gradient(160deg, #0c0a09 0%, #1c1917 50%, #0c0a09 100%)' if is_dark else 'linear-gradient(160deg, #f7f5f2 0%, #faf8f5 50%, #f7f5f2 100%)'};
    --gradient-primary: linear-gradient(135deg, #6366f1, #8b5cf6);
    --gradient-accent: linear-gradient(135deg, #f59e0b, #f97316);

    /* 组件色 */
    --chat-msg-bg: {'rgba(28, 25, 23, 0.8)' if is_dark else '#ffffff'};
    --chat-msg-border: {'rgba(255, 255, 255, 0.08)' if is_dark else 'rgba(99, 102, 241, 0.12)'};
    --expander-bg: {'rgba(41, 37, 36, 0.5)' if is_dark else '#f4f2ee'};
    --dataframe-bg: {'rgba(28, 25, 23, 0.6)' if is_dark else '#ffffff'};
    --mark-bg: {'rgba(99, 102, 241, 0.25)' if is_dark else 'rgba(99, 102, 241, 0.10)'};
    --mark-color: {'#818cf8' if is_dark else '#4f46e5'};
    --scrollbar-bg: {'rgba(255,255,255,0.06)' if is_dark else 'rgba(0,0,0,0.04)'};
    --scrollbar-thumb: {'rgba(255,255,255,0.12)' if is_dark else 'rgba(0,0,0,0.10)'};
}}

/* ===== 全局基础样式 ===== */
.stApp {{
    background: var(--gradient-bg) !important;
    font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11' !important;
}}
::-webkit-scrollbar {{ width: 6px; height: 6px; }}
::-webkit-scrollbar-track {{ background: var(--scrollbar-bg); }}
::-webkit-scrollbar-thumb {{ background: var(--scrollbar-thumb); border-radius: 3px; }}
::-webkit-scrollbar-thumb:hover {{ background: var(--text-muted); }}

header[data-testid="stHeader"] {{
    background: var(--bg-glass) !important;
    backdrop-filter: blur(16px) !important;
    border-bottom: 1px solid var(--border-color) !important;
}}
.main .block-container {{
    background: transparent !important;
    padding-top: 1.5rem !important;
}}

/* ===== 侧边栏 ===== */
section[data-testid="stSidebar"] {{
    background: {'rgba(28, 25, 23, 0.88)' if is_dark else 'rgba(255, 255, 255, 0.95)'} !important;
    backdrop-filter: blur(20px) !important;
    border-right: 1px solid var(--border-color) !important;
}}
section[data-testid="stSidebar"] .stButton button {{
    background: var(--gradient-primary) !important;
    border: none !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease;
    box-shadow: var(--shadow-sm) !important;
    {'font-size: 0.85rem !important;' if not is_dark else ''}
}}
section[data-testid="stSidebar"] .stButton button:hover {{
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
}}
section[data-testid="stSidebar"] .stButton button[kind="secondary"] {{
    background: {'rgba(255,255,255,0.1)' if is_dark else 'rgba(99,102,241,0.06)'} !important;
    border: 1px solid {'rgba(255,255,255,0.15)' if is_dark else 'rgba(99,102,241,0.18)'} !important;
    color: {'#e2e8f0' if is_dark else '#4f46e5'} !important;
    box-shadow: none !important;
}}
section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {{
    background: {'rgba(255,255,255,0.15)' if is_dark else 'rgba(99,102,241,0.12)'} !important;
    border-color: #6366f1 !important;
    color: {'#ffffff' if is_dark else '#4338ca'} !important;
}}

/* ===== Tab 标签页 ===== */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: var(--bg-tab);
    padding: 4px;
    border-radius: 12px;
    border: 1px solid var(--border-color);
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    transition: all 0.25s ease !important;
}}
.stTabs [aria-selected="true"] {{
    background: var(--bg-tab-active) !important;
    color: var(--primary) !important;
    font-weight: 600 !important;
    box-shadow: var(--shadow-sm) !important;
    border: 1px solid {'rgba(99,102,241,0.2)' if is_dark else 'rgba(99,102,241,0.25)'} !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
    color: var(--text-primary) !important;
    background: rgba(99, 102, 241, 0.05) !important;
}}

/* ===== 聊天区域 ===== */
[data-testid="stChatInput"] {{
    background: {'rgba(28, 25, 23, 0.8)' if is_dark else '#f7f5f2'} !important;
    border: 1px solid {'rgba(255,255,255,0.08)' if is_dark else 'rgba(0,0,0,0.08)'} !important;
    border-radius: 14px !important;
    padding: 4px 6px !important;
    backdrop-filter: blur(16px) !important;
    transition: all 0.3s ease !important;
    box-shadow: {'0 1px 2px rgba(0,0,0,0.3)' if is_dark else '0 1px 4px rgba(0,0,0,0.04)'} !important;
}}
[data-testid="stChatInput"]:focus-within {{
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px var(--primary-subtle) !important;
}}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] [contenteditable="true"] {{
    color: var(--text-primary) !important;
    background: transparent !important;
    caret-color: var(--primary) !important;
}}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInput"] [contenteditable="true"]:empty::before {{
    color: var(--text-muted) !important;
}}
[data-testid="stChatInput"] button {{
    background: var(--gradient-primary) !important;
    border-radius: 10px !important;
    color: white !important;
    border: none !important;
    transition: all 0.2s ease !important;
}}
[data-testid="stChatInput"] button:hover {{
    transform: scale(1.05) !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
}}

.stChatMessage {{
    background: var(--chat-msg-bg) !important;
    border-radius: 12px !important;
    border: 1px solid var(--chat-msg-border) !important;
    padding: 14px 18px !important;
    margin: 8px 0 !important;
    box-shadow: var(--shadow-sm) !important;
    transition: all 0.2s ease !important;
}}
.stChatMessage:hover {{ border-color: var(--border-hover) !important; }}
.stChatMessage [data-testid="stMarkdownContainer"] p {{
    color: var(--text-primary) !important;
    line-height: 1.7 !important;
}}
.stChatMessage [data-testid="stMarkdownContainer"] code {{
    color: {'#e2e8f0' if is_dark else '#1e293b'} !important;
    background: {'rgba(255,255,255,0.1)' if is_dark else 'rgba(99,102,241,0.08)'} !important;
    border-radius: 4px;
    padding: 1px 5px;
}}

/* ===== Metric 卡片 ===== */
[data-testid="stMetricContainer"] {{
    background: var(--bg-metric) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 16px !important;
    box-shadow: var(--shadow-sm) !important;
    transition: all 0.2s ease !important;
}}
[data-testid="stMetricContainer"]:hover {{
    border-color: var(--border-hover) !important;
    box-shadow: var(--shadow-md) !important;
}}
[data-testid="stMetricValue"] {{
    color: var(--primary) !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
}}
[data-testid="stMetricDelta"] {{ color: var(--accent-emerald) !important; }}
[data-testid="stMetricLabel"] p {{ color: var(--text-secondary) !important; }}

/* ===== 按钮 ===== */
.stButton > button {{
    background: var(--gradient-primary) !important;
    border: none !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    box-shadow: var(--shadow-sm) !important;
}}
.stButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
}}
.stButton > button[kind="secondary"] {{
    background: transparent !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-secondary) !important;
    box-shadow: none !important;
}}
.stButton > button[kind="secondary"]:hover {{
    border-color: var(--primary) !important;
    color: var(--primary) !important;
    background: var(--primary-subtle) !important;
}}

/* ===== 输入框 & 选择框 ===== */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {{
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    transition: all 0.2s ease !important;
    {'font-weight: 500 !important;' if not is_dark else ''}
}}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {{
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px var(--primary-subtle) !important;
    outline: none !important;
}}
.stTextInput > div > div > input::placeholder,
.stTextArea > div > div > textarea::placeholder {{
    color: var(--text-muted) !important;
    {'font-weight: 400 !important;' if not is_dark else ''}
}}
.stTextInput label, .stTextArea label {{
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}}

/* 选择框（下拉筛选）亮色修复 */
.stSelectbox > div > div {{
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    {'box-shadow: 0 1px 2px rgba(0,0,0,0.04);' if not is_dark else ''}
}}
.stSelectbox > div > div > div {{
    color: var(--text-primary) !important;
}}
.stSelectbox label {{
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}}
.stSelectbox [data-baseweb="select"] span {{
    color: var(--text-primary) !important;
}}
/* 下拉菜单选项文字 */
.stSelectbox [data-baseweb="select"] ul li {{
    color: {'#e2e8f0' if is_dark else '#2d2a24'} !important;
    background: {'rgba(28,25,23,0.95)' if is_dark else '#ffffff'} !important;
}}
.stSelectbox [data-baseweb="select"] ul li:hover {{
    background: {'rgba(99,102,241,0.2)' if is_dark else 'rgba(99,102,241,0.06)'} !important;
}}
/* 多选搜索框 */
.stMultiSelect > div > div {{
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}}
.stMultiSelect span {{
    color: var(--text-primary) !important;
}}
/* 多选标签 */
.stMultiSelect [data-baseweb="tag"] {{
    background: {'rgba(99,102,241,0.2)' if is_dark else 'rgba(99,102,241,0.08)'} !important;
    color: {'#e2e8f0' if is_dark else '#4f46e5'} !important;
}}

/* ===== Expander ===== */
.streamlit-expanderHeader {{
    background: var(--expander-bg) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border-color) !important;
    transition: all 0.3s ease !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}}
.streamlit-expanderHeader:hover {{
    border-color: var(--border-hover) !important;
    box-shadow: var(--shadow-sm) !important;
}}
.streamlit-expanderContent {{
    color: var(--text-primary) !important;
    border-left: 2px solid var(--primary-subtle) !important;
    padding-left: 12px !important;
    margin-left: 4px !important;
}}

/* ===== 通用文字 ===== */
.stMarkdown, .stText, p, li, h1, h2, h3, h4, h5, h6 {{ color: var(--text-primary) !important; }}
.stCaption, .caption {{ color: var(--text-secondary) !important; }}
.stAlert {{ color: var(--text-primary) !important; }}
.stCheckbox {{ color: var(--text-primary) !important; }}
/* 侧边栏文字增强 */
section[data-testid="stSidebar"] .stSubheader {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 4px 0 !important;
}}
section[data-testid="stSidebar"] .stDivider {{
    border-color: var(--border-color) !important;
    opacity: 0.5;
}}
section[data-testid="stSidebar"] .stSlider label {{
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}}
section[data-testid="stSidebar"] .stCheckbox label {{
    color: var(--text-primary) !important;
}}

/* ===== 标题系统 ===== */
.main-header {{
    font-size: 2.5rem;
    font-weight: 800;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.3rem;
    letter-spacing: -0.03em;
    line-height: 1.2;
}}
.sub-header {{
    text-align: center;
    color: var(--text-secondary);
    font-size: 1rem;
    margin-bottom: 1.2rem;
    font-weight: 400;
}}

/* ===== 欢迎/引导卡片 ===== */
.welcome-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 36px 28px;
    margin: 20px 0;
    text-align: center;
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
}}
.welcome-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: var(--gradient-primary);
}}
.welcome-card .welcome-icon {{ font-size: 3.5rem; margin-bottom: 14px; }}
.welcome-card h2 {{
    font-size: 1.6rem;
    font-weight: 700;
    margin-bottom: 10px;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.welcome-card p {{
    color: var(--text-secondary);
    font-size: 0.95rem;
    max-width: 520px;
    margin: 0 auto 18px auto;
    line-height: 1.7;
}}

.feature-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px;
    margin: 18px 0;
}}
.feature-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 22px 16px;
    text-align: center;
    transition: all 0.3s ease;
    cursor: default;
    position: relative;
    overflow: hidden;
}}
.feature-card::after {{
    content: '';
    position: absolute;
    bottom: 0; left: 20%; right: 20%;
    height: 3px;
    background: var(--gradient-primary);
    border-radius: 3px 3px 0 0;
    transform: scaleX(0);
    transition: transform 0.3s ease;
}}
.feature-card:hover::after {{ transform: scaleX(1); }}
.feature-card:hover {{
    border-color: var(--border-hover);
    transform: translateY(-4px);
    box-shadow: var(--shadow-md);
}}
.feature-card .fc-icon {{ font-size: 2.2rem; margin-bottom: 10px; }}
.feature-card .fc-title {{ font-weight: 600; font-size: 0.9rem; color: var(--text-primary); }}
.feature-card .fc-desc {{ font-size: 0.75rem; color: var(--text-secondary); line-height: 1.5; }}

/* ===== 记忆卡片 ===== */
.memory-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 16px 20px;
    margin: 8px 0;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
}}
.memory-card::before {{
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    border-radius: 4px 0 0 4px;
}}
.memory-card.episodic::before {{ background: var(--accent-cyan); }}
.memory-card.semantic::before {{ background: var(--accent-amber); }}
.memory-card:hover {{
    border-color: var(--border-hover);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}}

/* ===== 空状态 ===== */
.empty-state {{ text-align: center; padding: 60px 20px; color: var(--text-secondary); }}
.empty-state .empty-icon {{ font-size: 4rem; margin-bottom: 16px; opacity: 0.4; }}
.empty-state .empty-title {{ font-size: 1.2rem; font-weight: 600; margin-bottom: 8px; color: var(--text-primary); }}
.empty-state .empty-desc {{ font-size: 0.9rem; max-width: 400px; margin: 0 auto; line-height: 1.7; }}

/* ===== 状态徽章 ===== */
.status-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 14px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }}
.status-badge.green {{ background: rgba(16, 185, 129, 0.12); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.25); }}
.status-badge.yellow {{ background: rgba(245, 158, 11, 0.12); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.25); }}
.status-badge.red {{ background: rgba(244, 63, 94, 0.12); color: #f43f5e; border: 1px solid rgba(244, 63, 94, 0.25); }}
.status-badge.blue {{ background: rgba(99, 102, 241, 0.12); color: #6366f1; border: 1px solid rgba(99, 102, 241, 0.25); }}

/* ===== 状态仪表盘 ===== */
.status-dashboard {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 12px; padding: 14px 16px; margin: 8px 0; }}
.status-dashboard .sd-row {{ display: flex; justify-content: space-between; align-items: center; padding: 5px 0; font-size: 0.8rem; border-bottom: 1px solid var(--border-color); }}
.status-dashboard .sd-row:last-child {{ border-bottom: none; }}
.status-dashboard .sd-label {{ color: var(--text-secondary); }}
.status-dashboard .sd-value {{ color: var(--text-primary); font-weight: 500; }}

/* ===== 进度条 ===== */
.progress-bar-bg {{ background: var(--bg-tab); border-radius: 10px; height: 8px; overflow: hidden; margin: 4px 0; }}
.progress-bar-fill {{ height: 100%; border-radius: 10px; background: var(--gradient-primary); transition: width 0.8s ease; }}

/* ===== 标签云 ===== */
.tag-chip {{ display: inline-block; padding: 4px 14px; margin: 3px 4px; border-radius: 16px; border: 1px solid var(--border-color); font-size: 0.78rem; color: var(--primary); cursor: default; transition: all 0.2s ease; }}
.tag-chip:hover {{ background: var(--primary-subtle); border-color: var(--primary); transform: scale(1.05); }}

/* ===== 统计概览卡片 ===== */
.stat-overview {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin: 12px 0; }}
.stat-item-card {{ background: var(--bg-metric); border: 1px solid var(--border-color); border-radius: 10px; padding: 12px; text-align: center; transition: all 0.2s ease; }}
.stat-item-card .sic-value {{ font-size: 1.6rem; font-weight: 700; color: var(--primary); }}
.stat-item-card .sic-label {{ font-size: 0.7rem; color: var(--text-secondary); margin-top: 2px; }}

/* ===== 装饰分割线 ===== */
.divider-decorated {{ display: flex; align-items: center; gap: 12px; margin: 18px 0 10px 0; color: var(--text-muted); font-size: 0.78rem; font-weight: 500; }}
.divider-decorated::before,
.divider-decorated::after {{ content: ''; flex: 1; height: 1px; background: var(--border-color); }}

/* ===== 参数提示 ===== */
.param-hint {{
    background: var(--primary-subtle);
    border-left: 3px solid var(--primary);
    padding: 8px 12px;
    margin: 2px 0 10px 0;
    font-size: 0.82rem;
    color: var(--text-secondary);
    border-radius: 0 8px 8px 0;
    line-height: 1.5;
}}

/* ===== 记忆引用标签 ===== */
.memory-ref-tag {{ display: inline-block; background: var(--primary-subtle); border: 1px solid rgba(99, 102, 241, 0.25); border-radius: 6px; padding: 2px 8px; margin: 2px 4px; font-size: 0.72rem; color: var(--primary); font-family: 'SF Mono', 'Fira Code', monospace; }}

/* ===== 加载动画 ===== */
.loading-banner {{
    background: var(--gradient-primary);
    background-size: 300% 100%;
    animation: shimmer 2s infinite;
    color: white;
    padding: 16px 24px;
    border-radius: 12px;
    text-align: center;
    font-weight: 700;
    font-size: 1.1rem;
    margin: 12px 0;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3);
}}
@keyframes shimmer {{
    0% {{ background-position: 300% 0; }}
    100% {{ background-position: -300% 0; }}
}}

@keyframes skeleton-loading {{
    0% {{ background-position: 200% 0; }}
    100% {{ background-position: -200% 0; }}
}}

@keyframes fade-in {{
    from {{ opacity: 0; transform: translateY(8px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes pulse-dot {{
    0%, 80%, 100% {{ transform: scale(0.6); opacity: 0.4; }}
    40% {{ transform: scale(1.0); opacity: 1.0; }}
}}

.stChatMessage {{ animation: fade-in 0.3s ease-out; }}

.thinking-dots {{ display: inline-flex; gap: 4px; align-items: center; }}
.thinking-dots span {{ display: inline-block; width: 6px; height: 6px; background: var(--primary); border-radius: 50%; animation: pulse-dot 1.4s ease-in-out infinite; }}
.thinking-dots span:nth-child(2) {{ animation-delay: 0.2s; }}
.thinking-dots span:nth-child(3) {{ animation-delay: 0.4s; }}

.skeleton {{ background: linear-gradient(90deg, var(--bg-card) 25%, var(--bg-card-hover) 50%, var(--bg-card) 75%); background-size: 200% 100%; animation: skeleton-loading 1.5s ease-in-out infinite; border-radius: 8px; height: 20px; margin: 8px 0; }}
.skeleton-card {{ background: linear-gradient(90deg, var(--bg-card) 25%, var(--bg-card-hover) 50%, var(--bg-card) 75%); background-size: 200% 100%; animation: skeleton-loading 1.5s ease-in-out infinite; border-radius: 12px; height: 80px; margin: 8px 0; border: 1px solid var(--border-color); }}

/* ===== 关键词高亮 ===== */
mark {{ background: var(--mark-bg); color: var(--mark-color); padding: 1px 5px; border-radius: 4px; font-weight: 600; }}

/* ===== 数据表格 ===== */
.dataframe {{ background: var(--dataframe-bg) !important; color: var(--text-primary) !important; }}

/* ===== 页脚 ===== */
.footer {{ text-align: center; color: var(--text-muted); font-size: 0.8rem; padding: 24px 0; border-top: 1px solid var(--border-color); margin-top: 24px; }}

/* ===== 整体的精致感提升 ===== */
/* 卡片更圆润的阴影和呼吸感 */
.stTabs [data-baseweb="tab-list"] {{
    background: var(--bg-tab) !important;
    backdrop-filter: blur(8px) !important;
}}
/* 指标卡片更精致 */
[data-testid="stMetricContainer"] {{
    position: relative;
    overflow: hidden;
}}
[data-testid="stMetricContainer"]::after {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--gradient-primary);
    opacity: 0.6;
}}
/* 对话框更自然 */
.stChatMessage {{
    position: relative;
}}
.stChatMessage::before {{
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px;
    height: 100%;
    border-radius: 12px 0 0 12px;
}}
.stChatMessage[data-testid="stChatMessage"]:nth-child(odd)::before {{
    background: var(--gradient-primary);
    opacity: 0.3;
}}
@media (max-width: 768px) {{
    .main .block-container {{ padding: 1rem 0.5rem !important; }}
    .main-header {{ font-size: 1.5rem !important; }}
}}

/* ===== 亮色主题全面修复 ===== */
/* 所有 info/warning/error/success 消息 */
.stAlert, .stInfo, .stWarning, .stError, .stSuccess {{
    color: var(--text-primary) !important;
}}
.stInfo > div:first-child {{
    background: {'rgba(99,102,241,0.1)' if is_dark else 'rgba(99,102,241,0.06)'} !important;
    border: 1px solid {'rgba(99,102,241,0.2)' if is_dark else 'rgba(99,102,241,0.15)'} !important;
    color: var(--text-primary) !important;
}}
.stSuccess > div:first-child {{
    background: {'rgba(16,185,129,0.1)' if is_dark else 'rgba(16,185,129,0.06)'} !important;
    border: 1px solid {'rgba(16,185,129,0.2)' if is_dark else 'rgba(16,185,129,0.15)'} !important;
    color: var(--text-primary) !important;
}}
[data-testid="stMetricValue"] {{
    color: var(--primary) !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
}}
[data-testid="stMetricLabel"] p {{
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}}
/* 评测按钮修复 */
div[data-testid="stRadio"] label {{
    color: var(--text-primary) !important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] {{
    background: var(--bg-input) !important;
    border-radius: 10px !important;
    padding: 4px !important;
}}
div[data-testid="stRadio"] div[role="radio"] {{
    color: var(--text-primary) !important;
}}
/* 文件上传器 */
.stFileUploader > div {{
    color: var(--text-primary) !important;
    background: var(--bg-input) !important;
    border: 1px dashed var(--border-color) !important;
}}
/* 数字输入框 */
.stNumberInput > div > div > input {{
    background: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}}
/* ===== 亮色模式暴力覆盖（硬编码，不依赖CSS变量继承）===== */
{'/* 亮色模式：文字颜色硬编码覆盖 */' if not is_dark else '/* 深色模式：无需额外覆盖 */'}
{'''
/* 侧边栏、表单、下拉菜单文字颜色 */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] label,
.stSelectbox label,
.stSelectbox span,
.stSelectbox div,
.stTextInput label,
.stTextArea label,
.stMarkdown p,
.stMarkdown span,
.stMarkdown div:not(.stButton):not(.stChatMessage) {
    color: #2d2a24 !important;
}
/* 输入框内文字 */
.stTextInput input,
.stTextArea textarea,
.stSelectbox input,
.stSelectbox div[data-baseweb="select"] > div {
    color: #2d2a24 !important;
    background: #f0ece6 !important;
}
/* 占位符 */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #9a9490 !important;
}
/* 按钮文字保持白色 */
.stButton button, .stButton button * {
    color: #ffffff !important;
}
.stButton button[kind="secondary"] {
    color: #4f46e5 !important;
}
/* Chat消息文字 */
.stChatMessage p, .stChatMessage span {
    color: #2d2a24 !important;
}
/* 选择框、下拉菜单 — 亮色暖白 */
.stSelectbox [data-baseweb="select"] ul li {
    color: #2d2a24 !important;
    background: #ffffff !important;
}
.stSelectbox [data-baseweb="select"] ul li:hover {
    background: rgba(99,102,241,0.06) !important;
}
/* 进度条、指标卡片 — 亮色适配 */
[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
}
''' if not is_dark else ''}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 会话状态初始化
# ============================================================

def init_session_state():
    """初始化 Streamlit 会话状态"""
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    if "auto_init_done" not in st.session_state:
        st.session_state.auto_init_done = False
    if "auto_init_error" not in st.session_state:
        st.session_state.auto_init_error = ""
    if "last_activations" not in st.session_state:
        st.session_state.last_activations = {}
    if "selected_graph_node" not in st.session_state:
        st.session_state.selected_graph_node = None
    if "renaming" not in st.session_state:
        st.session_state.renaming = False

    # 多对话系统
    if "conversations" not in st.session_state:
        st.session_state.conversations = {}  # {conv_id: {"name": ..., "created_at": ..., "messages": [...]}}
    if "active_conversation" not in st.session_state:
        st.session_state.active_conversation = None
    if "conv_counter" not in st.session_state:
        st.session_state.conv_counter = 0

init_session_state()


def _ensure_agent():
    """自动初始化 Agent（仅在首次加载时运行）"""
    if st.session_state.auto_init_done:
        return
    if st.session_state.agent is not None:
        st.session_state.auto_init_done = True
        return

    with st.status("🧠 正在初始化系统...", expanded=True) as status:
        try:
            st.write("加载配置...")
            from src.agent.conversation import ConversationAgent
            st.write("创建 Agent 实例...")
            agent = ConversationAgent()
            st.write("加载持久化记忆...")
            agent._load_working_memory()
            agent._load_graph()
            stats = agent.get_memory_stats()
            st.session_state.agent = agent
            st.session_state.initialized = True
            st.session_state.auto_init_done = True

            # 检查图谱是否需要重建
            if stats['graph_stats'].get('node_count', 0) == 0 and stats['store_counts'].get('episodic', 0) > 0:
                rebuild_count = agent.rebuild_graph_from_store()
                stats = agent.get_memory_stats()
                st.write(f"🕸️ 从 {stats['store_counts'].get('episodic', 0)} 条记忆重建图谱: {rebuild_count} 节点")

            status.update(label="✅ 系统初始化成功", state="complete")
            st.write(f"已加载 {stats['store_counts'].get('episodic', 0)} 条情景记忆, "
                     f"{stats['store_counts'].get('semantic', 0)} 条语义记忆, "
                     f"{stats['graph_stats'].get('node_count', 0)} 个图谱节点")
            if stats['store_counts'].get('episodic', 0) + stats['store_counts'].get('semantic', 0) > 0:
                st.info("💡 记忆数据持久化在 ChromaDB 中，来自之前的会话。如需清理，请使用侧边栏「清空所有记忆」按钮。")
        except Exception as e:
            st.session_state.auto_init_error = str(e)
            st.session_state.auto_init_done = True
            status.update(label="⚠️ 自动初始化失败", state="error")
            st.error(f"自动初始化失败: {e}")
            st.info("请在侧边栏点击「🔄 初始化系统」手动重试")

_ensure_agent()


# ============================================================
# 多对话管理
# ============================================================

def _get_or_create_main_conversation():
    """获取或创建主对话"""
    import uuid
    from datetime import datetime, timezone

    if not st.session_state.conversations:
        conv_id = str(uuid.uuid4())[:8]
        st.session_state.conversations[conv_id] = {
            "name": "对话 1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "messages": [],
        }
        st.session_state.active_conversation = conv_id
        st.session_state.conv_counter = 1
    elif st.session_state.active_conversation is None:
        st.session_state.active_conversation = list(st.session_state.conversations.keys())[0]

    conv = st.session_state.conversations.get(st.session_state.active_conversation)
    if conv is not None:
        st.session_state.messages = conv["messages"]
    return st.session_state.active_conversation


def _create_conversation(name: str = None) -> str:
    """创建新对话"""
    import uuid
    from datetime import datetime, timezone

    st.session_state.conv_counter += 1
    conv_id = str(uuid.uuid4())[:8]
    st.session_state.conversations[conv_id] = {
        "name": name or f"对话 {st.session_state.conv_counter}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "messages": [],
    }
    return conv_id


def _switch_conversation(conv_id: str):
    """切换对话"""
    if st.session_state.active_conversation and st.session_state.active_conversation in st.session_state.conversations:
        st.session_state.conversations[st.session_state.active_conversation]["messages"] = st.session_state.messages

    if conv_id in st.session_state.conversations:
        st.session_state.active_conversation = conv_id
        st.session_state.messages = st.session_state.conversations[conv_id]["messages"]


def _delete_conversation(conv_id: str):
    """删除对话及关联的记忆和图谱节点"""
    if len(st.session_state.conversations) <= 1:
        return

    # 同步删除持久化记忆和图谱节点
    if st.session_state.initialized and st.session_state.agent:
        try:
            st.session_state.agent.delete_conversation_memories(conv_id)
        except Exception as e:
            st.warning(f"⚠️ 删除记忆时出错: {e}")

    if conv_id in st.session_state.conversations:
        del st.session_state.conversations[conv_id]

    if st.session_state.active_conversation == conv_id:
        first_conv = list(st.session_state.conversations.keys())[0]
        st.session_state.active_conversation = first_conv
        st.session_state.messages = st.session_state.conversations[first_conv]["messages"]


_get_or_create_main_conversation()


# ============================================================
# Plotly 图表工具函数
# ============================================================

def create_radar_chart(scores_list: list[dict], names: list[str] = None,
                        theme: str = "dark") -> Optional[object]:
    """创建5信号雷达图

    Args:
        scores_list: 每个元素是 {"sim": 0.5, "recency": 0.8, "importance": 0.6, "graph_act": 0.3, "bm25": 0.4}
        names: 每条结果的标签列表
        theme: "dark" 或 "light"，控制文字颜色
    """
    try:
        import plotly.graph_objects as go

        is_dark = theme == "dark"
        text_color = '#f1f5f9' if is_dark else '#292524'
        tick_color = '#a8a29e' if is_dark else '#57534e'

        categories = ['语义相似度', '时间衰减', '重要性', '图激活', 'BM25关键词']
        keys = ['sim', 'recency', 'importance', 'graph_act', 'bm25']
        colors = ['#78716c', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b']

        fig = go.Figure()

        names = names or [f"结果{i+1}" for i in range(len(scores_list))]

        for i, scores in enumerate(scores_list):
            values = [scores.get(k, 0) for k in keys]
            values.append(values[0])  # 闭合雷达图

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor=f'rgba({int(colors[i % len(colors)][1:3], 16)}, {int(colors[i % len(colors)][3:5], 16)}, {int(colors[i % len(colors)][5:7], 16)}, 0.15)',
                line=dict(color=colors[i % len(colors)], width=2),
                name=names[i],
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(color=tick_color, size=10)),
                angularaxis=dict(tickfont=dict(color=text_color, size=11)),
                bgcolor='rgba(0,0,0,0)',
            ),
            showlegend=True,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=text_color),
            margin=dict(l=40, r=40, t=30, b=30),
            height=350,
        )
        return fig
    except ImportError:
        return None


def create_forgetting_curve_chart(tau: float = 14, stability: float = 1.0, recall_count: int = 0,
                                   boost_factor: float = 0.3, threshold: float = 0.1,
                                   theme: str = "dark") -> Optional[object]:
    """创建遗忘曲线动态折线图

    展示 R = exp(-Δt / (τ * S)) 随时间变化
    """
    try:
        import plotly.graph_objects as go
        import numpy as np

        # 计算强化后的稳定性
        boosted_s = 1.0 * (1 + boost_factor * recall_count)
        s = max(stability, boosted_s)

        days = np.linspace(0, 60, 200)
        r = np.exp(-days / (tau * s))

        fig = go.Figure()

        # 主曲线
        fig.add_trace(go.Scatter(
            x=days, y=r,
            mode='lines',
            name=f'R值 (τ={tau}, S={s:.2f})',
            line=dict(color='#78716c', width=3),
            fill='tozeroy',
            fillcolor='rgba(59, 130, 246, 0.1)',
        ))

        # 归档阈值线
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"归档阈值 R={threshold}",
            annotation=dict(font=dict(color="#ef4444", size=11)),
        )

        # 半衰期标注
        half_life = tau * s * np.log(2)
        fig.add_vline(
            x=half_life,
            line_dash="dot",
            line_color="#f59e0b",
            annotation_text=f"半衰期={half_life:.1f}天",
            annotation=dict(font=dict(color="#f59e0b", size=11)),
        )

        is_dark = theme == "dark"
        text_color = '#f1f5f9' if is_dark else '#292524'
        tick_color = '#a8a29e' if is_dark else '#57534e'
        grid_color = 'rgba(59,130,246,0.1)' if is_dark else 'rgba(59,130,246,0.15)'
        plot_bg = 'rgba(17,24,39,0.5)' if is_dark else 'rgba(241,245,249,0.5)'

        fig.update_layout(
            title=dict(text='艾宾浩斯遗忘曲线 R = exp(-Δt / τ·S)', font=dict(color=text_color, size=14)),
            xaxis=dict(title='天数 (Δt)', color=tick_color, gridcolor=grid_color),
            yaxis=dict(title='可提取度 R', range=[0, 1.05], color=tick_color, gridcolor=grid_color),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor=plot_bg,
            font=dict(color=text_color),
            margin=dict(l=50, r=30, t=50, b=40),
            height=300,
        )
        return fig
    except ImportError:
        return None


def create_ablation_heatmap(results: list, theme: str = "dark") -> Optional[object]:
    """创建消融实验热力图"""
    try:
        import plotly.graph_objects as go

        if not results:
            return None

        is_dark = theme == "dark"
        text_color = '#f1f5f9' if is_dark else '#292524'
        tick_color = '#a8a29e' if is_dark else '#57534e'
        plot_bg = 'rgba(17,24,39,0.5)' if is_dark else 'rgba(241,245,249,0.5)'

        configs = [m.method_name.replace("ablation_", "") for m in results]
        metrics = ['recall_at_1', 'recall_at_5', 'recall_at_10', 'mrr', 'ndcg_at_5', 'ndcg_at_10']
        metric_labels = ['R@1', 'R@5', 'R@10', 'MRR', 'NDCG@5', 'NDCG@10']

        z = [[getattr(m, metric, 0) for metric in metrics] for m in results]

        fig = go.Figure(data=go.Heatmap(
            z=z,
            x=metric_labels,
            y=configs,
            colorscale='Blues' if is_dark else 'Blues',
            text=[[f'{v:.3f}' for v in row] for row in z],
            texttemplate='%{text}',
            textfont=dict(color='white', size=12),
            hovertemplate='%{y} × %{x}: %{z:.4f}<extra></extra>',
        ))

        fig.update_layout(
            title=dict(text='消融实验热力图', font=dict(color=text_color, size=14)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor=plot_bg,
            font=dict(color=text_color),
            xaxis=dict(tickfont=dict(color=tick_color)),
            yaxis=dict(tickfont=dict(color=tick_color)),
            margin=dict(l=100, r=30, t=50, b=40),
            height=max(300, len(configs) * 50),
        )
        return fig
    except ImportError:
        return None


def render_neural_graph(graph, store, activations: dict = None, filter_nodes: list = None, theme: str = "dark") -> None:
    """渲染D3.js交互式神经网络可视化

    Args:
        graph: MemoryGraph 实例
        store: MemoryStore 实例
        activations: BFS激活值字典 {node_id: activation_value}
        filter_nodes: 仅显示这些节点（None=全部显示）
        theme: "dark" 或 "light"，控制图谱背景色
    """
    if graph is None or store is None:
        st.warning("⚠️ 图谱或记忆存储未初始化")
        return

    activations = activations or {}
    filter_set = set(filter_nodes) if filter_nodes else None

    # 构建图数据
    nodes_data = []
    for node_id in graph.G.nodes():
        if filter_set and node_id not in filter_set:
            continue
        entry = store.get(node_id)
        node_info = {
            "id": node_id,
            "label": (entry.content[:20] + "...") if entry and entry.content else node_id,
            "content": entry.content if entry and entry.content else node_id,
            "layer": entry.layer if entry else "episodic",
            "importance": entry.importance if entry else 5,
            "timestamp": entry.timestamp if entry else "",
            "recall_count": entry.recall_count if entry else 0,
            "retrievability": entry.retrievability if entry else 1.0,
            "stability": entry.stability if entry else 1.0,
        }
        nodes_data.append(node_info)

    edges_data = []
    for u, v, data in graph.G.edges(data=True):
        edges_data.append({
            "source": u,
            "target": v,
            "relation": data.get("relation", "related"),
            "weight": data.get("weight", 1.0),
        })

    graph_json = json.dumps({"nodes": nodes_data, "edges": edges_data}, ensure_ascii=False)
    activations_json = json.dumps(activations, ensure_ascii=False)

    # 读取HTML模板并注入数据
    html_path = PROJECT_ROOT / "frontend" / "neural_graph.html"
    if html_path.exists():
        with open(html_path, "r", encoding="utf-8") as f:
            html_template = f.read()

        # 替换数据占位符
        html_content = html_template.replace("__GRAPH_DATA__", graph_json)
        html_content = html_content.replace("__ACTIVATIONS__", activations_json)
        html_content = html_content.replace("__THEME__", theme)

        # 加边框让图谱在亮色下不融合背景
        theme_border = "rgba(0,0,0,0.08)" if theme == "light" else "rgba(255,255,255,0.08)"
        graph_style = f"border: 1px solid {theme_border}; border-radius: 12px; overflow: hidden; background: {'#faf8f5' if theme == 'light' else '#0c0a09'};"
        st.markdown(f'<div style="{graph_style}">', unsafe_allow_html=True)
        st.components.v1.html(html_content, height=650, scrolling=False)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("neural_graph.html 模板未找到")


# ============================================================
# 侧边栏：系统状态与参数
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="font-size:0.78rem;color:var(--text-muted);padding:6px 8px;margin-bottom:8px;border:1px solid var(--border-color);border-radius:8px;text-align:center;">
    🧠 <strong>Agent Memory System</strong><br>
    AI 助手 + 长期记忆系统<br>
    <span style="font-size:0.7rem;">支持多对话 · 记忆持久化 · 五信号检索</span>
    </div>
    """, unsafe_allow_html=True)

    st.header("⚙️ 系统控制")

    # 主题切换
    st.subheader("🎨 主题")
    theme_col1, theme_col2 = st.columns(2)
    with theme_col1:
        if st.button("🌙 深色", use_container_width=True,
                      type="secondary" if theme == "light" else "primary"):
            st.session_state.theme = "dark"
            st.rerun()
    with theme_col2:
        if st.button("☀️ 亮色", use_container_width=True,
                      type="secondary" if theme == "dark" else "primary"):
            st.session_state.theme = "light"
            st.rerun()

    st.divider()

    # 多对话管理（美化版）
    st.subheader("💬 对话管理")
    st.markdown('<div style="font-size:0.75rem;color:var(--text-muted);margin-bottom:6px;">每个对话拥有独立的记忆空间</div>', unsafe_allow_html=True)

    conv_names = []
    conv_ids = list(st.session_state.conversations.keys())
    for cid in conv_ids:
        c = st.session_state.conversations[cid]
        msg_count = len(c["messages"]) // 2
        is_active = " 🟢" if cid == st.session_state.active_conversation else ""
        conv_names.append(f"{c['name']}{is_active} ({msg_count}轮)")

    current_idx = conv_ids.index(st.session_state.active_conversation) if st.session_state.active_conversation in conv_ids else 0

    # 对话切换卡片
    selected_idx = st.selectbox(
        "切换对话",
        options=range(len(conv_ids)),
        format_func=lambda i: conv_names[i] if i < len(conv_names) else "?",
        index=current_idx,
        label_visibility="collapsed",
    )
    if conv_ids[selected_idx] != st.session_state.active_conversation:
        _switch_conversation(conv_ids[selected_idx])
        st.rerun()

    # 操作按钮：纵向堆叠，每个一行
    if st.button("➕ 新建对话", use_container_width=True):
        new_id = _create_conversation()
        _switch_conversation(new_id)
        st.rerun()
    if st.button("✏️ 重命名", use_container_width=True, help="重命名当前对话"):
        st.session_state.renaming = True
    if len(conv_ids) > 1:
        if st.button("🗑️ 删除", use_container_width=True, type="secondary",
                     help="删除当前对话及其记忆"):
            _delete_conversation(st.session_state.active_conversation)
            st.rerun()

    # 重命名对话框（点击后弹出）
    if st.session_state.get("renaming"):
        new_name = st.text_input("新名称", value=st.session_state.conversations[st.session_state.active_conversation]["name"],
                                 key="rename_input")
        col_ok, col_cancel = st.columns(2)
        with col_ok:
            if st.button("✅ 确认", use_container_width=True):
                st.session_state.conversations[st.session_state.active_conversation]["name"] = new_name
                st.session_state.renaming = False
                st.rerun()
        with col_cancel:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.renaming = False
                st.rerun()

    st.divider()

    # 连接状态
    st.subheader("🔄 连接状态")
    # 环境诊断信息（合并自 start.py）
    with st.expander("🔍 环境诊断", expanded=False):
        env_ok = True
        # 检查 .env
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            from dotenv import load_dotenv
            load_dotenv(env_file)
            api_key = os.getenv("HUAWEI_API_KEY", "")
            if api_key and not api_key.startswith("your_"):
                st.markdown(f"✅ API Key 已配置 (长度: {len(api_key)})")
            else:
                st.markdown("❌ API Key 未配置")
                env_ok = False
        else:
            st.markdown("❌ .env 文件不存在")
            env_ok = False
        # 检查依赖
        for mod_name in ["chromadb", "networkx", "httpx", "streamlit", "sentence_transformers"]:
            try:
                __import__(mod_name)
            except ImportError:
                st.markdown(f"❌ 缺少依赖: {mod_name}")
                env_ok = False
        if env_ok:
            st.markdown("✅ 环境配置正常")

    if st.button("🔄 初始化系统"):
        st.markdown('<div class="loading-banner">🧠 正在初始化系统... 首次加载BGE-M3模型约需15秒</div>', unsafe_allow_html=True)
        with st.spinner("正在初始化..."):
            try:
                from src.agent.conversation import ConversationAgent
                st.session_state.agent = ConversationAgent()
                # 加载持久化的工作记忆
                st.session_state.agent._load_working_memory()
                stats = st.session_state.agent.get_memory_stats()
                # 检查图谱是否需要重建
                if stats['graph_stats'].get('node_count', 0) == 0 and stats['store_counts'].get('episodic', 0) > 0:
                    rebuild_count = st.session_state.agent.rebuild_graph_from_store()
                    stats = st.session_state.agent.get_memory_stats()
                    st.success(f"🕸️ 已从记忆重建图谱: {rebuild_count} 节点")
                st.session_state.initialized = True
                st.success("✅ 系统初始化成功！")
                st.json(stats)
                st.rerun()
            except Exception as e:
                st.error(f"❌ 初始化失败: {e}")

    # 权重调节
    st.subheader("🎛️ 检索权重")
    st.markdown('<div class="param-hint">💡 五个权重控制检索时各信号的贡献比例，总和应为1.0</div>', unsafe_allow_html=True)

    alpha = st.slider("α 语义相似度", 0.0, 1.0, 0.30, 0.05, help="控制语义匹配的贡献")
    beta = st.slider("β 时间衰减", 0.0, 1.0, 0.20, 0.05, help="控制时间新鲜度的贡献")
    gamma = st.slider("γ 重要性", 0.0, 1.0, 0.15, 0.05, help="控制重要性加权的贡献")
    delta = st.slider("δ 图激活", 0.0, 1.0, 0.15, 0.05, help="控制图关联激活的贡献")
    epsilon = st.slider("ε BM25关键词", 0.0, 1.0, 0.20, 0.05, help="控制关键词精确匹配的贡献")

    total_w = alpha + beta + gamma + delta + epsilon
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"⚠️ 权重总和 = {total_w:.2f}（建议 = 1.0）")

    # 消融开关
    st.subheader("🔬 消融开关")
    st.markdown('<div class="param-hint">💡 逐个关闭信号可观察各信号对检索质量的贡献</div>', unsafe_allow_html=True)
    enable_semantic = st.checkbox("✅ 语义信号", value=True)
    enable_recency = st.checkbox("✅ 时间信号", value=True)
    enable_importance = st.checkbox("✅ 重要性信号", value=True)
    enable_graph = st.checkbox("✅ 图激活信号", value=True)
    enable_bm25 = st.checkbox("✅ BM25关键词信号", value=True)

    # 系统状态仪表盘（紧凑显示）
    if st.session_state.initialized and st.session_state.agent:
        st.subheader("📊 系统状态")
        stats = st.session_state.agent.get_memory_stats()
        ep_count = stats["store_counts"].get("episodic", 0)
        sem_count = stats["store_counts"].get("semantic", 0)
        node_count = stats["graph_stats"].get("node_count", 0)
        edge_count = stats["graph_stats"].get("edge_count", 0)
        total_mem = ep_count + sem_count

        # 状态指示
        if total_mem > 0:
            st.markdown(f'<span class="status-badge green">● 运行中 — {total_mem} 条记忆</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="status-badge yellow">● 待机 — 暂无记忆</span>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="status-dashboard">
            <div class="sd-row">
                <span class="sd-label">🧠 情景记忆</span>
                <span class="sd-value">{ep_count}</span>
            </div>
            <div class="sd-row">
                <span class="sd-label">📚 语义记忆</span>
                <span class="sd-value">{sem_count}</span>
            </div>
            <div class="sd-row">
                <span class="sd-label">🕸️ 图谱节点</span>
                <span class="sd-value">{node_count}</span>
            </div>
            <div class="sd-row">
                <span class="sd-label">🔗 图谱边数</span>
                <span class="sd-value">{edge_count}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 记忆填充率（进度条）
        max_capacity = 200
        fill_pct = min(100, int(total_mem / max_capacity * 100))
        st.markdown(f"""
        <div style="font-size:0.7rem;color:var(--text-muted);margin-bottom:2px;">记忆容量使用率</div>
        <div class="progress-bar-bg">
            <div class="progress-bar-fill" style="width:{fill_pct}%;"></div>
        </div>
        <div style="font-size:0.65rem;color:var(--text-muted);text-align:right;">{total_mem}/{max_capacity}</div>
        """, unsafe_allow_html=True)

        # 持久化状态指示器
        st.markdown('<div class="divider-decorated">持久化存储</div>', unsafe_allow_html=True)
        from pathlib import Path
        data_dir = PROJECT_ROOT / "data"
        chroma_ok = (data_dir / "chroma" / "chroma.sqlite3").exists()
        graph_ok = (data_dir / "memory_graph.json").exists()
        wm_ok = (data_dir / "working_memory.json").exists()
        chroma_size = sum(f.stat().st_size for f in (data_dir / "chroma").rglob("*") if f.is_file()) / 1024 if (data_dir / "chroma").exists() else 0
        st.markdown(f"""
        <div class="status-dashboard">
            <div class="sd-row"><span class="sd-label">ChromaDB</span><span class="sd-value">{'✅' if chroma_ok else '❌'} {chroma_size:.0f}KB</span></div>
            <div class="sd-row"><span class="sd-label">记忆图谱</span><span class="sd-value">{'✅' if graph_ok else '❌'}</span></div>
            <div class="sd-row"><span class="sd-label">工作记忆</span><span class="sd-value">{'✅' if wm_ok else '❌'}</span></div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        st.subheader("🗑️ 数据管理")
        if st.button("🗑️ 清空对话历史", use_container_width=True, type="secondary"):
            st.session_state.agent.clear_conversation()
            st.session_state.messages = []
            if st.session_state.active_conversation in st.session_state.conversations:
                st.session_state.conversations[st.session_state.active_conversation]["messages"] = []
            st.success("对话历史已清空")
            st.rerun()
        if st.button("⚠️ 清空所有记忆", use_container_width=True, type="secondary"):
            st.session_state.agent.clear_all_memories()
            st.session_state.messages = []
            st.success("所有记忆已清空")
            st.rerun()


# ============================================================
# 主页面：多 Tab 布局
# ============================================================

st.markdown('<div class="main-header">🧠 Agent Memory System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">面向长期交互的 LLM 智能体记忆系统 — 交互式演示</div>', unsafe_allow_html=True)

# 系统状态仪表盘（仅在初始化后显示）
if st.session_state.initialized and st.session_state.agent:
    try:
        stats = st.session_state.agent.get_memory_stats()
        ep_count = stats["store_counts"].get("episodic", 0)
        sem_count = stats["store_counts"].get("semantic", 0)
        node_count = stats["graph_stats"].get("node_count", 0)
        edge_count = stats["graph_stats"].get("edge_count", 0)
        total_mem = ep_count + sem_count

        col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
        col_s1.metric("💬 情景记忆", ep_count, help="每次对话自动保存的情景记忆")
        col_s2.metric("🧠 语义记忆", sem_count, help="经蒸馏提取的长期语义知识")
        col_s3.metric("🕸️ 图谱节点", node_count, help="记忆图谱中的节点数")
        col_s4.metric("🔗 图谱边", edge_count, help="记忆之间的关联边数")
        col_s5.metric("📊 总记忆", total_mem, help="系统存储的总记忆条目数")

        # 记忆健康度进度条
        health_pct = min(100, int(total_mem / 50 * 100)) if total_mem > 0 else 0
        st.markdown(f"""
        <div style="font-size:0.75rem;color:var(--text-secondary);margin:-8px 0 12px 0;text-align:center;">
        记忆健康度 <span style="font-weight:600;color:var(--primary);">{'🟢' if health_pct < 80 else '🟡' if health_pct < 95 else '🔴'} {health_pct}%</span>
        — 系统运行正常，共 {len(st.session_state.conversations)} 个会话
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        pass  # 静默失败，不影响主界面

tab_chat, tab_memory, tab_search, tab_graph, tab_eval = st.tabs([
    "💬 对话", "🧠 记忆库", "🔍 检索", "🕸️ 图谱", "📊 评测"
])


# ============================================================
# Tab 1: 对话交互
# ============================================================

with tab_chat:
    st.header("💬 对话交互")
    st.caption("模拟与 AI 助手的对话，观察记忆如何被自动创建和利用")

    # 对话控制按钮
    if st.session_state.initialized and st.session_state.agent and st.session_state.messages:
        chat_col1, chat_col2 = st.columns([6, 1])
        with chat_col2:
            if st.button("🗑️ 清空对话", use_container_width=True, type="secondary"):
                st.session_state.messages = []
                if st.session_state.active_conversation in st.session_state.conversations:
                    st.session_state.conversations[st.session_state.active_conversation]["messages"] = []
                st.rerun()

    if not (st.session_state.initialized and st.session_state.agent):
        st.markdown("""
        <div class="welcome-card">
            <div class="welcome-icon">🧠</div>
            <h2>欢迎使用 Agent Memory System</h2>
            <p>一个具备长期记忆能力的 AI 助手系统。它能记住你之前说过的话，
            在后续对话中自然引用，无需重复。</p>
        </div>
        """, unsafe_allow_html=True)

        # 功能引导卡片
        st.markdown("""
        <div class="feature-grid">
            <div class="feature-card">
                <div class="fc-icon">💬</div>
                <div class="fc-title">智能对话</div>
                <div class="fc-desc">与 AI 交谈，记忆自动保存</div>
            </div>
            <div class="feature-card">
                <div class="fc-icon">🧠</div>
                <div class="fc-title">记忆存储</div>
                <div class="fc-desc">情景+语义双层记忆架构</div>
            </div>
            <div class="feature-card">
                <div class="fc-icon">🔍</div>
                <div class="fc-title">五信号检索</div>
                <div class="fc-desc">语义+时间+重要性+图+BM25</div>
            </div>
            <div class="feature-card">
                <div class="fc-icon">🕸️</div>
                <div class="fc-title">记忆图谱</div>
                <div class="fc-desc">交互式神经网络可视化</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.auto_init_error:
            st.error(f"⚠️ 自动初始化失败: {st.session_state.auto_init_error}")
            st.info("👈 请在侧边栏点击「🔄 初始化系统」手动重试")
        else:
            st.info("👈 请在侧边栏点击「🔄 初始化系统」开始使用")

        # 对话示例提示
        st.markdown("""
        <div style="margin-top:16px;padding:12px 16px;border:1px dashed var(--border-color);border-radius:10px;max-width:600px;margin-left:auto;margin-right:auto;">
            <div style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:8px;text-align:center;">
            💡 初始化后，试着聊这些话题来体验记忆系统：
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center;">
                <span style="background:var(--card-bg);padding:4px 12px;border-radius:12px;font-size:0.8rem;border:1px solid var(--border-color);">🎯 我的目标是考上211研究生</span>
                <span style="background:var(--card-bg);padding:4px 12px;border-radius:12px;font-size:0.8rem;border:1px solid var(--border-color);">📚 我每天背50个单词</span>
                <span style="background:var(--card-bg);padding:4px 12px;border-radius:12px;font-size:0.8rem;border:1px solid var(--border-color);">🔢 计算 256*64 等于多少</span>
                <span style="background:var(--card-bg);padding:4px 12px;border-radius:12px;font-size:0.8rem;border:1px solid var(--border-color);">🌤 北京天气怎么样</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # 系统已初始化，显示正常的对话界面（无横幅）
        pass

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # 显示记忆引用标签
            if msg["role"] == "assistant" and "referenced_memories" in msg:
                refs = msg["referenced_memories"]
                if refs:
                    ref_tags = " ".join([f'<span class="memory-ref-tag">📚 {mid}</span>' for mid in refs[:5]])
                    st.markdown(f'<div style="margin-top:4px">{ref_tags}</div>', unsafe_allow_html=True)

    # 输入框
    if prompt := st.chat_input("输入你的消息..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        # 同步到当前对话
        if st.session_state.active_conversation in st.session_state.conversations:
            st.session_state.conversations[st.session_state.active_conversation]["messages"] = st.session_state.messages
        with st.chat_message("user"):
            st.markdown(prompt)

        if st.session_state.initialized and st.session_state.agent:
            with st.chat_message("assistant"):
                with st.spinner("🤔 思考中（含记忆检索+工具调用+LLM生成）..."):
                    try:
                        result = st.session_state.agent.turn_sync(prompt, conversation_id=st.session_state.active_conversation or "")
                        response = result.response

                        if not response:
                            st.error("⚠️ LLM 返回为空，请检查 API Key 和网络连接")
                        else:
                            st.markdown(response)

                        # 显示工具调用（如果有）
                        referenced_ids = []
                        if result.tool_calls:
                            with st.expander(f"🔧 工具调用 ({len(result.tool_calls)} 次)"):
                                for tc in result.tool_calls:
                                    st.markdown(f"""
                                    <div class="memory-card" style="margin:4px 0;padding:10px 14px;">
                                        <div style="display:flex;gap:8px;align-items:center;">
                                            <span class="status-badge blue">🔧 {tc['action']}</span>
                                            <code style="font-size:0.8rem;color:var(--text-secondary);">{tc['input'][:60]}</code>
                                        </div>
                                        <div style="font-size:0.8rem;color:var(--text-secondary);margin-top:4px;">
                                            📊 {tc['result'][:100]}
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)

                        # 显示推理过程
                        if result.reasoning_trace:
                            with st.expander("💭 推理过程"):
                                st.text(result.reasoning_trace[:1000])

                        # 显示检索到的记忆
                        if result.retrieved_memories:
                            with st.expander(f"📚 检索到 {len(result.retrieved_memories)} 条相关记忆"):
                                for mem in result.retrieved_memories:
                                    st.info(
                                        f"**[{mem['id']}]** 相关性={mem['score']:.3f}\n\n"
                                        f"{mem['content']}"
                                    )
                                    referenced_ids.append(mem['id'])

                        # 记忆引用标签
                        if referenced_ids:
                            ref_tags = " ".join([f'<span class="memory-ref-tag">📚 {mid}</span>' for mid in referenced_ids[:5]])
                            st.markdown(f'<div style="margin-top:4px">{ref_tags}</div>', unsafe_allow_html=True)

                        # 元信息
                        st.caption(
                            f"⏱️ {result.latency_ms:.0f}ms | "
                            f"🪙 {result.tokens_used} tokens | "
                            f"📝 写入 {len(result.written_memory_ids)} 条记忆"
                            f"{' | 🔧 ' + str(len(result.tool_calls)) + ' 次工具调用' if result.tool_calls else ''}"
                        )

                    except Exception as e:
                        response = f"⚠️ 处理出错: {str(e)}"
                        st.error(response)
                        referenced_ids = []

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response if response else "(空回复)",
                    "referenced_memories": referenced_ids,
                })
                # 同步到当前对话
                if st.session_state.active_conversation in st.session_state.conversations:
                    st.session_state.conversations[st.session_state.active_conversation]["messages"] = st.session_state.messages
                # 持久化工作记忆
                if st.session_state.agent:
                    st.session_state.agent._save_working_memory()
        else:
            st.warning("⚠️ 请先在侧边栏点击「初始化系统」")


# ============================================================
# Tab 2: 记忆浏览
# ============================================================

with tab_memory:
    st.header("🧠 记忆库浏览")
    st.caption("查看系统中存储的所有记忆条目 — 按对话和层级筛选")
    st.markdown("""
    <div style="font-size:0.85rem;color:var(--text-secondary);padding:8px 12px;margin-bottom:8px;border:1px solid var(--border-color);border-radius:8px;">
    <strong>📖 概念说明：情景记忆 vs 语义记忆</strong><br>
    🟦 <strong>情景记忆（Episodic）</strong>：记录具体事件，如"我早上6点起床背单词"<br>
    🟧 <strong>语义记忆（Semantic）</strong>：储存事实和知识，如"考研需要复习英语、数学、政治"<br>
    情景记忆会随时间遗忘（艾宾浩斯曲线），而语义记忆更稳定。
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.initialized and st.session_state.agent:
        agent = st.session_state.agent

        # 对话筛选
        col_conv_filter, col_layer_filter = st.columns(2)
        with col_conv_filter:
            conv_filter_opts = {"全部对话": "all", "📊 基准测试": "benchmark"}
            for cid, cdata in st.session_state.conversations.items():
                conv_filter_opts[cdata["name"]] = cid
            conv_filter_sel = st.selectbox(
                "筛选对话",
                options=list(conv_filter_opts.keys()),
                index=0,
            )
            selected_conv_id = conv_filter_opts[conv_filter_sel]

        with col_layer_filter:
            layer_filter = st.selectbox(
                "筛选层级",
                options=["全部", "episodic", "semantic"],
                format_func=lambda x: {"全部": "全部", "episodic": "情景记忆", "semantic": "语义记忆"}[x],
            )

        layer_arg = None if layer_filter == "全部" else layer_filter
        all_memories = agent._get_store().get_all_active(layer=layer_arg)

        # 按对话过滤
        if selected_conv_id == "benchmark":
            memories = [m for m in all_memories if "conv:benchmark" in m.tags]
        elif selected_conv_id != "all":
            conv_tag = f"conv:{selected_conv_id}"
            memories = [m for m in all_memories if conv_tag in m.tags]
        else:
            memories = all_memories

        # 关键词搜索
        search_query = st.text_input("🔍 搜索记忆内容", placeholder="输入关键词搜索...", label_visibility="collapsed")
        if search_query:
            search_results = agent._get_store().search_by_keywords(search_query, layer=layer_arg)
            # 再按对话过滤
            if selected_conv_id != "all":
                conv_tag = f"conv:{selected_conv_id}"
                search_results = [m for m in search_results if conv_tag in m.tags]
            memories = search_results

        # 统计指标
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("总计", len(memories))
        if memories:
            avg_imp = sum(m.importance for m in memories) / len(memories)
            avg_r = sum(m.retrievability for m in memories) / len(memories)
            forget_rate = sum(1 for m in memories if m.retrievability < 0.1) / len(memories)
            col_m2.metric("平均重要性", f"{avg_imp:.1f}")
            col_m3.metric("平均R值", f"{avg_r:.3f}")
            col_m4.metric("遗忘率", f"{forget_rate:.1%}")
            col_m5.metric("关键词数", len(agent._get_store().get_all_tags()))
        else:
            col_m2.metric("平均重要性", "-")
            col_m3.metric("平均R值", "-")
            col_m4.metric("遗忘率", "-")
            col_m5.metric("关键词数", "-")

        # 记忆分布图
        if memories:
            st.subheader("📊 记忆分布")
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                try:
                    import plotly.graph_objects as go
                    episodic_count = sum(1 for m in memories if m.layer == "episodic")
                    semantic_count = sum(1 for m in memories if m.layer == "semantic")
                    fig_pie = go.Figure(data=[go.Pie(
                        labels=['情景记忆', '语义记忆'],
                        values=[episodic_count, semantic_count],
                        marker_colors=['#06b6d4', '#f59e0b'],
                        textinfo='label+percent',
                    )])
                    _t = st.session_state.theme
                    _is_dark = _t == 'dark'
                    fig_pie.update_layout(
                        title='层级分布', height=250,
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#f1f5f9' if _is_dark else '#292524'),
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                except ImportError:
                    pass

            with col_chart2:
                try:
                    import plotly.graph_objects as go
                    importances = [m.importance for m in memories]
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(
                        x=importances,
                        nbinsx=10,
                        marker_color='#8b5cf6',
                        xbins=dict(start=1, end=10, size=1),
                    ))
                    _t = st.session_state.theme
                    _is_dark = _t == 'dark'
                    fig_hist.update_layout(
                        title='重要性分布', height=250,
                        xaxis_title='重要性 (1-10)', yaxis_title='数量',
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(17,24,39,0.5)' if _is_dark else 'rgba(241,245,249,0.5)',
                        font=dict(color='#f1f5f9' if _is_dark else '#292524'),
                        xaxis=dict(tickfont=dict(color='#a8a29e' if _is_dark else '#57534e')),
                        yaxis=dict(tickfont=dict(color='#a8a29e' if _is_dark else '#57534e')),
                        margin=dict(l=40, r=20, t=40, b=30),
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)
                except ImportError:
                    pass

        # 遗忘曲线图
        st.subheader("📉 遗忘曲线")
        col_fc1, col_fc2 = st.columns([1, 2])
        with col_fc1:
            tau_input = st.number_input("τ 半衰期(天)", value=14.0, min_value=1.0, max_value=100.0)
            s_input = st.number_input("S 稳定性", value=1.0, min_value=0.1, max_value=10.0)
            n_input = st.number_input("召回次数", value=0, min_value=0, max_value=20)
        with col_fc2:
            fig_fc = create_forgetting_curve_chart(tau=tau_input, stability=s_input, recall_count=n_input, theme=st.session_state.theme)
            if fig_fc:
                st.plotly_chart(fig_fc, use_container_width=True)

        # 时间线图
        if memories:
            st.subheader("📅 记忆时间线")
            try:
                import plotly.graph_objects as go
                from datetime import datetime
                from collections import Counter
                timestamps = []
                for m in memories:
                    try:
                        ts = datetime.fromisoformat(m.timestamp)
                        timestamps.append(ts.date())
                    except (ValueError, TypeError):
                        pass
                if timestamps:
                    date_counts = Counter(timestamps)
                    dates = sorted(date_counts.keys())
                    counts = [date_counts[d] for d in dates]
                    fig_timeline = go.Figure()
                    fig_timeline.add_trace(go.Scatter(
                        x=dates, y=counts,
                        mode='lines+markers',
                        fill='tozeroy',
                        line=dict(color='#78716c', width=2),
                        marker=dict(size=6),
                    ))
                    _t = st.session_state.theme
                    _is_dark = _t == 'dark'
                    fig_timeline.update_layout(
                        title='记忆创建时间线', height=250,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(17,24,39,0.5)' if _is_dark else 'rgba(241,245,249,0.5)',
                        font=dict(color='#f1f5f9' if _is_dark else '#292524'),
                        xaxis=dict(tickfont=dict(color='#a8a29e' if _is_dark else '#57534e')),
                        yaxis=dict(tickfont=dict(color='#a8a29e' if _is_dark else '#57534e'), title='新增记忆数'),
                        margin=dict(l=40, r=20, t=40, b=30),
                    )
                    st.plotly_chart(fig_timeline, use_container_width=True)
            except (ImportError, ValueError):
                pass

        # 标签云
        if memories and not search_query:
            st.subheader("🏷️ 标签云")
            all_tags = agent._get_store().get_all_tags()
            if all_tags:
                max_count = max(all_tags.values())
                tag_html = ""
                for tag, count in sorted(all_tags.items(), key=lambda x: x[1], reverse=True):
                    size = 0.78 + (count / max_count) * 0.5
                    opacity = 0.5 + (count / max_count) * 0.5
                    tag_html += f'<span class="tag-chip" style="font-size:{size:.1f}rem;opacity:{opacity:.2f};">{tag} <span style="color:var(--text-muted);font-size:0.7rem;">({count})</span></span> '
                st.markdown(f'<div style="padding:8px;line-height:2.2;">{tag_html}</div>', unsafe_allow_html=True)

        # 导出/导入操作
        st.subheader("💾 数据操作")
        col_exp1, col_exp2, col_exp3 = st.columns(3)
        with col_exp1:
            if st.button("📤 导出记忆 (JSON)", use_container_width=True, type="secondary"):
                filepath = agent.export_memories()
                st.success(f"✅ 已导出到: {filepath}")
                with open(filepath, "r", encoding="utf-8") as f:
                    st.download_button("📥 下载导出文件", data=f.read(),
                                       file_name=Path(filepath).name, mime="application/json")
        with col_exp2:
            uploaded_file = st.file_uploader("📥 导入记忆 (JSON)", type=["json"], label_visibility="collapsed")
            if uploaded_file is not None:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="w", encoding="utf-8") as tmp:
                    tmp.write(uploaded_file.getvalue().decode("utf-8"))
                    tmp_path = tmp.name
                count = agent.import_memories(tmp_path)
                os.unlink(tmp_path)
                st.success(f"✅ 已导入 {count} 条记忆")
                st.rerun()
        with col_exp3:
            if st.button("🗑️ 清空所有记忆", use_container_width=True, type="secondary"):
                agent.clear_all_memories()
                st.success("所有记忆已清空")
                st.rerun()

        # 记忆卡片列表
        st.subheader("📋 记忆列表")
        for i, entry in enumerate(memories):
            layer_class = entry.layer or "episodic"
            importance_stars = "⭐" * min(10, round(entry.importance))
            layer_names = {"episodic": "情景", "semantic": "语义"}
            layer_label = layer_names.get(entry.layer, entry.layer)

            st.markdown(f"""
            <div class="memory-card {layer_class}">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div style="flex:1;">
                        <strong style="color:var(--primary);font-size:0.8rem;">[{entry.id}]</strong>
                        <span style="color:var(--text-primary);margin-left:8px;">{entry.content[:120]}{'...' if len(entry.content)>120 else ''}</span>
                    </div>
                    <div style="text-align:right;flex-shrink:0;margin-left:12px;">
                        <div style="font-size:0.75rem;color:var(--accent-amber);">{importance_stars}</div>
                        <div style="font-size:0.7rem;color:var(--text-secondary);">{layer_label}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"详情 #{i+1}"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.text(f"创建时间: {entry.timestamp}")
                    st.text(f"最后召回: {entry.last_recalled}")
                    st.text(f"召回次数: {entry.recall_count}")
                with col_b:
                    st.text(f"稳定性(S): {entry.stability:.2f}")
                    st.text(f"可提取度(R): {entry.retrievability:.3f}")
                    st.text(f"关键词: {', '.join(entry.keywords[:5]) if entry.keywords else '无'}")
                    st.text(f"标签: {', '.join(entry.tags)}")
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🧠</div>
            <div class="empty-title">请先初始化系统</div>
            <div class="empty-desc">在侧边栏点击「🔄 初始化系统」后即可查看记忆库。</div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# Tab 3: 检索演示
# ============================================================

with tab_search:
    st.header("🔍 混合检索演示")
    st.caption("输入查询，观察五信号加权检索的过程和结果")
    st.markdown("""
    <div style="font-size:0.85rem;color:var(--text-secondary);padding:8px 12px;margin-bottom:8px;border:1px solid var(--border-color);border-radius:8px;">
    <strong>🧠 五信号混合检索公式：</strong><br>
    score = <span style="color:#3b82f6;">α·语义相似度</span> + <span style="color:#8b5cf6;">β·时间衰减</span> + <span style="color:#06b6d4;">γ·重要性</span> + <span style="color:#10b981;">δ·图激活</span> + <span style="color:#f59e0b;">ε·BM25关键词</span><br>
    🔵 语义 = BGE-M3 向量匹配 | 🟣 时间 = 艾宾浩斯R值 | 🟢 图 = 记忆关联网络 | 🟡 BM25 = 关键词精确匹配
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.initialized and st.session_state.agent:
        query = st.text_input("输入查询:", placeholder="例如: 我之前说过什么目标？")

        if st.button("🔍 执行检索", type="primary"):
            if query.strip():
                retriever = st.session_state.agent._get_retriever()

                # 更新权重
                retriever.alpha = alpha
                retriever.beta = beta
                retriever.gamma = gamma
                retriever.delta = delta
                retriever.epsilon = epsilon
                retriever.enable_semantic = enable_semantic
                retriever.enable_recency = enable_recency
                retriever.enable_importance = enable_importance
                retriever.enable_graph_activation = enable_graph
                retriever.enable_bm25 = enable_bm25

                with st.spinner("检索中..."):
                    results = retriever.retrieve(query, final_k=10)

                if results:
                    # 雷达图
                    st.subheader("🎯 5信号雷达图")
                    scores_for_radar = []
                    names_for_radar = []
                    for i, r in enumerate(results[:5]):
                        scores_for_radar.append({
                            "sim": r.score_sim,
                            "recency": r.score_recency,
                            "importance": r.score_importance,
                            "graph_act": r.score_graph_act,
                            "bm25": r.score_bm25,
                        })
                        names_for_radar.append(f"#{i+1} ({r.final_score:.3f})")

                    fig_radar = create_radar_chart(scores_for_radar, names_for_radar, theme=st.session_state.theme)
                    if fig_radar:
                        st.plotly_chart(fig_radar, use_container_width=True)

                    # 检索结果详情
                    st.subheader("📋 检索结果")
                    for i, r in enumerate(results, 1):
                        with st.expander(f"结果 #{i} (总分: {r.final_score:.3f})"):
                            cols = st.columns(5)
                            cols[0].metric("语义 sim", f"{r.score_sim:.3f}")
                            cols[1].metric("时间 rec", f"{r.score_recency:.3f}")
                            cols[2].metric("重要性 imp", f"{r.score_importance:.3f}")
                            cols[3].metric("图激活 act", f"{r.score_graph_act:.3f}")
                            cols[4].metric("BM25关键词", f"{r.score_bm25:.3f}")

                            # 高亮关键词
                            content_display = r.content
                            if retriever._bm25 and query:
                                query_tokens = retriever._bm25._tokenize(query)
                                for token in query_tokens:
                                    if len(token) > 1:
                                        content_display = content_display.replace(token, f'<mark>{token}</mark>')
                            st.markdown(content_display, unsafe_allow_html=True)
                            st.caption(
                                f"ID: {r.memory_id} | 层级: {r.layer} | "
                                f"天数: {r.days_since_recall:.1f}d | 跳数: {r.graph_hops}"
                            )

                    # 可解释性输出
                    with st.expander("📋 检索解释"):
                        explanation = retriever.explain(query, n_results=5)
                        st.text(explanation)
                else:
                    st.markdown("""
                    <div class="empty-state">
                        <div class="empty-icon">🔍</div>
                        <div class="empty-title">未找到相关记忆</div>
                        <div class="empty-desc">系统中暂无与查询匹配的记忆。请先在「💬 对话」Tab中发送消息产生记忆后再来检索。</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">🔎</div>
                <div class="empty-title">准备检索</div>
                <div class="empty-desc">输入查询词后点击「执行检索」按钮，系统将使用五信号混合检索算法查找相关记忆。</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔍</div>
            <div class="empty-title">请先初始化系统</div>
            <div class="empty-desc">在侧边栏点击「🔄 初始化系统」后即可使用检索功能。</div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# Tab 4: 图谱可视化 (D3.js 交互式神经网络)
# ============================================================

with tab_graph:
    st.header("🕸️ 记忆图谱可视化")
    st.caption("交互式神经网络 — 每个节点代表一条记忆，连线代表记忆之间的关联")
    st.markdown('<div class="param-hint">💡 拖拽节点移动 | 滚轮缩放 | 双击触发BFS激活扩散</div>', unsafe_allow_html=True)

    if st.session_state.initialized and st.session_state.agent:
        graph = st.session_state.agent._get_graph()
        stats = graph.get_graph_stats()
        store = st.session_state.agent._get_store()

        # 对话筛选
        graph_conv_opts = {"全部节点": "all", "当前对话": "active", "📊 基准测试": "benchmark"}
        for cid, cdata in st.session_state.conversations.items():
            graph_conv_opts[cdata["name"]] = cid
        conv_filter_sel = st.selectbox("筛选对话", options=list(graph_conv_opts.keys()), index=0)
        selected_conv_id = graph_conv_opts[conv_filter_sel]

        # 筛选节点
        all_nodes = list(graph.G.nodes())
        if selected_conv_id == "benchmark":
            nodes = []
            for nid in all_nodes:
                entry = store.get(nid)
                if entry and "conv:benchmark" in entry.tags:
                    nodes.append(nid)
        elif selected_conv_id == "active" and st.session_state.active_conversation:
            conv_tag = f"conv:{st.session_state.active_conversation}"
            nodes = []
            for nid in all_nodes:
                entry = store.get(nid)
                if entry and conv_tag in entry.tags:
                    nodes.append(nid)
        elif selected_conv_id == "all":
            nodes = all_nodes
        else:
            conv_tag = f"conv:{selected_conv_id}"
            nodes = []
            for nid in all_nodes:
                entry = store.get(nid)
                if entry and conv_tag in entry.tags:
                    nodes.append(nid)

        # 统计信息（仅当前对话）
        filtered_stats = {
            "node_count": len(nodes),
            "edge_count": sum(1 for u, v in graph.G.edges() if u in nodes and v in nodes),
        }

        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("节点数", filtered_stats["node_count"])
        col_b.metric("边数", filtered_stats["edge_count"])
        col_c.metric("总节点数", stats["node_count"])
        col_d.metric("总边数", stats["edge_count"])

        if nodes:
            # BFS 激活扩散控制
            col_left, col_right = st.columns([1, 3])
            with col_left:
                start_node = st.selectbox("起始节点", options=nodes, format_func=lambda x: f"{x[:8]}...{(store.get(x).content[:20] if store.get(x) else '')}")
                max_hops = st.slider("扩散深度", 1, 5, 3, help="BFS最大跳数")
                decay = st.slider("衰减因子", 0.1, 1.0, 0.6, 0.05, help="每跳激活值衰减倍数")

                if st.button("▶️ 运行 BFS 激活扩散", type="primary"):
                    activations = graph.bfs_activate(start_node, max_hops=max_hops, decay=decay)
                    st.session_state.last_activations = activations

                    # 显示激活值分布
                    st.subheader("📊 激活值分布")
                    sorted_act = sorted(activations.items(), key=lambda x: x[1], reverse=True)
                    for nid, act_val in sorted_act[:10]:
                        bar_width = int(act_val * 20)
                        bar = "█" * bar_width + "░" * (20 - bar_width)
                        st.text(f"{nid[:8]}: {bar} {act_val:.4f}")

            with col_right:
                # 渲染D3.js交互式神经网络
                activations = st.session_state.get('last_activations', {})
                render_neural_graph(graph, store, activations, filter_nodes=nodes, theme=st.session_state.theme)
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">🕸️</div>
                <div class="empty-title">图谱为空</div>
                <div class="empty-desc">还没有记忆节点。请先在「💬 对话」Tab中发送消息，系统会自动创建记忆并构建图谱关联。</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🕸️</div>
            <div class="empty-title">请先初始化系统</div>
            <div class="empty-desc">在侧边栏点击「🔄 初始化系统」后即可查看记忆图谱。</div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# Tab 5: 评测面板
# ============================================================

with tab_eval:
    st.header("📊 评测面板")
    st.caption("运行 LLM 裁判评估或基准测试")
    st.markdown('<div class="param-hint">💡 LLM裁判=让LLM评判检索质量；基准测试=在标准数据集上跑指标；消融实验=逐个关闭信号对比性能</div>', unsafe_allow_html=True)

    eval_type = st.radio("选择评测类型", ["LLM 裁判", "基准测试", "消融实验"])

    if eval_type == "LLM 裁判":
        st.subheader("🧑‍⚖️ LLM 裁判评估")
        st.info("**工作原理**：你输入一个查询 → 系统自动从记忆中检索相关内容 → LLM 作为裁判对每条检索结果的相关性评分（1~5分）")
        st.markdown("""
        <div style="font-size:0.85rem;color:var(--text-secondary);padding:8px 12px;margin-bottom:8px;border:1px solid var(--border-color);border-radius:8px;">
        <strong>评分标准：</strong><br>
        🟢 <strong>5分</strong> 完全相关 — 记忆直接回答查询<br>
        🟡 <strong>3-4分</strong> 部分相关 — 记忆与查询有关联<br>
        🔴 <strong>1-2分</strong> 弱相关/不相关 — 记忆与查询无关
        </div>
        """, unsafe_allow_html=True)

        test_query = st.text_input(
            "输入查询（将自动检索相关记忆进行评判）:",
            value="用户的目标院校是什么？",
            placeholder="例如: 用户的考研目标是什么？",
        )

        if st.button("🏆 运行裁判", type="primary"):
            if not test_query.strip():
                st.warning("请输入查询")
            else:
                with st.spinner("正在检索并评判..."):
                    from src.evaluation.judge import LLMJudge
                    import asyncio
                    import concurrent.futures
                    agent = st.session_state.agent
                    if agent:
                        # 自动检索
                        retriever = agent._get_retriever()
                        results = retriever.retrieve(test_query, final_k=5)

                        if not results:
                            st.warning("未检索到相关记忆，请先对话产生记忆后再评测")
                        else:
                            judge = LLMJudge(llm_client=agent._get_llm())
                            st.markdown(f"**检索到 {len(results)} 条记忆，正在逐条评判...**")

                            # 并发评判所有记忆（避免 asyncio.run 在已有事件循环中报错）
                            judge_results = []
                            def _run_judge():
                                async def _judge_all():
                                    tasks = [
                                        judge.judge_single(query=test_query, memory_content=r.content)
                                        for r in results
                                    ]
                                    return await asyncio.gather(*tasks)
                                new_loop = asyncio.new_event_loop()
                                asyncio.set_event_loop(new_loop)
                                try:
                                    return new_loop.run_until_complete(_judge_all())
                                finally:
                                    new_loop.close()
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                                judged_list = pool.submit(_run_judge).result()
                            judge_results = list(zip(results, judged_list))

                            # 显示结果
                            st.subheader("📋 评判结果")
                            avg_score = sum(jr.relevance_score for _, jr in judge_results) / len(judge_results)
                            st.metric("平均相关性得分", f"{avg_score:.1f} / 5.0")

                            # 下载裁判结果
                            judge_data = [{
                                "query": test_query,
                                "memory_content": jr.memory_content,
                                "relevance_score": jr.relevance_score,
                                "reasoning": jr.reasoning,
                            } for _, jr in judge_results]
                            st.download_button(
                                label="📥 下载裁判结果 (JSON)",
                                data=json.dumps(judge_data, ensure_ascii=False, indent=2),
                                file_name="judge_results.json",
                                mime="application/json",
                                type="secondary",
                            )

                            for i, (retrieved, judged) in enumerate(judge_results, 1):
                                score_color = "#10b981" if judged.relevance_score >= 4 else "#f59e0b" if judged.relevance_score >= 3 else "#ef4444"
                                st.markdown(f"""
                                <div class="memory-card">
                                    <div style="display:flex;justify-content:space-between;align-items:center;">
                                        <div><strong>#{i}</strong> {retrieved.content[:80]}</div>
                                        <div style="font-size:1.2rem;font-weight:700;color:{score_color};">
                                            {judged.relevance_score:.0f}/5
                                        </div>
                                    </div>
                                    <div style="font-size:0.8rem;color:var(--text-secondary);margin-top:4px;">
                                        💬 {judged.reasoning}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                    else:
                        st.error("请先初始化系统")

    elif eval_type == "基准测试":
        st.subheader("📋 基准测试")

        # 显示数据集信息
        st.markdown("""
        <div style="font-size:0.85rem;color:var(--text-secondary);padding:8px 12px;margin-bottom:8px;border:1px solid var(--border-color);border-radius:8px;">
        <strong>📊 内置数据集</strong>：builtin（8条）/ extended（10条）覆盖考研、编程、生活、技术等多场景<br>\n        <strong>评测指标</strong>：Recall@K、MRR、NDCG、Token效率、平均延迟<br>\n        💡 支持上传自定义 JSONL 数据集（每行一条 {"sample_id":"","query":"","ground_truth_ids":[],"difficulty":""}）
        </div>
        """, unsafe_allow_html=True)

        dataset_options = ["builtin (内置测试数据, 8条样本)", "extended (扩展测试数据, 10条样本)"]
        dataset_display = st.selectbox("选择数据集", dataset_options)
        _dataset_map = {"builtin (内置测试数据, 8条样本)": "builtin", "extended (扩展测试数据, 10条样本)": "extended"}
        _dataset_actual = _dataset_map.get(dataset_display, "builtin")

        # 上传自定义数据集
        uploaded_benchmark = st.file_uploader("📤 或上传自定义数据集 (JSONL)", type=["jsonl"], label_visibility="collapsed")
        if uploaded_benchmark is not None:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl", mode="wb") as tmp:
                tmp.write(uploaded_benchmark.getvalue())
                tmp_path = tmp.name
            from src.evaluation.benchmark import QuerySample
            custom_samples = []
            for line in open(tmp_path, "r", encoding="utf-8"):
                line = line.strip()
                if line:
                    import json as _j
                    obj = _j.loads(line)
                    custom_samples.append(QuerySample(
                        sample_id=obj.get("sample_id", f"custom_{len(custom_samples)}"),
                        query=obj.get("query", ""),
                        ground_truth_ids=obj.get("ground_truth_ids", []),
                        difficulty=obj.get("difficulty", "medium"),
                    ))
            os.unlink(tmp_path)
            if custom_samples:
                st.session_state.custom_benchmark = custom_samples
                st.success(f"✅ 已加载 {len(custom_samples)} 条自定义测试样本")
            else:
                st.warning("⚠️ 数据集为空")

        if st.button("🚀 运行基准测试", type="primary"):
            with st.spinner("运行评测中..."):
                from src.evaluation.benchmark import BenchmarkRunner
                agent = st.session_state.agent
                if agent:
                    runner = BenchmarkRunner()
                    custom_samples = st.session_state.get("custom_benchmark")
                    if custom_samples:
                        metrics = runner.run_benchmark(
                            retriever=agent._get_retriever(),
                            dataset_name="custom",
                            samples=custom_samples,
                        )
                    else:
                        metrics = runner.run_benchmark(
                            retriever=agent._get_retriever(),
                            dataset_name=_dataset_actual,
                        )

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Recall@1", f"{metrics.recall_at_1:.3f}")
                    c2.metric("MRR", f"{metrics.mrr:.3f}")
                    c3.metric("NDCG@10", f"{metrics.ndcg_at_10:.3f}")

                    c4, c5, c6 = st.columns(3)
                    c4.metric("Recall@5", f"{metrics.recall_at_5:.3f}")
                    c5.metric("NDCG@5", f"{metrics.ndcg_at_5:.3f}")
                    c6.metric("Avg Latency", f"{metrics.avg_latency_ms:.0f}ms")

                    c7, c8, c9 = st.columns(3)
                    c7.metric("Recall@10", f"{metrics.recall_at_10:.3f}")
                    c8.metric("NDCG@10", f"{metrics.ndcg_at_10:.3f}")
                    c9.metric("Token Eff", f"{metrics.token_efficiency:.0f} tok/recall")

                    st.json(metrics.to_dict())

                    # 下载结果按钮
                    import json as _json
                    result_json = _json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2)
                    st.download_button(
                        label="📥 下载结果 (JSON)",
                        data=result_json,
                        file_name=f"benchmark_{metrics.method_name}_{metrics.timestamp[:10]}.json",
                        mime="application/json",
                        type="secondary",
                    )

                    # 可视化图表
                    st.subheader("📈 指标可视化")
                    try:
                        import plotly.graph_objects as go
                        metric_names = ['R@1', 'R@5', 'R@10', 'MRR', 'NDCG@5', 'NDCG@10']
                        metric_values = [
                            metrics.recall_at_1, metrics.recall_at_5, metrics.recall_at_10,
                            metrics.mrr, metrics.ndcg_at_5, metrics.ndcg_at_10,
                        ]
                        fig_bench = go.Figure()
                        colors = ['#78716c', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b', '#ef4444']
                        fig_bench.add_trace(go.Bar(
                            x=metric_names, y=metric_values,
                            marker_color=colors,
                            text=[f'{v:.3f}' for v in metric_values],
                            textposition='outside',
                        ))
                        _t = st.session_state.theme
                        _is_dark = _t == 'dark'
                        fig_bench.update_layout(
                            title='基准测试指标对比',
                            yaxis=dict(range=[0, 1.0], title='得分', tickfont=dict(color='#a8a29e' if _is_dark else '#57534e')),
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(17,24,39,0.5)' if _is_dark else 'rgba(241,245,249,0.5)',
                            font=dict(color='#f1f5f9' if _is_dark else '#292524'),
                            xaxis=dict(tickfont=dict(color='#a8a29e' if _is_dark else '#57534e')),
                        )
                        st.plotly_chart(fig_bench, use_container_width=True)
                    except ImportError:
                        pass

                    # 分析文本
                    best_metric = max(metric_values)
                    worst_metric = min(metric_values)
                    best_name = metric_names[metric_values.index(best_metric)]
                    worst_name = metric_names[metric_values.index(worst_metric)]
                    if metrics.total_queries > 0:
                        st.info(f"📊 **分析**: 最佳指标为 **{best_name}={best_metric:.3f}**，"
                                f"最弱指标为 **{worst_name}={worst_metric:.3f}**。"
                                f"共测试 {metrics.total_queries} 个查询，平均延迟 {metrics.avg_latency_ms:.0f}ms。"
                                f"{'检索系统表现良好' if best_metric > 0.5 else '检索系统有待改进，建议调整权重或检查记忆数据'}。")
                else:
                    st.error("请先初始化系统")

    elif eval_type == "消融实验":
        st.subheader("🔬 消融实验")
        st.markdown('<div class="param-hint">💡 逐个关闭五信号，对比各配置下的Recall/MRR等指标，证明每个信号都有贡献</div>', unsafe_allow_html=True)

        if st.button("🧪 运行完整消融实验", type="primary"):
            with st.spinner("消融实验可能需要较长时间..."):
                from src.evaluation.benchmark import BenchmarkRunner
                agent = st.session_state.agent
                if agent:
                    runner = BenchmarkRunner()
                    results = runner.run_ablation_study(
                        retriever=agent._get_retriever(),
                    )

                    # 热力图
                    fig_heatmap = create_ablation_heatmap(results, theme=st.session_state.theme)
                    if fig_heatmap:
                        st.plotly_chart(fig_heatmap, use_container_width=True)

                    # 数据表
                    import pandas as pd
                    df = pd.DataFrame([{
                        "配置": m.method_name.replace("ablation_", ""),
                        "R@1": m.recall_at_1,
                        "R@5": m.recall_at_5,
                        "R@10": m.recall_at_10,
                        "MRR": m.mrr,
                        "NDCG@5": m.ndcg_at_5,
                        "NDCG@10": m.ndcg_at_10,
                    } for m in results])
                    st.dataframe(df, use_container_width=True)

                    # 下载消融结果
                    csv_data = df.to_csv(index=False)
                    st.download_button(
                        label="📥 下载消融对比 (CSV)",
                        data=csv_data,
                        file_name="ablation_comparison.csv",
                        mime="text/csv",
                        type="secondary",
                    )

                    # 分析
                    if len(results) >= 2:
                        full_metrics = results[0]  # full 配置
                        worst_metrics = min(results[1:], key=lambda m: m.mrr)  # 最差配置
                        st.info(f"📊 **分析**: 完整配置 MRR={full_metrics.mrr:.3f}，"
                                f"最差配置为 {worst_metrics.method_name.replace('ablation_','')} MRR={worst_metrics.mrr:.3f}，"
                                f"差距 {full_metrics.mrr - worst_metrics.mrr:.3f}。"
                                f"{'各信号均有贡献' if full_metrics.mrr > worst_metrics.mrr else '信号贡献不明显，建议检查权重配置'}。")
                else:
                    st.error("请先初始化系统")