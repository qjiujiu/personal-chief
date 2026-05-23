# AI 私厨（Personal Chief）

基于 **LangChain + LangGraph** 构建的 AI 私人厨师智能体，支持多模态食材识别、Web 食谱检索、对话记忆与流式回复。

## 项目结构

```
├── app/                          # 后端应用（FastAPI）
│   ├── agents/
│   │   ├── personal_chief.py     # AI 私厨智能体（生产版，含轨迹记忆）
│   │   └── personal_chief_v1.py  # AI 私厨智能体（LangGraph CLI 部署版）
│   ├── api/
│   │   └── v1/
│   │       ├── chat.py           # 对话 API（流式、历史记录、清空）
│   │       └── oss.py            # 阿里云 OSS 预签名上传 API
│   ├── common/
│   │   └── logger.py             # 日志配置
│   ├── models/
│   │   └── schemas.py            # Pydantic 数据模型
│   ├── db/                       # SQLite 对话记忆数据库
│   ├── static/                   # 前端静态资源（Next.js SPA）
│   └── main.py                   # FastAPI 入口
├── Langchain入门/                 # LangChain 学习笔记（Jupyter Notebook）
│   ├── hello.ipynb               # 模型 API 调用入门
│   ├── messages.ipynb            # 消息类型（SystemMessage / HumanMessage / AIMessage）
│   ├── tools.ipynb               # 工具定义与 Tavily 搜索
│   ├── memory.ipynb              # 短期记忆（内存 / SQLite）
│   ├── SystemPrompt.ipynb        # SystemPrompt 设置
│   └── 实战_AI私厨.ipynb         # 实战：AI 私厨完整演示
├── .env                          # 环境变量（API Key 等）
├── langgraph.json                 # LangGraph CLI 部署配置
├── pyproject.toml                 # 项目依赖
└── uv.lock                       # 依赖锁定文件
```

## 核心功能

### 1. AI 私厨智能体

- **多模态识别**：接收食材图片，自动识别食材种类、新鲜度与可用量
- **Web 检索**：调用 Tavily 搜索引擎，基于可用食材查找可行菜谱
- **智能评估排序**：从营养价值和制作难度两个维度对菜谱打分排序
- **结构化输出**：输出包含菜谱信息、评分、推荐理由的建议报告
- **对话记忆**：基于 LangGraph Checkpointer 存储会话历史（SQLite），支持多轮对话
- **流式回复**：支持 SSE 流式输出

### 2. 后端 API（FastAPI）

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/v1/chat/stream` | POST | 流式对话（发送消息 + 可选图片 URL） |
| `/api/v1/chat/messages` | GET | 获取指定会话的历史消息 |
| `/api/v1/chat/messages` | DELETE | 清空指定会话的历史消息 |
| `/api/v1/oss/presign` | GET | 获取阿里云 OSS 预签名上传 URL |

### 3. LangChain 入门教程

项目附带了一套完整的 LangChain 入门教程（Jupyter Notebook），覆盖：

- 模型 API 调用（兼容 OpenAI / ModelScope / DeepSeek）
- 消息类型与上下文管理
- 工具定义与 Tavily 搜索引擎集成
- Agent 会话记忆（内存存储 / SQLite 持久化）
- System Prompt 设计
- 实战：构建 AI 私厨智能体

## 快速开始

### 环境要求

- Python >= 3.11
- uv（推荐）或 pip

### 安装依赖

```bash
uv sync
```

### 配置环境变量

创建 `.env` 文件（参考已提供的 `.env` 模板）：

```env
# ModelScope（多模态模型）
MODELSCOPE_SDK_TOKEN = your_modelscope_token
MODELSCOPE_BASE_URL = https://api-inference.modelscope.cn/v1

# DeepSeek（备选模型）
DEEPSEEK_API_KEY = your_deepseek_api_key

# Tavily（Web 搜索）
TAVILY_API_KEY = your_tavily_api_key

# 阿里云 OSS（图片上传，可选）
OSS_ACCESS_KEY_ID = your_oss_access_key
OSS_ACCESS_KEY_SECRET = your_oss_secret
OSS_BUCKET = your_bucket_name
```

### 启动后端服务

```bash
uv run python -m app.main
```

服务默认运行在 `http://127.0.0.1:8001`

### 启动 LangGraph 部署（开发调试）

```bash
uv run langgraph dev
```

### 运行 Jupyter Notebook 教程

```bash
uv run jupyter notebook
```

## 技术栈

| 分类 | 组件 |
|------|------|
| AI 框架 | LangChain, LangGraph |
| 大模型 | Qwen/Qwen3.5-35B-A3B（ModelScope）, ZhipuAI/GLM-5.1, DeepSeek |
| 工具 | Tavily Search（Web 搜索） |
| 记忆 | LangGraph Checkpointer + SQLite |
| 后端 | FastAPI, Uvicorn |
| 云存储 | 阿里云 OSS |
| 前端 | Next.js（Static SPA） |
| 包管理 | uv |
