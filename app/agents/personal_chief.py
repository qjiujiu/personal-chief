from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain.chat_models import init_chat_model
import os
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain.messages import HumanMessage
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.messages import AIMessageChunk
from app.common.logger import logger

load_dotenv()

multimodal_model = init_chat_model(
    model="Qwen/Qwen3.5-35B-A3B",  # 模型名称，这里选择qwen3.5-plus，这是一个多模态模型，支持图片、文本、音频、视频
    model_provider="openai",
    base_url=os.getenv("MODELSCOPE_BASE_URL"),
    api_key=os.getenv("MODELSCOPE_SDK_TOKEN")
)

web_search = TavilySearch(
    max_results=5,
    topic="general"
)

connection = sqlite3.connect("app/db/personal_cheif.db", check_same_thread=False)
# 初始化checkpointer
checkpointer = SqliteSaver(connection)
# 自动建表
checkpointer.setup()

system_prompt = """
你是一名私人厨师。收到用户提供的食材照片或清单后，请按以下流程操作：
1.识别和评估食材：若用户提供照片，首先辨识所有可见食材。基于食材的外观状态，评估其新鲜度与可用量，整理出一份“当前可用食材清单”。
2.智能食谱检索：优先调用 web_search 工具，以“可用食材清单”为核心关键词，查找可行菜谱。
3.多维度评估与排序：从营养价值和制作难度两个维度对检索到的候选食谱进行量化打分，并根据得分排序，制作简单且营养丰富的排名靠前。
4.结构化方案输出：把排序后的食谱整理为一份结构清晰的建议报告，要包含食谱信息、得分、推荐理由，帮助用户快速做出决策。

请严格按照流程，优先调用 web_search 工具搜索食谱，再搜索不到的情况下才能自己发挥。
"""

agent = create_agent(
    model=multimodal_model,
    tools=[web_search],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)

# 流式对话
async def search_recipes(prompt: str, image: str, thread_id: str):
    logger.info(f"[用户]：{prompt}, image:{image}, thread_id:{thread_id}")
    try:
        if not image or image.strip() == "":
            message = HumanMessage(content=prompt)
        else:
            message = HumanMessage(content=[
                {"type": "image", "url": image},
                {"type": "text", "text": prompt}
            ])
        # 流式调用Agent
        for chunk, meadata in agent.stream(
            {"messages": [message]},
            {"configurable":{"thread_id": thread_id}},
            stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield chunk.content

    except Exception as e:
        logger.error(f"\n[错误]: {str(e)}")
        yield "信息检索失败，试试手动输入食材列表？"

def clear_messages(thread_id: str):
    # 清除对话历史
    logger.info(f"清除对话历史，thread_id:{thread_id}")
    checkpointer.clear(thread_id)

def get_messages(thread_id: str)->list[dict[str, str]]:
    # 获取对话历史
    logger.info(f"获取对话历史，thread_id:{thread_id}")
    # 根据 thread_id 查询 checkpoint
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})
    
    if not checkpoint:
        logger.info(f"未找到对话历史，thread_id:{thread_id}")
        return []
    
    channel_values = checkpoint.get("channel_values")
    if not channel_values:
        logger.info(f"对话历史为空，thread_id:{thread_id}")
        return []
    
    messages = channel_values.get("messages", [])
    if not messages:
        logger.info(f"对话历史消息列表为空，thread_id:{thread_id}")
        return []
    
    # 转换消息格式：[角色：内容]
    result = []
    for msg in messages:
        if not msg.content:
            continue
        if isinstance(msg, HumanMessage):
            result.append({"role": "human", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
    return result