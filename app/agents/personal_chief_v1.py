'''
    使用LangSmith联调测试

    - LangChain的Agent底层是基于LangGraph实现的，而LangGraph提供了完整的后端部署功能，自带非常完善的API接口，无需我们额外处理。我们可以使用LangGraph命令行在本地部署

    - LangChain还提供了基于LangSmith的GUI控制台实现Agent的调试、监控、一键部署。在Agent中引入Simth，方便做测试和调试。
    
    注意：
    - LangGraph会自动托管Agent的记忆，因此代码中不用自己添加checkpointer！
    - LangGraph自带Restful的API接口，我们只要定义好Agent就可以，其它不用管
    
    LangGraph的依赖：uv add langgraph-cli[inmem]
    
    使用LangGraph命令本地部署Agent：uv run langgraph dev
    
'''

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain.chat_models import init_chat_model
import os
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain.messages import HumanMessage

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
)