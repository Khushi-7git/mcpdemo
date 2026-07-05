from mcp import ClientSession
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import asyncio

load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["mathserver.py"],
                "transport": "stdio",
            },
            "weather": {
                "url": "http://127.0.0.1:8000/mcp",
                "transport": "streamable_http",
            }
        }
    )

    model = ChatGroq(model="qwen/qwen3-32b", temperature=0)
    tools = await client.get_tools()

    agent = create_agent(model, tools=tools)

    math_response = await agent.ainvoke(
        {"messages": [HumanMessage(content="what is (3+5)*12?")]}
        
    )
    weather_response = await agent.ainvoke(
        {"messages": [HumanMessage(content="what is the weather in New York?")]}
    )
    print("maths response:", math_response['messages'][-1].content)
    print("weather response:", weather_response['messages'][-1].content)

asyncio.run(main())