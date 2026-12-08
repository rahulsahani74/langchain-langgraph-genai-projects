from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated


class ChatState(BaseModel):
    messages: Annotated[list, add_messages]


llm = ChatGroq(model="openai/gpt-oss-20b")


def chatbotNode(state: ChatState):
    res = llm.invoke(state.messages)
    return {"messages": [res]}


memory = InMemorySaver()

builder = StateGraph(ChatState)
builder.add_node("chatBot", chatbotNode)
builder.add_edge(START, "chatBot")
builder.add_edge("chatBot", END)

graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "my-bot-1"}}

while True:
    query = input("User: ")
    if query.lower() in ["quit", "exit", "bye"]:
        break

    res = graph.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config,
    )

    ans = res["messages"][-1].content
    print("AI:", ans)