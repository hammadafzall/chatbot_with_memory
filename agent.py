import os
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

LOG_FILE = "logging.txt"

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

llm = ChatOpenAI(model="gpt-4o")
MAX_HISTORY = 5

def process(state: AgentState) -> AgentState:
    """This node will solve the request you input"""
    if len(state['messages']) > MAX_HISTORY:
        state['messages'] = state['messages'][-MAX_HISTORY:]

    response = llm.invoke(state["messages"])
    state['messages'].append(AIMessage(content=response.content))
    print(f"\nAI: {response.content}")
    # Save updated conversation to file
    save_conversation(state['messages'])
    return state

def save_conversation(messages: List[Union[HumanMessage, AIMessage]]):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for msg in messages:
            role = "Human" if isinstance(msg, HumanMessage) else "AI"
            f.write(f"{role}: {msg.content}\n")

def load_conversation() -> List[Union[HumanMessage, AIMessage]]:
    if not os.path.exists(LOG_FILE):
        return []
    messages = []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("Human: "):
                content = line[len("Human: "):].rstrip("\n")
                messages.append(HumanMessage(content=content))
            elif line.startswith("AI: "):
                content = line[len("AI: "):].rstrip("\n")
                messages.append(AIMessage(content=content))
    return messages

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()

# Load history on start
conversation_history = load_conversation()

user_input = input("Enter: ")

while user_input.lower() != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({'messages': conversation_history})
    conversation_history = result['messages']
    user_input = input("Enter: ")
