import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, Annotated, Literal

# Load API key from .env
load_dotenv()

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise ValueError("OPENROUTER_API_KEY not set in .env file")

# Set up the LLM for OpenRouter
llm = ChatOpenAI(
    temperature=0.0,
    model="google/gemma-3n-e2b-it:free",
    openai_api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",  # Point to OpenRouter endpoint
    default_headers={
        "HTTP-Referer": "http://localhost",  # Optional, but OpenRouter may require this
        "X-Title": "LangGraph App",          # Optional, for OpenRouter analytics
    }
)

# Define the state type    
class State(TypedDict):
    messages: Annotated[list, add_messages]
    

graph_builder = StateGraph(State)

# Define the chatbot function
# This function will handle the conversation state and invoke the LLM
# It takes the current state as input and returns the updated state with the new message
def chatbot(state: State):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": messages + [response]}

# Add the chatbot node along with edges to the graph
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph
graph = graph_builder.compile() 

# Example usage of the graph
user_input = input("Enter your prompt: ")
state = graph.invoke({"messages": [{"role": "user", "content": user_input}]})

## We can print the conversation history and the last response from the AI
print(state["messages"])  # Print the conversation history
print(state["messages"][-1].content)  # Print the AI's Last response