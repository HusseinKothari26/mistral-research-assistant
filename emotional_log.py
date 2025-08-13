import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, Annotated, Literal

#----------------------------------------------------------------------------------------
# Load API key from .env
load_dotenv()

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise ValueError("OPENROUTER_API_KEY not set in .env file")

# Set up the LLM for OpenRouter
llm = ChatOpenAI(
    temperature=0.0,
    model="deepseek/deepseek-chat-v3-0324:free", #google/gemma-3n-e2b-it:free",
    openai_api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",  # Point to OpenRouter endpoint
    default_headers={
        "HTTP-Referer": "http://localhost",  # Optional, but OpenRouter may require this
        "X-Title": "LangGraph App",          # Optional, for OpenRouter analytics
    }
)
#----------------------------------------------------------------------------------------

# Pydantic model to classify messages
# This model will help in determining if the message requires an Emotional (Therapist) or
# Logical response from the AI
# It uses a Literal type to restrict the message_type to either "user" or "assistant"
# This is useful for type checking and ensuring that the message type is correctly classified
#----------------------------------------------------------------------------------------
class MessageClassifier(BaseModel):
    message_type: Literal["user", "assistant"] = Field(
        ...,
        description="Classify if the message requires an Emotional (Therapist) or Logical response."
    )

# Define the state type
class State(TypedDict):
    messages: Annotated[list, add_messages]
    messages_type: str | None

#----------------------------------------------------------------------------------------
# Initialize the state graph
# This graph will manage the conversation state and flow
#----------------------------------------------------------------------------------------
graph_builder = StateGraph(State)

def classify_message(state: State):
    """
    Classify the message type based on the content of the messages.
    This function will update the state with the message type.
    """
    last_messages = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)

    # Invoke the LLM with the current messages
    result = classifier_llm.invoke(
        [
            {
                "role": "system",
                "content": """Classify the user message as either:
                - 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems
                - 'logical': if it asks for facts, information, logical analysis, or practical solutions
                """                         
            },
            {
                "role": "user", 
                "content": last_messages.content
            }
        ])
    
    return {"message_type": result.message_type}

def router(state: State):
    """
    Router function to determine the next step based on the message type.
    This function will invoke the LLM with the appropriate messages.
    """
    message_type = state.get("messages_type", "logical")
    if message_type == "emotional":
        return {"next":"therapist"}
    return {"next":"logical"}

   
    

def therapist_agent(state:State):
    """
    Therapist agent function to handle emotional responses.
    This function will process the messages and return an emotional response.
    """
    last_message = state["messages"][-1]

    message = [
        {
            "role":"system",
            "content":"""You are a compassionate therapist. Focus on the emotional aspects of the user's message.
                        Show empathy, validate their feelings, and help them process their emotions.
                        Ask thoughtful questions to help them explore their feelings more deeply.
                        Avoid giving logical solutions unless explicitly asked."""

        },
        {
            "role":"user",
            "content":last_message.content  
        }
    ]
    
    reply=llm.invoke(message)

    return {"messages": [ {"role":"assistant","content":reply.content}]}



   

    

def logical_agent(state: State):
    """
    Logical agent function to handle logical responses.
    This function will process the messages and return a logical response.
    """
    last_message = state["messages"][-1]

    message = [
        {
            "role":"system",
            "content":"""You are a purely logical assistant. Focus only on facts and information.
            Provide clear, concise answers based on logic and evidence.
            Do not address emotions or provide emotional support.
            Be direct and straightforward in your responses."""

        },
        {
            "role":"user",
            "content":last_message.content  
        }
    ]
    
    reply=llm.invoke(message)

    return {"messages": [ {"role":"assistant","content":reply.content}]}


#----------------------------------------------------------------------------------------
# Add nodes and edges to the graph
# This part defines the flow of the conversation and how the messages are processed
#----------------------------------------------------------------------------------------
graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)      

graph_builder.add_edge(START,"classifier")
graph_builder.add_edge("classifier","router")

graph_builder.add_conditional_edges(
    "router", 
    lambda state: state.get("next"),
    {"therapist": "therapist", "logical":"logical"}

)

graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)
graph = graph_builder.compile() 


#-----------------------------------------------------------------------------------------
# Example usage of the graph
# This part can be used to interact with the chatbot
#-----------------------------------------------------------------------------------------

def run_chatbot():
    state = {"messages": [], "message_type": None}

    while True:
        user_input = input("Message: ")
        if user_input == "exit":
            print("Bye")
            break

        state["messages"] = state.get("messages", []) + [
            {"role": "user", "content": user_input}
        ]

        state = graph.invoke(state)

        if state.get("messages") and len(state["messages"]) > 0:
            last_message = state["messages"][-1]
            print(f"Assistant: {last_message.content}")


if __name__ == "__main__":
    run_chatbot()

