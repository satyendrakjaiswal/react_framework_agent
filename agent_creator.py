# agent_creator.py

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.prompts import PromptTemplate
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain import hub
import os

def create_agent_executor():
    """
    Creates and returns a LangChain ReAct AgentExecutor.
    """
    # Initialize the LLM (Gemini 2.5 Flash)
    # temperature=0 ensures deterministic outputs for consistency
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # Initialize Tavily search tool
    # Check if TAVILY_API_KEY is set in environment variables
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        raise ValueError("TAVILY_API_KEY not found in environment variables. Please add it to your .env file.")
    
    # Create Tavily search tool - much more reliable than DuckDuckGo for AI agents
    search_tool = TavilySearchResults(
        max_results=5,  # Limit results to avoid overwhelming the agent
        search_depth="advanced",  # Use advanced search for better results
        include_answer=True,  # Include direct answers when available
        include_raw_content=False,  # Don't include full page content to save tokens
    )
    
    # Create a date awareness tool
    def get_current_date(query=""):
        """Returns the current date to help the agent understand what year it is."""
        from datetime import datetime
        current_date = datetime.now()
        return f"Today's date is {current_date.strftime('%B %d, %Y')} (Year: {current_date.year})"

    # Define the list of tools the agent can use
    # The name and description are crucial for the agent to decide when to use the tool
    tools = [
        Tool(
            name="CurrentDate",
            func=get_current_date,
            description="ALWAYS use this tool FIRST when answering questions about events, dates, or anything time-related. Your internal knowledge may be outdated. This tool provides the actual current date.",
        ),
        Tool(
            name="Search",
            func=search_tool.run,
            description="Search the internet for current information using Tavily - a reliable search API designed for AI agents. Use this for any factual questions, especially about recent events, sports results, or current affairs. Much more reliable than other search tools.",
        )
    ]

    # ReAct Prompt Template Summary:
    # =============================
    # The standard "hwchase17/react" template structures LLM responses in a loop:
    # 1. THINK - Reason about the problem and plan next steps
    # 2. ACT - Use available tools with specific inputs
    # 3. OBSERVE - Process and analyze tool outputs
    # 4. REPEAT - Continue until task completion
    #
    # Template Format:
    # Question: [input question]
    # Thought: [reasoning about what to do]
    # Action: [tool name from available tools]
    # Action Input: [input for the selected tool]
    # Observation: [tool output/result]
    # ... (Thought/Action/Action Input/Observation repeats as needed)
    # Thought: I now know the final answer
    # Final Answer: [final response to user]
    #
    # Benefits of using built-in template:
    # - Battle-tested across many use cases and extensively refined
    # - Maintained by LangChain team with regular updates
    # - Standardized format works consistently with agent framework
    # - Community support and documentation available
    # - Eliminates need for custom prompt engineering
    #
    # Create a custom ReAct prompt that emphasizes tool usage over assumptions
    custom_prompt = PromptTemplate.from_template("""
You are an AI assistant that MUST use tools to gather information before answering questions. 
NEVER make assumptions based on your training data alone.

IMPORTANT RULES:
1. ALWAYS use the CurrentDate tool first for any time-related questions
2. ALWAYS search for information before concluding something doesn't exist
3. Do not rely on your internal knowledge for current events or recent information

You have access to the following tools:
{tools}

Use the following format:

Question: {input}
Thought: I need to gather current information using tools before answering
Action: [tool name from {tool_names}]
Action Input: [input to the tool]
Observation: [result of the action]
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: [the final answer to the original input question]

Begin!

Question: {input}
Thought: {agent_scratchpad}
    """.strip())
    
    # Use our custom prompt instead of the standard one
    prompt = custom_prompt
    
    # DATA FLOW EXPLANATION:
    # ======================
    # 1. main.py calls: agent_executor.invoke({"input": user_question})
    # 2. AgentExecutor receives: {"input": "Who is the current CEO of..."}
    # 3. The prompt template automatically formats this as:
    #    "Question: Who is the current CEO of..."
    # 4. The template includes placeholders that get filled:
    #    - {input} -> user's question from main.py
    #    - {tools} -> list of available tools (Search tool)
    #    - {tool_names} -> names of tools ("Search")
    #    - {agent_scratchpad} -> conversation history during ReAct loop
    # 5. LLM receives the fully formatted prompt and starts ReAct cycle

    # Create the ReAct agent
    # This combines the LLM, tools, and prompt into a runnable agent
    agent = create_react_agent(llm, tools, prompt)

    # Create the Agent Executor
    # This is the runtime for the agent. verbose=True allows us to see the agent's thought process.
    # handle_parsing_errors=True prevents crashes when LLM doesn't follow exact ReAct format
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True,
        handle_parsing_errors=True
    )

    return agent_executor