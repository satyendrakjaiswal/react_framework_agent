# main.py

import os
from dotenv import load_dotenv
from agent_creator import create_agent_executor

def main():
    """
    Main function to run the ReAct agent.
    """
    # Load environment variables from .env file
    load_dotenv()

    # Check if the Google API key is set
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in .env file. Please add it.")
    
    print("Initializing ReAct agent...")
    agent_executor = create_agent_executor()
    
    # The multi-hop question we want the agent to answer
    user_question = "Who is the current captain of cricket Asia Cup 2025 final winner team?"
    
    print(f"\nAsking the agent: '{user_question}'")
    
    # Invoke the agent with the question
    # The agent will now start the ReAct loop: Thought -> Action -> Observation -> ...
    response = agent_executor.invoke({"input": user_question})
    
    print("\n--- Agent's Final Answer ---")
    print(response["output"])
    print("--------------------------")


if __name__ == "__main__":
    main()