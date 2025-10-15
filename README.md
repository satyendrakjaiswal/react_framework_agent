# ReAct Framework Demo

A demonstration of the ReAct (Reasoning and Acting) framework using LangChain, Google Gemini, and Tavily Search.

## What is ReAct?

ReAct is a framework that enables Large Language Models to:
1. **Think** - Reason about the problem
2. **Act** - Use available tools
3. **Observe** - Process tool outputs
4. **Repeat** - Continue until task completion

## Features

- **Multi-hop reasoning** - Can answer complex questions requiring multiple search steps
- **Date awareness** - Knows the current date for time-sensitive queries
- **Error handling** - Gracefully handles API failures and rate limits
- **Verbose output** - Shows the agent's thought process step by step

## Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ReActFrameworkDemo
   ```

2. **Create virtual environment**
   ```bash
   python -m venv reactenv
   reactenv\Scripts\activate  # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   copy .env.example .env
   ```
   
   Then edit `.env` and add your API keys:
   - **Google API Key**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - **Tavily API Key**: Get from [Tavily](https://tavily.com/)

5. **Run the demo**
   ```bash
   python main.py
   ```

## How It Works

1. **Agent Creation** (`agent_creator.py`):
   - Initializes Google Gemini LLM
   - Sets up Tavily search tool with retry logic
   - Creates date awareness tool
   - Uses standard ReAct prompt template from LangChain Hub

2. **ReAct Loop Process**:
   ```
   Question: [User's question]
   Thought: [Agent's reasoning]
   Action: [Tool to use]
   Action Input: [Input for the tool]
   Observation: [Tool's output]
   ... (repeats until solved)
   Thought: I now know the final answer
   Final Answer: [Agent's response]
   ```

3. **Example Flow**:
   - User asks: "Who is the current captain of cricket Asia Cup 2025 final winner team?"
   - Agent checks current date
   - Agent searches for Asia Cup 2025 results
   - Agent searches for team captain information
   - Agent provides final answer

## Architecture

```
main.py
├── agent_creator.py
│   ├── Google Gemini LLM
│   ├── Tavily Search Tool (with retry logic)
│   ├── Current Date Tool
│   └── ReAct Prompt Template
└── requirements.txt
```

## Customization

- **Change the question**: Modify `user_question` in `main.py`
- **Add more tools**: Extend the `tools` list in `agent_creator.py`
- **Adjust retry logic**: Modify the retry parameters in the search function
- **Use different LLM**: Replace `ChatGoogleGenerativeAI` with another LLM

## Technologies Used

- **LangChain**: Agent framework and prompt management
- **Google Gemini**: Large Language Model
- **Tavily**: AI-optimized search API
- **Python**: Core programming language

## License

MIT License