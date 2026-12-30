# LangChain Workflow Hub (`langchain-workflow-hub`)

A reusable, modular Python project built with **LangChain (LCEL)**, **LangGraph**, and the **Google Gemini API**. It demonstrates a step-by-step progression from modern sequential LLM pipelines to conversational memory patterns and tool-calling AI agents.

## Implemented Workflows & Modes

1. **Modern LCEL Sequential (`chains/lcel_sequential.py`)**
   - **Practice Quiz Generator** — Generates beginner-level multiple-choice questions, then produces an answer key with detailed explanations.
   - **Idea & Summary Generator** — Brainstorms practical ideas on a topic, then synthesizes an executive summary.
2. **Chatbot Without Memory (`chains/chat_no_memory.py`)** — Stateless multi-turn chat where each prompt is independent.
3. **Chatbot With Buffer Memory (`chains/chat_buffer_memory.py`)** — Full conversation history using `RunnableWithMessageHistory` and `MessagesPlaceholder`.
4. **Chatbot With Window Memory (`chains/chat_window_memory.py`)** — Sliding window memory (`k=2` turns) that retains recent context while dropping older turns.
5. **AI Agent With Tools & Memory (`chains/agent_with_tools.py`)** — Tool-calling agent built with `create_agent` and LangGraph `InMemorySaver`, equipped with:
   - **Safe Calculator (`@tool`)** using Python's `ast` module
   - **DuckDuckGo Web Search** (`ddgs`)
   - **Wikipedia Lookup** (with custom `User-Agent` and fallback handling)

## How Modern LCEL Sequential Works

Instead of legacy `SequentialChain`, each sequential workflow uses LangChain Expression Language (LCEL) with `RunnablePassthrough()`:

```python
sequential_chain = (
    {
        "step1_output": step1_chain,
        "topic": RunnablePassthrough(),
    }
    | step2_prompt
    | llm
    | StrOutputParser()
)
```

1. **`step1_chain`** runs `step1_prompt | llm | StrOutputParser()` on the user's `topic`.
2. **`RunnablePassthrough()`** preserves the original `topic` unchanged alongside `step1_output`.
3. **`step2_prompt | llm | StrOutputParser()`** receives both `{step1_output}` and `{topic}` to generate the final output.

## Project Structure

```text
langchain-workflow-hub/
├── chains/
│   ├── __init__.py
│   ├── lcel_sequential.py      # Modern LCEL sequential chain builder
│   ├── chat_no_memory.py       # Stateless chatbot
│   ├── chat_buffer_memory.py   # Full conversation buffer memory
│   ├── chat_window_memory.py   # Sliding window memory (k=2 turns)
│   └── agent_with_tools.py     # Tool-calling agent + LangGraph InMemorySaver
├── config.py                   # Loads .env and initializes the shared Gemini LLM
├── use_cases.py                # Registry of reusable two-step prompt templates
├── main.py                     # CLI runner for Modes 1–4
├── requirements.txt            # Direct project dependencies
├── .gitignore                  # Excludes .env, .venv/, and __pycache__/
└── README.md
```

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/subhan17/langchain-workflow-hub.git
cd langchain-workflow-hub
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your Google API key
Create a `.env` file in the project root and add your key from [Google AI Studio](https://aistudio.google.com/):
```env
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

### Run the main CLI menu (Modes 1–4)
```bash
python main.py
```

### Run the Tool-Calling Agent (with Memory)
```bash
python -m chains.agent_with_tools
```

*(You can also run any individual chatbot module directly with `python -m chains.<module_name>`.)*

## Tech Stack

- **Python**
- **LangChain (`langchain`, `langchain-core`, `langchain-community`)** — `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, `RunnablePassthrough`, `RunnableWithMessageHistory`, `@tool`, `create_agent`, LCEL (`|`)
- **LangGraph** — `InMemorySaver` for short-term agent memory
- **Google Gemini API** (`gemini-3.5-flash-lite` via `langchain-google-genai`)
- **Tools:** `ddgs` (DuckDuckGo), `wikipedia`, Python `ast` calculator
- **python-dotenv** for environment variable management

## Roadmap

- [x] **Case 1:** Modern LCEL Sequential Chain (`RunnablePassthrough`)
- [x] **Case 2:** Chatbot **Without Memory** (stateless multi-turn comparison)
- [x] **Case 3:** Chatbot **With Memory** (Buffer & Window Memory)
- [x] **Case 4:** AI Agent **With Tools & Memory** (Calculator, DuckDuckGo, Wikipedia)
