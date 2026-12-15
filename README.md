# LangChain Workflow Hub (`langchain-workflow-hub`)

A reusable, modular Python project built with **LangChain (LCEL)** and the **Google Gemini API**. It demonstrates how to build clean, multi-step sequential LLM pipelines that work across multiple use cases without deprecated `LLMChain` or `SequentialChain` boilerplate.

## Built-in Use Cases

1. **Practice Quiz Generator** — Generates beginner-level multiple-choice questions, then produces an answer key with detailed explanations.
2. **Idea & Summary Generator** — Brainstorms practical ideas on a topic, then synthesizes an executive summary.

## How It Works (Modern LCEL Sequential)

Instead of legacy `SequentialChain`, each workflow uses LangChain Expression Language (LCEL) with `RunnablePassthrough()`:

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
│   └── lcel_sequential.py  # Modern LCEL sequential chain builder
├── config.py               # Loads .env and initializes the shared Gemini LLM
├── use_cases.py            # Registry of reusable two-step prompt templates
├── main.py                 # CLI runner for selecting and running use cases
├── requirements.txt        # Direct project dependencies
├── .gitignore              # Excludes .env, .venv/, and __pycache__/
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

Run the script from the project root:
```bash
python main.py
```

Select a use case (`1–3`) and enter any topic when prompted.

## Tech Stack

- **Python**
- **LangChain (`langchain-core`)** — `PromptTemplate`, `StrOutputParser`, `RunnablePassthrough`, LCEL (`|`)
- **Google Gemini API** (`gemini-3.8-flash` via `langchain-google-genai`)
- **python-dotenv** for environment variable management

## Roadmap

- [x] **Case 1:** Modern LCEL Sequential Chain (`RunnablePassthrough`)
- [ ] **Case 2:** Sequential Chain **Without Memory** (stateless multi-turn comparison)
- [ ] **Case 3:** Sequential Chain **With Memory** (`RunnableWithMessageHistory`)
- [ ] **Case 4:** Adding **Tools** for external actions