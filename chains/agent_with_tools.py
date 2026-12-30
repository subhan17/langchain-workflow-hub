import ast
import operator
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver
import wikipedia as wiki_lib

# 1. Custom Tool: Safe Calculator
@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression (e.g., '25 * 4 + 10' or '2 ** 8')."""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expression}")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree.body))
    except Exception as e:
        return f"Calculation error: {e}"

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for factual, historical, or biographical information."""
    try:
        wiki_lib.set_user_agent("langchain-workflow-hub/1.0 (learning-project)")
        wrapper = WikipediaAPIWrapper(top_k_results=2)
        return wrapper.run(query)
    except Exception as e:
        return f"Wikipedia lookup failed ({e}). Try using web search instead."

def _extract_text(content) -> str:
    """Handle both plain string and block-list responses from Gemini."""
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        ).strip()
    return str(content)

def run_agent_with_tools(llm):
    # 2. Built-in Tools: DuckDuckGo & Wikipedia
    web_search = DuckDuckGoSearchRun()

    tools = [calculator, web_search, wikipedia_search]

     # 3. Create Agent with LangGraph InMemorySaver (modern short-term memory)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful AI assistant with access to a calculator, "
            "DuckDuckGo web search, and Wikipedia. Use the right tool whenever "
            "you need live information, facts, or exact math."
        ),
        checkpointer=InMemorySaver(),
    )

    config = {"configurable": {"thread_id": "tools_session"}}

    print("\n=== AI Agent WITH Tools & Memory (type 'quit' to exit) ===")
    print("Tools loaded: calculator, duckduckgo_search, wikipedia_search")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        # Print which tools were called during this turn (great for learning!)
        # Print only the tools called in the CURRENT turn
        turn_start = 0
        for i, msg in enumerate(result["messages"]):
            if getattr(msg, "type", None) == "human":
                turn_start = i

        for msg in result["messages"][turn_start:]:
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"  [Tool Called] {tc['name']}({tc['args']})")

        final_reply = _extract_text(result["messages"][-1].content)
        print(f"AI: {final_reply}")

if __name__ == "__main__":
    from config import get_llm
    run_agent_with_tools(get_llm())