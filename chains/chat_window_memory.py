from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

def run_chat_window_memory(llm, k: int = 2):

    store = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        # Keep only the last k turns (each turn = 1 human + 1 AI message)
        history = store[session_id]
        max_messages = k * 2
        if len(history.messages) > max_messages:
            history.messages = history.messages[-max_messages:]
        return history

    prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
    ])

    chain = prompt | llm | StrOutputParser()

    chat_with_window = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    config = {"configurable": {"session_id": "window_session"}}

    print(f"\n=== Chatbot WITH Window Memory (k={k} turns, type 'quit' to exit) ===")
    
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        response = chat_with_window.invoke({"input": user_input}, config=config)
        print(f"AI: {response}")

if __name__ == "__main__":
    from config import get_llm
    run_chat_window_memory(get_llm())