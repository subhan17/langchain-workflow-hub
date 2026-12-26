from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory



def run_chat_buffer_memory(llm):
    store = {}
    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful AI assistant."),
                                               MessagesPlaceholder(variable_name="history"),
                                               ("human", "{input}"),])

    
    chain = prompt | llm | StrOutputParser()

    chat_with_memory = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )
    config = {"configurable": {"session_id": "buffer_session"}}
    
    print("\n=== Chatbot WITH Full Buffer Memory (type 'quit' to exit) ===")

    while True:
        user_input = input("\nYou:").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        response = chat_with_memory.invoke({"input":user_input},config)
        print(f"AI: {response}")

if __name__ == "__main__":
    from config import get_llm
    run_chat_buffer_memory(get_llm())
