from langchain_core.prompts import  ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def run_chat_no_memory(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant."), ("human", "{input}"),])
    chain = prompt | llm | StrOutputParser()

    print("\n=== Chatbot WITHOUT Memory (type 'quit' to exit) ===")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        response = chain.invoke({"input": user_input})
        print(f"AI : {response}")

if __name__ == "__main__":
    from config import get_llm
    run_chat_no_memory(get_llm())