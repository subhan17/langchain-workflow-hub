from config import get_llm
from use_cases import USE_CASES
from chains.lcel_sequential import build_lcel_sequential_chain
from chains.chat_no_memory import run_chat_no_memory
from chains.chat_buffer_memory import run_chat_buffer_memory
from chains.chat_window_memory import run_chat_window_memory


def run_sequential_mode(llm):
    print("\n--- Select a Sequential Use Case ---")
    for key, uc in USE_CASES.items():
        print(f"  {key}. {uc['name']}")

    choice = input("\nSelect a use case (1-3): ").strip()
    if choice not in USE_CASES:
        print("Invalid selection.")
        return

    uc = USE_CASES[choice]
    _, sequential_chain = build_lcel_sequential_chain(
        llm, uc["step1_prompt"], uc["step2_prompt"]
    )

    topic = input(f"\nEnter a topic for {uc['name']}: ").strip()
    if not topic:
        print("Topic cannot be empty.")
        return

    result = sequential_chain.invoke(topic)

    print("\n" + "=" * 50)
    print(f"{uc['step2_label']}: {topic.upper()}")
    print("=" * 50)
    print(result)


def main():
    llm = get_llm()

    print("=== LangChain Workflow Hub ===")
    print("  1. Modern LCEL Sequential (Quiz / Ideas / QA Scenarios)")
    print("  2. Chatbot WITHOUT Memory")
    print("  3. Chatbot WITH Buffer Memory (Full History)")
    print("  4. Chatbot WITH Window Memory (Last k=2 Turns)")

    mode = input("\nSelect a mode (1-4): ").strip()

    if mode == "1":
        run_sequential_mode(llm)
    elif mode == "2":
        run_chat_no_memory(llm)
    elif mode == "3":
        run_chat_buffer_memory(llm)
    elif mode == "4":
        run_chat_window_memory(llm, k=2)
    else:
        print("Invalid mode selection.")


if __name__ == "__main__":
    main()