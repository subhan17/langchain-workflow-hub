from config import get_llm
from use_cases import USE_CASES
from chains.lcel_sequential import build_lcel_sequential_chain


def run():
    llm = get_llm()

    print("=== LangChain Workflow Hub (Case 1: Modern LCEL Sequential) ===")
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

    # Pass plain string `topic` so RunnablePassthrough() forwards it cleanly
    result = sequential_chain.invoke(topic)

    print("\n" + "=" * 50)
    print(f"{uc['step2_label']}: {topic.upper()}")
    print("=" * 50)
    print(result)


if __name__ == "__main__":
    run()