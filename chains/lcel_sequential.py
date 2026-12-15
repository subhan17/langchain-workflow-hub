from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def build_lcel_sequential_chain(llm, step1_prompt, step2_prompt):
    parser = StrOutputParser()

    # Step 1 chain
    step1_chain = step1_prompt | llm | parser

    # Step 2 chain: passes step1_chain output + original topic into step2_prompt
    sequential_chain = (
        {
            "step1_output": step1_chain,
            "topic": RunnablePassthrough(),
        }
        | step2_prompt
        | llm
        | parser
    )

    return step1_chain, sequential_chain