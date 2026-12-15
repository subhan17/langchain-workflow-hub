from langchain_core.prompts import PromptTemplate

USE_CASES = {
    "1": {
        "name": "Practice Quiz Generator",
        "step1_label": "PRACTICE QUIZ",
        "step2_label": "ANSWERS & EXPLANATIONS",
        "step1_prompt": PromptTemplate.from_template(
            "Generate 3 beginner-level multiple-choice questions about {topic}. "
            "Provide 4 options (A, B, C, D) for each question. Do not include the answers."
        ),
        "step2_prompt": PromptTemplate.from_template(
            "Topic: {topic}\n\n"
            "For the following questions:\n\n{step1_output}\n\n"
            "Provide the correct answer for each question along with a detailed, beginner-friendly explanation."
        ),
    },
    "2": {
        "name": "Idea & Summary Generator",
        "step1_label": "CREATIVE IDEAS",
        "step2_label": "EXECUTIVE SUMMARY",
        "step1_prompt": PromptTemplate.from_template(
            "Brainstorm 5 practical, creative ideas about: {topic}."
        ),
        "step2_prompt": PromptTemplate.from_template(
            "Topic: {topic}\n\n"
            "Based on these ideas:\n\n{step1_output}\n\n"
            "Write a concise 3-bullet executive summary highlighting the highest-impact idea."
        ),
    }
}