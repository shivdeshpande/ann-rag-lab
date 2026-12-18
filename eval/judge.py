"""LLM-as-judge prompts: claim-level faithfulness and reference-based correctness."""
from rag import config, llm
from rag.answer import format_context

FAITH_SYSTEM = """You are a strict fact-checker for a retrieval-augmented QA system.
Split the ANSWER into its atomic factual claims (ignore citation markers like [1]).
For each claim, decide whether the CONTEXT directly supports it.
- Paraphrase of the context counts as supported.
- A claim that is not stated in the context, goes beyond it, or contradicts it is NOT supported,
  even if it is true in general.
- Numbers must match the context exactly to be supported."""

FAITH_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "supported"],
            },
        }
    },
    "required": ["claims"],
}

CORRECT_SYSTEM = """You grade answers to questions about research papers.
Compare the CANDIDATE answer to the REFERENCE answer.
- correct: contains the key facts of the reference and nothing that contradicts it.
- partial: some of the key facts, or right idea with a wrong/missing detail (e.g. a number).
- incorrect: wrong, contradicts the reference, or does not answer (including "I don't know")."""

CORRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "label": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
    },
    "required": ["reason", "label"],
}


def faithfulness(answer: str, contexts: list[dict], model: str = config.JUDGE_MODEL) -> dict:
    prompt = f"CONTEXT:\n{format_context(contexts)}\n\nANSWER:\n{answer}"
    claims = llm.chat_json(prompt, model, FAITH_SCHEMA, system=FAITH_SYSTEM)["claims"]
    n = len(claims)
    sup = sum(c["supported"] for c in claims)
    return {"claims": claims, "score": (sup / n) if n else None}


def correctness(question: str, reference: str, answer: str,
                model: str = config.JUDGE_MODEL) -> dict:
    prompt = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nCANDIDATE: {answer}"
    return llm.chat_json(prompt, model, CORRECT_SCHEMA, system=CORRECT_SYSTEM)
