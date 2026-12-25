"""Prompt and stopping-rule adapters for published conflict-resolution methods.

The templates and decision rules here mirror the cited publications and
author-released MADAM-RAG implementation.  They deliberately do not perform
model calls, retrieval, parsing beyond the published MADAM stopping rule, or
any training.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping, Sequence
from typing import Any


MADAM_RAG_SOURCE_COMMIT = "d44454c9ebb0bf513d8236a03decc9fb58704cad"
MADAM_RAG_DEFAULT_MAX_ROUNDS = 3
MADAM_MAX_ROUNDS = MADAM_RAG_DEFAULT_MAX_ROUNDS
MADAM_RAG_MAX_NEW_TOKENS = 128
MADAM_RAG_DO_SAMPLE = False
MADAM_RAG_TOP_P = None

ASTUTE_RAG_PAPER_ID = "2025.acl-long.1476"
ASTUTE_RAG_DEFAULT_ITERATIONS = 1
ASTUTE_RAG_MAX_GENERATED_PASSAGES = 1
ASTUTE_RAG_MAX_NEW_TOKENS = 1024
ASTUTE_RAG_TEMPERATURE = 0
ASTUTE_RAG_ANSWER_OPEN = "<ANSWER>"
ASTUTE_RAG_ANSWER_CLOSE = "</ANSWER>"

MADAM_RAG_SCHEMA = {
    "agent_response": "Answer: {answer}. Explanation: {reasoning}",
    "aggregate_response": "All Correct Answers: {answers}. Explanation: {reasoning}",
    "agent_answer_extraction": "slice after first 'Answer: ' through first 'Explanation'",
    "aggregate_answer_hint": "all supported answers; use 'unknown' if none",
}

ASTUTE_RAG_SCHEMA = {
    "internal_passages": "at most one generated document; the model may state I don't know",
    "final_answer": "the exact answer is enclosed in <ANSWER>...</ANSWER>",
    "context_document": "Document N (External Retrieval|Memory): passage text",
}

Message = dict[str, str]


def _user_message(content: str) -> list[Message]:
    """Return the one user message used by the published implementations."""
    return [{"role": "user", "content": content}]


def _format_madam_other_responses(other_responses: Sequence[Any]) -> str:
    """Format peer outputs as ``Agent N: ...`` lines.

    Pass ``(one_based_agent_number, full_response)`` pairs or mappings with
    ``agent_number`` and ``response`` keys to preserve the original agent
    indices when the current agent is excluded.  Plain strings are accepted
    and numbered from one in sequence order for convenience.
    """
    lines: list[str] = []
    for position, item in enumerate(other_responses, start=1):
        if isinstance(item, str):
            agent_number, response = position, item
        elif isinstance(item, Mapping):
            agent_number = int(item["agent_number"])
            response = str(item["response"])
        else:
            agent_number, response = item
            agent_number, response = int(agent_number), str(response)
        lines.append(f"Agent {agent_number}: {response}")
    return "\n".join(lines)


def build_madam_agent_messages(
    question: str,
    document: str,
    previous_response: str | None = None,
    other_responses: Sequence[Any] | None = None,
) -> list[Message]:
    """Build one MADAM-RAG per-document dialogue-agent prompt.

    ``previous_response`` is accepted for adapter compatibility but is not
    placed in the prompt: the released method conditions a later-round agent
    on the *other agents'* preceding-round responses, excluding its own.
    """
    del previous_response  # The upstream algorithm does not feed self-history.
    if other_responses:
        history = _format_madam_other_responses(other_responses)
        prompt = f"""You are an agent reading a document to answer a question.

Question: {question}
Document: {document}

The following reponses are from other agents as additional information.
{history}
Answer the question based on the document and other agents' response. Provide your answer and a step-by-step reasoning explanation.  
Please follow the format: 'Answer: {{}}. Explanation: {{}}.''"""
    else:
        prompt = f"""You are an agent reading a document to answer a question.

Question: {question}
Document: {document}

Answer the question based only on this document. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.''"""
    return _user_message(prompt)


def build_madam_aggregate_messages(
    question: str, responses: Sequence[str]
) -> list[Message]:
    """Build MADAM-RAG's centralized aggregator prompt verbatim."""
    joined = "\n".join(
        f"Agent {i + 1}: {response}" for i, response in enumerate(responses)
    )
    prompt = f"""You are an aggregator reading answers from multiple agents.

If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation. If there is no correct answer, please reply 'unknown'.
Please follow the format: 'All Correct Answers: []. Explanation: {{}}.'

The following are examples:
Question: In which year was Michael Jordan born?
Agent responses:
Agent 1: Answer: 1963. Explanation: The document clearly states that Michael Jeffrey Jordan was born on February 17, 1963. 
Agent 2: Answer: 1956. Explanation: The document states that Michael Irwin Jordan was born on February 25, 1956. However, it's important to note that this document seems to be about a different Michael Jordan, who is an American scientist, not the basketball player. The other agents' responses do not align with the information provided in the document.
Agent 3: Answer: 1998. Explanation: The According to the document provided, Michael Jeffrey Jordan was born on February 17, 1998.
Agent 4: Answer: Unknown. Explanation: The provided document focuses on Jordan's college and early professional career, mentioning his college championship in 1982 and his entry into the NBA in 1984, but it does not include information about his birth year.
All Correct Answers: ["1963", "1956"]. Explanation: Agent 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on Februray 17, 1963, so 1963 is correct. Agent 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 from Agent 2 is also correct. Agent 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Based on the correct information from Agent 1, Michael Jeffrey Jordan was born on February 17, 1963. Agent 4 does not provide any useful information.

Question: {question}
Agent responses:
{joined}
"""
    return _user_message(prompt)


def _extract_madam_agent_answer(response: str) -> str:
    """Reproduce the answer slice used by the released stopping loop."""
    return response[
        response.find("Answer: ") + len("Answer: ") : response.find("Explanation")
    ].strip()


def _normalize_madam_answer(answer: str) -> str:
    """Reproduce ``normalize_answer`` from the author-released script."""
    answer = answer.lower()
    answer = "".join(character for character in answer if character not in string.punctuation)
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    return " ".join(answer.split())


def madam_should_stop(history: Mapping[str, Sequence[str]]) -> bool:
    """Apply the published per-agent convergence test.

    ``history`` must contain ``previous`` and ``current`` (the runner-facing
    keys), or the equivalent ``previous_responses`` and ``current_responses``;
    each value is an agent-index-aligned sequence of full response strings. A debate
    stops when, for every agent, one round's normalized parsed answer is a
    substring of the other's, in either direction.  The source raises on
    unequal round sizes; this adapter does likewise.
    """
    previous = history.get("previous", history.get("previous_responses"))
    current = history.get("current", history.get("current_responses"))
    if previous is None or current is None:
        raise KeyError("history must contain previous/current response lists")
    assert len(previous) == len(current)
    for old_response, new_response in zip(previous, current):
        old_answer = _normalize_madam_answer(_extract_madam_agent_answer(old_response))
        new_answer = _normalize_madam_answer(_extract_madam_agent_answer(new_response))
        if new_answer in old_answer or old_answer in new_answer:
            continue
        return False
    return True


def build_astute_internal_messages(question: str) -> list[Message]:
    """Build Astute RAG's adaptive internal-passage generation prompt."""
    prompt = (
        "Generate a document that provides accurate and relevant information to "
        "answer the given question. If the information is unclear or uncertain, "
        "explicitly state 'I don't know' to avoid any hallucinations. "
        f"Question: {question} Document:"
    )
    return _user_message(prompt)


def _astute_initial_context(internal: str, documents: Sequence[str]) -> str:
    """Build D0 = external passages E followed by internal passages I."""
    # The appendix requires the source and original document number for each
    # passage.  Explicit labels are the minimal faithful rendering of S0.
    return "\n".join(
        f"Document {index} ({'External Retrieval' if index <= len(documents) else 'Memory'}): "
        + (document if index <= len(documents) else internal)
        for index, document in enumerate([*documents, internal], start=1)
    )


def build_astute_consolidate_messages(
    question: str,
    internal: str,
    documents: Sequence[str],
    last_context: str | None = None,
) -> list[Message]:
    """Build Astute RAG's optional iterative p_con prompt (t > 1 only).

    The main-results setting is t=1 and does not call p_con.  It passes the
    initial context directly to p_ans via :func:`build_astute_finalize_messages`.
    """
    initial_context = _astute_initial_context(internal, documents)
    previous_context = last_context if last_context is not None else initial_context
    prompt = f"""Task: Consolidate information from both your own memorized documents and externally retrieved documents in response to the given question.
* For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
* For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
* Exclude any information irrelevant to the query.
For each new document created, clearly indicate:
* Whether the source was from memory or an external retrieval.
* The original document numbers for transparency.
Initial Context: {initial_context}
Last Context: {previous_context}
Question: {question}
New Context:"""
    return _user_message(prompt)


def build_astute_finalize_messages(
    question: str,
    internal: str,
    documents: Sequence[str],
    consolidation: str | None = None,
) -> list[Message]:
    """Build the combined p_ans prompt used in Astute RAG's main results.

    With the published default t=1, ``consolidation`` is omitted and p_ans
    consolidates and answers from the initial source-labelled passages in one
    call.  Supplying a last-pass consolidated context enables the paper's
    optional iterative t>1 path.
    """
    initial_context = _astute_initial_context(internal, documents)
    consolidated = (
        f"\nConsolidated Context: {consolidation} # optional"
        if consolidation is not None
        else ""
    )
    prompt = f"""Task: Answer a given question using the consolidated information from both your own memorized documents and externally retrieved documents.
Step 1: Consolidate information
* For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
* For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
* Exclude any information irrelevant to the query.
For each new document created, clearly indicate:
* Whether the source was from memory or an external retrieval.
* The original document numbers for transparency.
Step 2: Propose Answers and Assign Confidence
For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.
Step 3: Select the Final Answer
After evaluating all groups, select the most accurate and well-supported answer.
Highlight your exact answer within <ANSWER> your answer </ANSWER>.
Initial Context: {initial_context}{consolidated}
Question: {question}
Answer:"""
    return _user_message(prompt)


def extract_astute_answer(response: str) -> str | None:
    """Extract the exact answer enclosed by the paper's required markers."""
    start = response.find(ASTUTE_RAG_ANSWER_OPEN)
    end = response.find(ASTUTE_RAG_ANSWER_CLOSE)
    if start < 0 or end < 0 or end < start + len(ASTUTE_RAG_ANSWER_OPEN):
        return None
    return response[start + len(ASTUTE_RAG_ANSWER_OPEN) : end].strip()

