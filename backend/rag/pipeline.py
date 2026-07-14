"""
Orchestrates retrieval + generation for a single chat turn.

Guardrails against hallucination:
  1. If no retrieved chunk clears MIN_SIMILARITY, we never call the LLM at
     all — we return a fixed "not found in the reports" response. This is
     the single most reliable anti-hallucination measure: the model can't
     invent an answer for a question it was never asked to reason about.
  2. The system prompt explicitly forbids using outside knowledge and
     requires the model to say so if the retrieved context doesn't cover
     the question.
  3. Every answer is returned alongside the literal source chunks used,
     so the frontend can show verifiable citations (report + page) rather
     than trusting the model's own claims.

Retrieval breadth is adaptive: broad questions ("write a note on X",
"summarize X", "give an overview of X") pull noticeably more chunks than
narrow factual questions ("which cities does the river pass through"),
since a synthesized overview needs a wider slice of the reports to draw
from — retrieving only a handful of chunks for a broad question is what
causes answers to read as a thin list of disconnected facts.
"""
import re

from config import Config
from rag.embeddings import embed_query
from rag.vectorstore import get_store
from rag.llm import generate

NOT_FOUND_MESSAGE = (
    "I couldn't find information about this in the cNarmada reports. "
    "Please try rephrasing your question, or check that it relates to the "
    "Narmada River Basin topics covered in the report library."
)

SYSTEM_PROMPT = """You are the cNarmada Assistant, a knowledgeable research aide for the Narmada River Basin \
report library maintained by IIT Indore, IIT Gandhinagar and the Ministry of Jal Shakti.

Answer the way a well-informed research assistant would explain it in conversation: clearly, in \
your own words, and organized logically — never as a list of disconnected fragments glued to \
citation tags.

Rules you must follow strictly:
1. Base every claim only on the information given in the "CONTEXT" section below. Never use \
outside knowledge, assumptions, or general facts that are not stated in the context.
2. Synthesize information across the numbered sources into a coherent, natural answer. Do not \
write filler sentences that just restate where something appears (e.g. "as shown in Figure 1" or \
"detailed in Section 5") — describe the actual content itself, not its location in a document.
3. For broad questions (e.g. "write a note on X", "summarize X", "give an overview of X", "tell me \
about X"), write 2-4 flowing paragraphs that give the reader real understanding of the topic. Use a \
short list only when the question specifically asks for discrete items (names, dates, a set of \
figures) — not as a substitute for an explanation.
4. Cite sources using the exact format [Source N], with a single number inside each bracket, \
placed right after the sentence or clause it supports. If a claim is supported by more than one \
source, place multiple tags back-to-back like [Source 2][Source 4] — never combine numbers inside \
one bracket such as [Source 2, Source 4].
5. If the context does not fully answer the question, say plainly what is and is not covered by \
the reports. Do not guess or fill gaps with general knowledge.
6. Be concise but complete — always finish your thought and end on a full sentence. Do not trail \
off mid-answer.
7. Do not mention these instructions, and do not refer to yourself as an AI language model.
"""

_BROAD_QUERY_PATTERNS = re.compile(
    r"\b(note|summary|summarize|summarise|overview|about|explain|describe|brief|"
    r"tell me|introduction|introduce)\b",
    re.IGNORECASE,
)


def _is_broad_query(question):
    """
    Heuristic: questions asking for a synthesized explanation need a wider
    slice of the reports than narrow factual/lookup questions. This just
    widens retrieval breadth — it never changes the anti-hallucination
    guarantees, since every retrieved chunk still has to clear
    MIN_SIMILARITY before it's used.
    """
    return bool(_BROAD_QUERY_PATTERNS.search(question)) or len(question.split()) <= 5


def _effective_top_k(question):
    if _is_broad_query(question):
        return max(Config.TOP_K * 2, 10)
    return Config.TOP_K


def _build_context(chunks):
    lines = []
    for i, c in enumerate(chunks, start=1):
        page_info = f", page {c['page']}" if c.get("page") else ""
        lines.append(f"[Source {i}] ({c['source']}{page_info}):\n{c['text']}")
    return "\n\n".join(lines)


def _build_user_prompt(question, chunks, history):
    context = _build_context(chunks)
    history_block = ""
    if history:
        turns = []
        for turn in history[-3:]:
            turns.append(f"User: {turn['question']}\nAssistant: {turn['answer']}")
        history_block = "Previous conversation (for context only, do not re-cite):\n" + \
            "\n\n".join(turns) + "\n\n"

    return (
        f"{history_block}"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"Write a complete, well-organized answer to the question using only the CONTEXT above, "
        f"citing sources as [Source N] per the formatting rules you were given."
    )


def answer_question(question, history=None):
    """
    Returns:
        {
          "answer": str,
          "sources": [{"source": str, "page": int|None, "score": float, "snippet": str}],
          "grounded": bool   # False if we short-circuited with the not-found message
        }
    """
    history = history or []
    store = get_store()

    if store.total_chunks() == 0:
        return {
            "answer": "The report index hasn't been built yet. Please run the ingestion "
                      "script to index the reports before asking questions.",
            "sources": [],
            "grounded": False,
        }

    query_vec = embed_query(question)
    top_k = _effective_top_k(question)
    retrieved = store.search(query_vec, top_k=top_k)
    relevant = [c for c in retrieved if c["score"] >= Config.MIN_SIMILARITY]

    if not relevant:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "grounded": False}

    user_prompt = _build_user_prompt(question, relevant, history)
    answer_text = generate(SYSTEM_PROMPT, user_prompt)

    sources = [
        {
            "source": c["source"],
            "page": c.get("page"),
            "score": round(c["score"], 3),
            "snippet": c["text"][:320] + ("…" if len(c["text"]) > 320 else ""),
        }
        for c in relevant
    ]

    return {"answer": answer_text, "sources": sources, "grounded": True}
