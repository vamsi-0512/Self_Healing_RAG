"""
critic.py — Day 3: The Critic Agent

This file does ONE job: given a (query, retrieved_chunks, answer) triple,
judge whether the answer is good — and if not, diagnose WHY (bad retrieval
vs bad generation) so pipeline.py knows how to heal it.

It does NOT retry, re-retrieve, or loop. That's pipeline.py's job (Day 4).
Keeping this file single-purpose makes it easy to unit-test on its own.

Uses Groq as the judge LLM (same provider as rag.py, per your project's
switch to Groq). Uses a different/bigger model than the generator in
rag.py so the judge is smarter than the thing it's judging.
"""

import os
import json
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

print(f"✅ Groq API key loaded: {api_key[:8]}...")

client = Groq(api_key=api_key)

# NOTE: Groq deprecated llama-3.1-8b-instant and llama-3.3-70b-versatile
# on 2026-06-17. Your rag.py still uses llama3-8b-8192, which was ALSO
# already deprecated (superseded by llama-3.1-8b-instant — which is now
# deprecated too). Check https://console.groq.com/docs/models before
# your demo in case names shift again. Using openai/gpt-oss-120b here
# as the critic model since Groq recommends it as the current
# replacement and we want the judge to be the smarter model.
CRITIC_MODEL = "llama-3.3-70b-versatile"

CRITIC_SYSTEM_PROMPT = """You are a strict QA critic for a RAG (Retrieval-Augmented Generation) system that answers questions about Anthropic's Claude API documentation.

You will be given:
- QUESTION: the user's original question
- CONTEXT: the chunks retrieved from the knowledge base
- ANSWER: the answer generated from that context

Score three things from 0-10:

1. relevance — Are the CONTEXT chunks actually relevant to the QUESTION? Score low if they're off-topic or about something else entirely.

2. faithfulness — Is the ANSWER fully grounded in the CONTEXT, with no invented facts, numbers, or claims that aren't in the CONTEXT? Score low for any hallucination, even if the invented fact happens to be true in real life.

3. completeness — Does the ANSWER actually address the QUESTION using what's available in the CONTEXT? Score low if it's vague, partial, or skips parts of the question the context could have answered.

Then decide:
- verdict: "pass" if relevance >= 6 AND faithfulness >= 7 AND completeness >= 6. Otherwise "fail".
- primary_issue: one of:
    "retrieval" — chunks were irrelevant/insufficient, so generation never had a chance
    "generation" — chunks were fine but the answer misused, ignored, or hallucinated beyond them
    "none" — verdict is pass
    "no_info" — the context genuinely lacks the answer AND the model correctly said it doesn't know (this is a correct, honest answer — not a failure)
- rewritten_query: only if primary_issue is "retrieval" — suggest a clearer or differently-phrased query that might retrieve better chunks. Keep it under 12 words. Otherwise null.
- reasoning: ONE short sentence (under 25 words) explaining the verdict. Do not write more than one sentence.

Respond with ONLY valid JSON in exactly this shape, no markdown fences, no extra text. Keep the entire response compact — it must fit well within 300 tokens:
{
  "relevance": <int 0-10>,
  "faithfulness": <int 0-10>,
  "completeness": <int 0-10>,
  "verdict": "pass" | "fail",
  "primary_issue": "retrieval" | "generation" | "none" | "no_info",
  "rewritten_query": "<string or null>",
  "reasoning": "<string>"
}
"""


def _safe_json_parse(raw_text):
    """Strip stray fences/text around the JSON object and parse it."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def critique(query, chunks, answer):
    """
    Judge one (query, chunks, answer) triple.

    Returns a dict:
    {
      "relevance": int, "faithfulness": int, "completeness": int,
      "verdict": "pass"|"fail",
      "primary_issue": "retrieval"|"generation"|"none"|"no_info",
      "rewritten_query": str|None,
      "reasoning": str
    }

    If the judge's output can't be parsed, fails safe (returns a "fail"
    verdict) rather than crashing the caller.
    """
    context = "\n\n---\n\n".join(chunks) if chunks else "(no chunks retrieved)"

    user_prompt = f"""QUESTION:
{query}

CONTEXT:
{context}

ANSWER:
{answer}

Evaluate this and respond with only the JSON object."""

    response = client.chat.completions.create(
        model=CRITIC_MODEL,
        messages=[
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=600,
    )

    raw = response.choices[0].message.content
    finish_reason = response.choices[0].finish_reason

    if finish_reason == "length":
        print(f"⚠️  Critic response got cut off (hit max_tokens) before finishing JSON.")
        print(f"   Raw (truncated) output:\n{raw}")
        return {
            "relevance": 0,
            "faithfulness": 0,
            "completeness": 0,
            "verdict": "fail",
            "primary_issue": "generation",
            "rewritten_query": None,
            "reasoning": "Critic response was truncated (hit max_tokens); failing safe.",
        }

    try:
        verdict = _safe_json_parse(raw)
    except (json.JSONDecodeError, AttributeError):
        print(f"⚠️  Critic returned unparseable JSON, raw output:\n{raw}")
        verdict = {
            "relevance": 0,
            "faithfulness": 0,
            "completeness": 0,
            "verdict": "fail",
            "primary_issue": "generation",
            "rewritten_query": None,
            "reasoning": "Critic output could not be parsed; failing safe.",
        }

    return verdict


if __name__ == "__main__":
    # Standalone smoke test — pulls real (query, chunks, answer) triples
    # from rag.py so you can see the critic judge real outputs from Day 2,
    # without any retry/heal logic involved yet.
    from rag import retrieve, generate

    test_questions = [
        "What is Claude?",
        "How does tool use work in Claude?",
        "What is the airspeed velocity of an unladen swallow?",  # off-topic, should fail/no_info
    ]

    for q in test_questions:
        print(f"\n{'='*60}\n📝 Query: {q}\n{'='*60}")
        chunks, sources = retrieve(q)
        answer = generate(q, chunks)
        print(f"\n🤖 Answer:\n{answer}")

        verdict = critique(q, chunks, answer)
        print(f"\n📊 Critic verdict:")
        print(json.dumps(verdict, indent=2))