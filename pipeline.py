"""
pipeline.py — The Self-Healing RAG Loop

Flow:
1. retrieve + generate (rag.py)
2. critique the answer (critic.py)
3. if verdict == fail:
   - retrieval issue → rewrite query → retrieve again → generate again
   - generation issue → retry generation with stricter prompt
4. critique again
5. return final answer with full audit trail
"""

import json
from rag import retrieve, generate, rag_query
from critic import critique

MAX_RETRIES = 2

def strict_generate(query, chunks):
    """
    Stricter generation prompt used on retry.
    Forces the model to be more conservative.
    """
    from groq import Groq
    from dotenv import load_dotenv
    import os
    load_dotenv()

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    context = "\n\n---\n\n".join(chunks)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": """You are an extremely careful assistant.
Answer ONLY from the context provided.
Do NOT add any information not explicitly stated in the context.
If unsure about any detail, omit it rather than guess.
Be concise. No bullet points unless the context uses them."""
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {query}

Answer strictly from the context only:"""
            }
        ],
        temperature=0.0,  # Zero temperature = maximum determinism
        max_tokens=400
    )
    return response.choices[0].message.content


def heal(query, chunks, answer, verdict):
    """
    Given a failed verdict, attempt to heal it.
    Returns (new_answer, new_chunks, heal_strategy_used)
    """
    issue = verdict.get("primary_issue")

    if issue == "retrieval":
        # Bad chunks — rewrite the query and retrieve again
        rewritten = verdict.get("rewritten_query") or query
        print(f"\n🔄 Healing: retrieval issue detected")
        print(f"   Original query:  {query}")
        print(f"   Rewritten query: {rewritten}")

        new_chunks, new_sources = retrieve(rewritten, top_k=7)  # Wider net
        print(f"   Retrieved {len(new_chunks)} new chunks")

        new_answer = generate(rewritten, new_chunks)
        return new_answer, new_chunks, "query_rewrite"

    elif issue == "generation":
        # Good chunks, bad answer — retry with stricter prompt
        print(f"\n🔄 Healing: generation issue detected")
        print(f"   Retrying with stricter generation prompt...")

        new_answer = strict_generate(query, chunks)
        return new_answer, chunks, "strict_regeneration"

    else:
        # no_info or unknown — nothing to heal
        print(f"\n⚠️  Issue type '{issue}' — no heal strategy, returning original")
        return answer, chunks, "no_heal"


def self_healing_pipeline(query):
    """
    Full pipeline with automatic healing on failure.
    Returns complete audit trail.
    """
    print(f"\n{'='*60}")
    print(f"🚀 Self-Healing RAG Pipeline")
    print(f"📝 Query: {query}")
    print(f"{'='*60}")

    audit = {
        "query": query,
        "attempts": [],
        "final_answer": None,
        "final_verdict": None,
        "healed": False,
        "total_attempts": 0
    }

    # --- Attempt 1: Standard RAG ---
    print(f"\n[Attempt 1] Standard RAG...")
    chunks, sources = retrieve(query)
    answer = generate(query, chunks)
    verdict = critique(query, chunks, answer)

    audit["attempts"].append({
        "attempt": 1,
        "answer": answer,
        "verdict": verdict,
        "heal_strategy": None
    })

    print(f"\n🤖 Answer:\n{answer}")
    print(f"\n📊 Verdict: {verdict['verdict'].upper()} "
          f"(relevance={verdict['relevance']}, "
          f"faithfulness={verdict['faithfulness']}, "
          f"completeness={verdict['completeness']})")

    if verdict["verdict"] == "pass":
        audit["final_answer"] = answer
        audit["final_verdict"] = verdict
        audit["total_attempts"] = 1
        print(f"\n✅ PASSED on first attempt")
        return audit

    # --- Healing Loop ---
    current_answer = answer
    current_chunks = chunks

    for attempt in range(2, MAX_RETRIES + 2):
        print(f"\n[Attempt {attempt}] Healing...")

        healed_answer, healed_chunks, strategy = heal(
            query, current_chunks, current_answer, verdict
        )

        print(f"\n🤖 Healed Answer:\n{healed_answer}")

        # Critique the healed answer
        new_verdict = critique(query, healed_chunks, healed_answer)

        audit["attempts"].append({
            "attempt": attempt,
            "answer": healed_answer,
            "verdict": new_verdict,
            "heal_strategy": strategy
        })

        print(f"\n📊 Verdict after healing: {new_verdict['verdict'].upper()} "
              f"(relevance={new_verdict['relevance']}, "
              f"faithfulness={new_verdict['faithfulness']}, "
              f"completeness={new_verdict['completeness']})")

        if new_verdict["verdict"] == "pass":
            audit["final_answer"] = healed_answer
            audit["final_verdict"] = new_verdict
            audit["healed"] = True
            audit["total_attempts"] = attempt
            print(f"\n✅ PASSED after healing (attempt {attempt})")
            return audit

        # Update for next iteration
        current_answer = healed_answer
        current_chunks = healed_chunks
        verdict = new_verdict

    # Max retries hit — return best answer anyway
    print(f"\n⚠️  Max retries ({MAX_RETRIES}) reached. Returning best answer.")
    audit["final_answer"] = current_answer
    audit["final_verdict"] = verdict
    audit["total_attempts"] = MAX_RETRIES + 1
    return audit


def print_summary(audit):
    """Print a clean summary of the pipeline run"""
    print(f"\n{'='*60}")
    print(f"📋 PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"Query:          {audit['query']}")
    print(f"Total attempts: {audit['total_attempts']}")
    print(f"Healed:         {audit['healed']}")
    v = audit["final_verdict"]
    print(f"Final verdict:  {v['verdict'].upper()} "
          f"(R={v['relevance']}, F={v['faithfulness']}, C={v['completeness']})")
    print(f"\n💬 Final Answer:\n{audit['final_answer']}")


if __name__ == "__main__":
    test_cases = [
        # Should pass first try
        "What is Claude?",
        # Should pass first try
        "How does tool use work in Claude?",
        # Should fail retrieval, trigger healing
        "What is the maximum context window for Claude Opus?",
        # Off-topic — should fail and stay failed (no_info)
        "What is the capital of France?",
    ]

    for query in test_cases:
        audit = self_healing_pipeline(query)
        print_summary(audit)
        print("\n" + "="*60 + "\n")