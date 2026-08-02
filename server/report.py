"""End-of-interview feedback report generation.

A direct call to Ollama's native /api/chat -- kept outside the Pipecat
pipeline since it's a one-time call after the interview ends.

qwen3.5 (thinking) was tried here first, but proved unreliable in practice:
its reasoning length is wildly variable (seconds to 10+ minutes for similar
prompts), Ollama serializes all requests to a given model so one slow
request blocks everything queued behind it, and even with thinking
disabled, generating a full multi-section report is simply slow token-by-
token on this hardware (measured 90+ seconds and still not done). Switched
to qwen2.5:7b-instruct -- the same model already used for live turns, so
there's no model-swap cost either -- which reliably completes a full report
in under a minute.
"""

import httpx

OLLAMA_NATIVE_URL = "http://localhost:11434/api/chat"
REPORT_MODEL = "qwen2.5:7b-instruct"
REPORT_TIMEOUT = 120.0


async def generate_report(company: str, round_type: str, context_messages: list[dict]) -> str:
    """Generate a markdown feedback report from the flow's conversation context.

    context_messages: list of {"role": ..., "content": ...} as returned by
    FlowManager.get_current_context().
    """
    system = (
        f"You are an experienced technical interviewer who just finished a "
        f"{round_type.replace('_', ' ')} interview round for {company}. Write a "
        "candid, constructive feedback report for the candidate in Markdown, "
        "covering: 1) Overall impression, 2) Per-question notes (what was "
        "strong, what was missing -- reference specific things they actually "
        "said, don't be generic), 3) Communication quality, 4) Strengths, "
        "5) Areas to improve, 6) Concrete suggestions for how to improve "
        "answers next time. Be honest, specific, and reasonably concise -- "
        "reference concrete things the candidate actually said rather than "
        "generic advice."
    )
    convo_lines = []
    for msg in context_messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not content or role == "system":
            continue
        speaker = "candidate" if role == "user" else "interviewer"
        convo_lines.append(f"{speaker}: {content}")
    convo = "\n".join(convo_lines)

    async with httpx.AsyncClient(timeout=REPORT_TIMEOUT) as client:
        resp = await client.post(
            OLLAMA_NATIVE_URL,
            json={
                "model": REPORT_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": convo},
                ],
                "stream": False,
                "think": False,
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
