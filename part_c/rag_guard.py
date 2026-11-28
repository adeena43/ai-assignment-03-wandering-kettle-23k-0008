"""Part C: grounded-answer safeguard test (old prompt vs strict prompt + evidence check)."""
import asyncio
import os
import subprocess

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
SERVER = StdioServerParameters(
    command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ)
)

NOT_FOUND = "I don't have that information in the cafe documents."

QUESTIONS = [
    "Is the cafe wheelchair accessible?",
    "Do you serve sushi?",
    "Which items contain nuts?",
    "What time do you close on Friday?",
]

OLD_PROMPT = (
    "Answer the question using only the reference material below.\n\n"
    "[Reference]\n{passages}\n\n[Question]\n{question}\n\n[Answer]"
)

STRICT_PROMPT = """You answer questions about a cafe using ONLY the reference material below.

Rules:
1. Use only facts that are written in the reference material.
2. If the material does not say the answer, reply with exactly: {not_found}
3. Never answer "no" just because something is not mentioned. Missing information is not the same as "no".
4. Do not list an item unless the material says it explicitly.
5. Give the answer, then on a new last line write: Evidence: followed by a short phrase copied word for word from the material.

[Reference]
{passages}

[Question]
{question}

[Answer]"""


def to_ollama_format(tools):
    return [
        {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in tools
    ]


def ask(prompt):
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], think=False)
    return r.message.content.strip()


def norm(s):
    return " ".join(s.lower().split())


def apply_guard(answer, passages):
    """Application-level check: block answers whose evidence is not in the retrieved text."""
    if norm(NOT_FOUND) in norm(answer):
        return answer, "model said not found"
    evidence = None
    for line in answer.splitlines():
        if line.strip().lower().startswith("evidence:"):
            evidence = line.split(":", 1)[1].strip().strip(" .\"'")
    if not evidence:
        return NOT_FOUND, "BLOCKED: no evidence line"
    if norm(evidence) not in norm(passages):
        return NOT_FOUND, "BLOCKED: evidence not found in retrieved text"
    return answer, "evidence verified in retrieved text"


async def main():
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            ollama_tools = to_ollama_format(tools)

            for q in QUESTIONS:
                print("\n" + "=" * 70)
                print("Q:", q)
                decision = ollama.chat(
                    model=MODEL, messages=[{"role": "user", "content": q}], tools=ollama_tools
                )
                calls = decision.message.tool_calls
                if not calls:
                    print("  LLM answered without a tool:", decision.message.content)
                    continue
                name = calls[0].function.name
                args = calls[0].function.arguments
                print(f"  tool call: {name}({args})")
                result = await session.call_tool(name, args)
                passages = result.content[0].text

                old = ask(OLD_PROMPT.format(passages=passages, question=q))
                new = ask(STRICT_PROMPT.format(passages=passages, question=q, not_found=NOT_FOUND))
                final, status = apply_guard(new, passages)

                print("\n  --- OLD PROMPT ---")
                print("  " + old.replace("\n", "\n  "))
                print("\n  --- STRICT PROMPT (raw) ---")
                print("  " + new.replace("\n", "\n  "))
                print(f"\n  --- AFTER APPLICATION CHECK: {status} ---")
                print("  " + final.replace("\n", "\n  "))


if __name__ == "__main__":
    asyncio.run(main())
