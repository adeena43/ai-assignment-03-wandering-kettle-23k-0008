"""Part D (v2): iterative ReAct agent. The loop is written by hand, no agent framework."""
import asyncio
import json
import os
import re
import subprocess
import sys
import time

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
MAX_STEPS = 10         # hard limit on loop iterations
NUM_CTX = 8192         # set explicitly so the history is not silently cut
TOP_K = 3              # the APPLICATION decides how many passages come back
OBS_PREVIEW = 350
CITE_RE = r"\[([\w\-]+\.txt)\]"

SERVER = StdioServerParameters(
    command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ)
)

CHALLENGE = (
    "I'm planning to visit the cafe with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should know about?"
)

SYSTEM_PROMPT = """You are an assistant for a cafe called The Wandering Kettle.
You can learn facts about the cafe ONLY by calling tools.

How to work:
1. Split the user's request into separate information needs.
2. Call exactly ONE tool per turn, then wait for its result before deciding what to do next.
   Use short, specific search queries (for example "pets terrace", not a whole sentence).
3. After each result, check what is still missing and search again for anything not yet covered.
   If a search did not contain the answer, try ONE differently worded query before concluding
   that the information is missing.
4. Only when every need has been searched, write the final answer.

Final answer rules:
- Use ONLY facts that appear in the tool results. Never invent policies, prices or menu items.
- The documents must speak about the SAME subject the user asked about. A rule about one kind of
  animal or item must NOT be applied to a different one. If the documents only mention something
  else, say that it is not confirmed for what the user asked.
- Missing information is NOT the same as "no".
- Give specific details (item names, prices, warnings), not general summaries.
- Put the source file in square brackets after every fact, for example [faq.txt].
- Use two sections: "Confirmed" and "Not confirmed / not found in the documents"."""


# ---------------------------------------------------------------- helpers
def to_ollama_format(tools):
    return [
        {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in tools
    ]


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def shorten(text, n):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "..."


def validate_args(name, raw_args, tool):
    """Check the model's arguments. Returns (clean_args, error_message)."""
    args = raw_args
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, "arguments were not valid JSON; send a JSON object"
    if not isinstance(args, dict):
        try:
            args = dict(args)
        except (TypeError, ValueError):
            return None, "arguments must be a JSON object"
    schema = tool.input_schema
    props = schema.get("properties", {})
    unknown = [k for k in args if k not in props]
    if unknown:
        return None, f"unknown argument(s) {unknown}; valid arguments are {list(props)}"
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return None, f"missing required argument(s): {missing}"
    args = dict(args)
    if name == "search":
        q = args.get("query")
        if not isinstance(q, str) or not q.strip():
            return None, "'query' must be a non-empty string"
        try:
            asked = int(args.get("top_k", TOP_K))
        except (TypeError, ValueError):
            return None, "'top_k' must be an integer"
        args["top_k"] = max(1, min(asked, TOP_K))
    return args, None


async def execute_tool(session, tools_by_name, name, raw_args):
    """The APPLICATION runs the tool. Always returns an observation string, never raises."""
    if name not in tools_by_name:
        return f"ERROR: unknown tool '{name}'. Available tools: {sorted(tools_by_name)}"
    args, err = validate_args(name, raw_args, tools_by_name[name])
    if err:
        return f"ERROR: bad arguments for {name}: {err}"
    try:
        result = await asyncio.wait_for(session.call_tool(name, args), timeout=120)
    except Exception as e:
        return f"ERROR: tool '{name}' failed: {type(e).__name__}: {e}"
    text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
    if result.is_error:
        return f"ERROR: tool '{name}' reported an error: {text}"
    return text or "(the tool returned nothing)"


# ---------------------------------------------------------------- the ReAct loop
async def react(question, session, tools):
    tools_by_name = {t.name: t for t in tools}
    ollama_tools = to_ollama_format(tools)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    seen, trace, retrieved = set(), [], set()
    n_tool_calls, pushbacks, revisions = 0, 0, 0

    for step in range(1, MAX_STEPS + 1):
        print("\n" + "=" * 70)
        print(f"ITERATION {step} of max {MAX_STEPS}")

        # ---- REASON / DECIDE: the LLM picks a tool call or a final answer
        started = time.time()
        resp = ollama.chat(model=MODEL, messages=messages, tools=ollama_tools,
                           options={"num_ctx": NUM_CTX})
        msg = resp.message
        thought = (getattr(msg, "thinking", None) or "").strip()
        content = strip_think(msg.content or "")
        calls = msg.tool_calls or []
        print(f"  (LLM took {time.time() - started:.0f}s)")
        if thought:
            print("  THOUGHT: " + shorten(thought, 400))

        # ---- no tool requested: final answer, or something to push back on
        if not calls:
            note = None
            if n_tool_calls == 0 and pushbacks < 1:
                pushbacks += 1
                note = "You have not looked anything up yet. Use the tools to find the facts before answering."
            elif not content and pushbacks < 2:
                pushbacks += 1
                note = "Your reply was empty. Write your final answer now."
            elif n_tool_calls > 0 and revisions < 1 and not (set(re.findall(CITE_RE, content)) & retrieved):
                revisions += 1
                note = ("Rewrite your final answer. Every fact must be followed by its source file in square "
                        "brackets, for example [faq.txt], using only files that appeared in the tool results.")
            if note:
                print("  DECISION: not accepted -> " + shorten(note, 90))
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": note})
                trace.append({"step": step, "thought": thought, "action": None,
                              "observation": note, "decision": "pushed back"})
                continue
            if n_tool_calls == 0:
                print("  WARNING: answer given without any tool use")
            print("  DECISION: FINAL ANSWER")
            trace.append({"step": step, "thought": thought, "action": None,
                          "observation": None, "decision": "final answer"})
            return content, trace, retrieved

        # ---- ACT: only the FIRST requested call runs, so the model must read its
        #      result before choosing the next one
        first = calls[0]
        name = first.function.name
        raw_args = first.function.arguments
        if len(calls) > 1:
            print(f"  NOTE: the model asked for {len(calls)} calls at once; running only the first")
        messages.append({"role": "assistant", "content": content,
                         "tool_calls": [{"function": {"name": name,
                                                      "arguments": raw_args if isinstance(raw_args, dict) else {}}}]})
        print(f"  ACTION: {name}({raw_args})")
        key = (name, json.dumps(raw_args, sort_keys=True, default=str))
        if key in seen:
            obs = ("NOTE: you already made exactly this call. Do not repeat it. "
                   "Use a different query, use what you already have, or write the final answer.")
        else:
            seen.add(key)
            obs = await execute_tool(session, tools_by_name, name, raw_args)
        n_tool_calls += 1
        retrieved |= set(re.findall(r"source:\s*([\w\-]+\.txt)", obs))
        if name == "get_document" and not obs.startswith(("ERROR", "There is no document")):
            try:
                retrieved.add(dict(raw_args).get("name", ""))
            except (TypeError, ValueError):
                pass

        # ---- OBSERVE: the result goes back into the history for the next decision
        print("  OBSERVATION: " + shorten(obs, OBS_PREVIEW))
        messages.append({"role": "tool", "tool_name": name, "content": obs})
        trace.append({"step": step, "thought": thought,
                      "action": {"tool": name, "args": str(raw_args)},
                      "observation": shorten(obs, 600), "decision": "continue"})

    # ---- safe stop: limit reached, force a final answer WITHOUT tools
    print("\n" + "=" * 70)
    print(f"MAX_STEPS ({MAX_STEPS}) reached -> forcing a final answer without tools")
    messages.append({"role": "user", "content":
        "Step limit reached. Write your final answer now using ONLY the information already gathered. "
        "State clearly what is confirmed and what could not be confirmed."})
    resp = ollama.chat(model=MODEL, messages=messages, options={"num_ctx": NUM_CTX})
    trace.append({"step": MAX_STEPS + 1, "thought": "", "action": None,
                  "observation": None, "decision": "forced final answer (step limit)"})
    return strip_think(resp.message.content or ""), trace, retrieved


async def main():
    question = sys.argv[1] if len(sys.argv) > 1 else CHALLENGE
    print("QUESTION:", question)
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("MCP tools:", [t.name for t in tools])
            answer, trace, retrieved = await react(question, session, tools)

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    print(answer)

    cited = set(re.findall(CITE_RE, answer))
    print("\nFiles actually retrieved:", sorted(retrieved))
    print("Files cited in the answer:", sorted(cited))
    unverified = sorted(cited - retrieved)
    if unverified:
        print("WARNING: cited but never retrieved:", unverified)

    os.makedirs("part_d", exist_ok=True)
    out = f"part_d/trace_{int(time.time())}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"question": question, "answer": answer, "trace": trace}, f, indent=2)
    print("Trace saved to", out)


if __name__ == "__main__":
    asyncio.run(main())
