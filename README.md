\# Assignment 03: Knowledge Assistant Bot (The Wandering Kettle)



AI Engineering practical: RAG, MCP and a ReAct agent.

Student: Adina Faraz (23k-0008)



The starter project is https://github.com/t-ishii66/mcp-rag-from-scratch. Its base files are included

(`src/`, `steps/`, `tools/`, `data/`, `tests/`, Docker files) so the code runs. My own work is in:



\- `part\_a/` retrieval improvement (heading-based chunking) and its comparison

\- `part\_c/` grounded-answer safeguard test

\- `part\_d/` the ReAct agent and its error-handling demo

\- `evidence/` terminal output of every run used in the report



\## Requirements



Docker Desktop (about 20 GB free disk) and an internet connection for the first downloads.

Everything runs inside Docker. Nothing else needs to be installed.



\## Setup



```

docker compose build app

docker compose up -d

docker compose exec ollama ollama pull qwen3:1.7b

```



The embedding model (about 470 MB) is downloaded from huggingface.co the first time it is used.

If huggingface.co answers with HTTP 429 (rate limit), try a different network and run again.



Build the vector index once. `tools/query\_chromadb.py` skips indexing when the ChromaDB folder

already exists, and a fresh Docker volume creates that folder empty, so build it explicitly:



```

docker compose exec app uv run python -c "from pathlib import Path; from server.indexer import index\_documents; from server.config import CONFIG; index\_documents(documents\_path=Path(CONFIG\['documents\_path']), chroma\_path=Path(CONFIG\['chroma\_path']))"

```



After the first download the models are cached in Docker volumes. Do not run `docker compose down -v`,

because it deletes them. Adding `-e HF\_HUB\_OFFLINE=1` after `exec` (before `app`) makes a run skip network checks.



\## How to run each part



Part A (RAG pipeline):

```

docker compose exec app uv run python steps/01\_chromadb.py

docker compose exec app uv run python tools/query\_chromadb.py

docker compose exec app uv run python part\_a/chunk\_compare.py

docker compose exec app uv run python part\_a/cat\_check.py

```



Part B (MCP):

```

docker compose exec app uv run python steps/02\_mcp\_raw.py

docker compose exec app uv run python steps/03\_mcp\_sdk.py

```



Part C (LLM + RAG):

```

docker compose exec app uv run python steps/04\_rag.py

docker compose exec app uv run python -m client.main

docker compose exec app uv run python part\_c/rag\_guard.py

```



Part D (ReAct agent). With no argument it runs the challenge request; otherwise it uses the question you pass:

```

docker compose exec app uv run python part\_d/react\_agent.py

docker compose exec app uv run python part\_d/react\_agent.py "How much is a flat white?"

docker compose exec app uv run python part\_d/error\_demo.py

```



The agent calls the LLM several times on CPU, so the challenge request takes several minutes.

Each run saves its trace as `part\_d/trace\_<timestamp>.json`.



\## Design of the ReAct agent (`part\_d/react\_agent.py`)



\- The loop is written by hand in Python. No agent framework is used.

\- Each iteration the LLM chooses either a tool call or a final answer. The application, not the LLM,

&#x20; executes the tool through the MCP client (`session.call\_tool`).

\- The tool call and its result are appended to the message history, so the next decision sees them.

\- Only the first tool call of each LLM turn is executed, so the model has to read a result before the next call.

\- Safeguards: `MAX\_STEPS` limit with a forced final answer, unknown tool names, malformed or missing

&#x20; arguments, tool exceptions and timeouts (all returned to the LLM as an `ERROR:` observation),

&#x20; a repeated-call guard, `top\_k` capped by the application, a planning step with a coverage check,

&#x20; and a citation check on the final answer.

\- Earlier versions are kept as `react\_agent\_v\*.py` to show how the agent changed between runs.



\## Evidence files (`evidence/`)



\- `part\_a\_\*`: pipeline run, five test questions, whole-file vs chunked comparison, cat-question diagnostic

\- `part\_b\_\*`: raw JSON-RPC exchange and SDK client run

\- `part\_c\_\*`: LLM + RAG run, six questions, safeguard test

\- `part\_d\_challenge\_run1..4`: the challenge request with successive agent versions

\- `part\_d\_simple\_run\*`: single-question runs

\- `part\_d\_error\_demo`: error-handling cases



\## Environment note



Docker Hub was not reachable from my network, so Docker Desktop was configured with the registry mirror

`https://mirror.gcr.io` (Settings, Docker Engine: `"registry-mirrors": \["https://mirror.gcr.io"]`).

This is not needed on a network that can reach Docker Hub.



\## Known limitations



\- The agent uses qwen3:1.7b. It follows the loop and selects tools reliably in my runs, but its final

&#x20; answers still contained mistakes: the cat in the challenge request is not covered by the documents

&#x20; (they only mention dogs), and the answer treated the dog rule as if it applied.

\- The citation check only verifies that a cited file was retrieved, not that the cited file contains the fact.

\- The MCP server returns whole files. The chunking improvement is in `part\_a/` only and is not wired into the server.

\- Results vary from run to run.

