"""Part A improvement: whole-file retrieval vs heading-based chunking."""
import os
os.environ["TQDM_DISABLE"] = "1"

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DOCS = Path("/workspace/data/documents")
MODEL = "intfloat/multilingual-e5-small"
DOC_PREFIX = "passage: "
QUERY_PREFIX = "query: "
TOP_K = 3

# (question, expected file, expected section or None if the docs do not answer it)
TESTS = [
    ("Can I bring my cat?", "faq.txt", "ANIMALS"),
    ("What time do you open on Sunday?", "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Is the cafe wheelchair accessible?", None, None),
    ("Which items contain nuts?", "allergens.txt", "NUTS"),
    ("What vegan food do you have?", "allergens.txt", "WITHOUT ANIMAL PRODUCTS"),
    ("Do you have oat milk?", "allergens.txt", "WITHOUT MILK"),
    ("Where can I park?", "hours_access.txt", "PARKING AND BICYCLES"),
]


def is_heading(line):
    s = line.strip()
    return bool(s) and len(s) < 40 and s == s.upper() and any(c.isalpha() for c in s)


def chunk_file(text):
    """Split one document into (heading, body) chunks. Returns (title, chunks)."""
    lines = text.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    title = lines[start].strip()
    chunks = []
    heading, body = None, []
    for line in lines[start + 1:]:
        if is_heading(line):
            if heading and "".join(body).strip():
                chunks.append((heading, "\n".join(body).strip()))
            heading, body = line.strip(), []
        else:
            body.append(line)
    if heading and "".join(body).strip():
        chunks.append((heading, "\n".join(body).strip()))
    return title, chunks


def main():
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.txt"))}
    ef = SentenceTransformerEmbeddingFunction(model_name=MODEL)
    client = chromadb.Client()

    whole = client.create_collection(name="cafe_whole", embedding_function=ef)
    whole.add(
        ids=list(files),
        documents=[DOC_PREFIX + t for t in files.values()],
        metadatas=[{"source": n} for n in files],
    )

    ids, docs, metas = [], [], []
    for name, text in files.items():
        title, chunks = chunk_file(text)
        for i, (heading, body) in enumerate(chunks):
            ids.append(f"{name}#{i}")
            docs.append(DOC_PREFIX + f"{title}\n{heading}\n{body}")
            metas.append({"source": name, "heading": heading, "chunk": i})
    chunked = client.create_collection(name="cafe_chunked", embedding_function=ef)
    chunked.add(ids=ids, documents=docs, metadatas=metas)

    print(f"Whole-file collection: {whole.count()} items")
    print(f"Chunked collection:    {chunked.count()} items")

    m = {"w_file1": 0, "w_file3": 0, "c_file1": 0, "c_sec1": 0, "c_sec3": 0, "n": 0}
    w_chars, c_chars, n_len = 0, 0, 0

    for q, exp_file, exp_head in TESTS:
        w = whole.query(query_texts=[QUERY_PREFIX + q], n_results=TOP_K)
        c = chunked.query(query_texts=[QUERY_PREFIX + q], n_results=TOP_K)
        w_src = [x["source"] for x in w["metadatas"][0]]
        c_src = [x["source"] for x in c["metadatas"][0]]
        c_head = [x["heading"] for x in c["metadatas"][0]]

        print("\n" + "=" * 70)
        tag = f"{exp_file} / {exp_head}" if exp_file else "NOT IN DOCUMENTS"
        print(f"Q: {q}   [expected: {tag}]")
        print("  WHOLE-FILE:")
        for d, s in zip(w["distances"][0], w_src):
            print(f"    {d:.3f}  {s}")
        print("  CHUNKED:")
        for d, s, h in zip(c["distances"][0], c_src, c_head):
            mark = "   <-- expected" if (s == exp_file and h == exp_head) else ""
            print(f"    {d:.3f}  {s} / {h}{mark}")
        top = c["documents"][0][0].replace(DOC_PREFIX, "", 1).replace("\n", " | ")
        print(f"  Top chunk text: {top[:200]}")

        if exp_file:
            m["n"] += 1
            m["w_file1"] += w_src[0] == exp_file
            m["w_file3"] += exp_file in w_src
            m["c_file1"] += c_src[0] == exp_file
            m["c_sec1"] += (c_src[0], c_head[0]) == (exp_file, exp_head)
            m["c_sec3"] += (exp_file, exp_head) in list(zip(c_src, c_head))
            n_len += 1
            w_chars += len(w["documents"][0][0])
            c_chars += len(c["documents"][0][0])

    n = m["n"]
    print("\n" + "=" * 70)
    print(f"SUMMARY over {n} questions that the documents can answer")
    print(f"  Whole-file: right file at rank 1: {m['w_file1']}/{n}, in top {TOP_K}: {m['w_file3']}/{n}")
    print(f"  Chunked:    right file at rank 1: {m['c_file1']}/{n}")
    print(f"  Chunked:    right SECTION at rank 1: {m['c_sec1']}/{n}, in top {TOP_K}: {m['c_sec3']}/{n}")
    print(f"  Avg characters returned at rank 1: whole-file {w_chars // n_len}, chunked {c_chars // n_len}")


if __name__ == "__main__":
    main()
