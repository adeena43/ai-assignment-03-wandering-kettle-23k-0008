"""Part A: why does the ANIMALS chunk miss for the cat question?"""
import os
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from chunk_compare import DOCS, MODEL, DOC_PREFIX, QUERY_PREFIX, chunk_file

files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.txt"))}
ef = SentenceTransformerEmbeddingFunction(model_name=MODEL)
col = chromadb.Client().create_collection(name="chunked", embedding_function=ef)

ids, docs, metas = [], [], []
for name, text in files.items():
    title, chunks = chunk_file(text)
    for i, (heading, body) in enumerate(chunks):
        ids.append(f"{name}#{i}")
        docs.append(DOC_PREFIX + f"{title}\n{heading}\n{body}")
        metas.append({"source": name, "heading": heading})
col.add(ids=ids, documents=docs, metadatas=metas)

QUESTIONS = [
    "Can I bring my cat?",
    "Can I bring my dog?",
    "Are pets or animals allowed inside?",
    "Can I sit outside on the terrace with my cat?",
]

for q in QUESTIONS:
    r = col.query(query_texts=[QUERY_PREFIX + q], n_results=5)
    print("\nQ:", q)
    for rank, (d, m) in enumerate(zip(r["distances"][0], r["metadatas"][0]), 1):
        mark = "   <-- ANIMALS" if m["heading"] == "ANIMALS" else ""
        print(f"  {rank}. {d:.3f}  {m['source']} / {m['heading']}{mark}")
