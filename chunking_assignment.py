"""
Week 6 - Day 3 (First Half): Chunking strategies
Task 1: fixed / sentence / recursive chunking
Task 2: choosing chunk size by experiment (hit rate @3)
Bonus : markdown-header chunking

Install:
    pip install pypdf tiktoken langchain-text-splitters sentence-transformers numpy pandas matplotlib

Run:
    python chunking_assignment.py
"""
import re
import numpy as np
import pandas as pd
import tiktoken
import matplotlib.pyplot as plt
from pypdf import PdfReader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
PDF_PATH = "report.pdf"          # <-- your 10-page PDF
EMBED_MODEL = "all-MiniLM-L6-v2"   # same model as Day 1/2 (384-d)
ENC = tiktoken.get_encoding("cl100k_base")

# <-- Fill in 10 questions and the 1-based PDF page where the answer is.
QUESTIONS = [
    ("Question 1 ...", 1),
    ("Question 2 ...", 2),
    ("Question 3 ...", 3),
    ("Question 4 ...", 4),
    ("Question 5 ...", 5),
    ("Question 6 ...", 6),
    ("Question 7 ...", 7),
    ("Question 8 ...", 8),
    ("Question 9 ...", 9),
    ("Question 10 ...", 10),
]


# ----------------------------------------------------------------------
# PDF extraction
# ----------------------------------------------------------------------
def extract_pages(path):
    reader = PdfReader(path)
    return [(p.extract_text() or "").strip() for p in reader.pages]


# ----------------------------------------------------------------------
# TASK 1 - chunkers
# ----------------------------------------------------------------------
def n_tokens(text):
    return len(ENC.encode(text))


def _windows(n, size, overlap):
    """Yield (start, end) token windows with overlap."""
    assert 0 <= overlap < size
    step = size - overlap
    start = 0
    while start < n:
        end = min(start + size, n)
        yield start, end
        if end == n:
            break
        start += step


def fixed_chunks(text, size, overlap):
    """Token-based fixed-size chunking with overlap."""
    ids = ENC.encode(text)
    return [ENC.decode(ids[s:e]) for s, e in _windows(len(ids), size, overlap)]


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text) if s]


def sentence_chunks(text, max_tokens):
    """Group whole sentences until max_tokens is reached (never cuts a sentence)."""
    chunks, cur, cur_tok = [], [], 0
    for sent in split_sentences(text):
        t = n_tokens(sent)
        if cur and cur_tok + t > max_tokens:
            chunks.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(sent)
        cur_tok += t
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def recursive_chunks(text, size=512, overlap=50, by_tokens=False):
    if by_tokens:  # size measured in tiktoken tokens (fair comparison)
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base", chunk_size=size, chunk_overlap=overlap
        )
    else:          # exactly as in the assignment (size measured in characters)
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_text(text)


def show_sentence_cut(chunks):
    """Find a fixed-size chunk boundary that cuts a sentence in half."""
    for i in range(len(chunks) - 1):
        end = chunks[i].rstrip()
        if end and end[-1] not in ".!?\"'":
            print("\n--- Sentence cut in half by fixed-size chunking ---")
            print(f"Chunk {i} ENDS with  : ...{end[-150:]!r}")
            print(f"Chunk {i+1} STARTS with: {chunks[i+1][:150]!r}...")
            return
    print("No mid-sentence cut found (unlikely).")


def task1(full_text):
    print("=" * 70, "\nTASK 1 - Chunking implementations\n", "=" * 70)
    print(f"Total tokens in document: {n_tokens(full_text)}")

    f256 = fixed_chunks(full_text, 256, 32)
    f512 = fixed_chunks(full_text, 512, 50)
    s512 = sentence_chunks(full_text, 512)
    r512_chars = recursive_chunks(full_text, 512, 50, by_tokens=False)
    r512_tok = recursive_chunks(full_text, 512, 50, by_tokens=True)

    print(
        f"\nFixed 256/32: {len(f256)} chunks | Fixed 512/50: {len(f512)} chunks | "
        f"Recursive 512/50 (chars): {len(r512_chars)} chunks | "
        f"Recursive 512/50 (tokens): {len(r512_tok)} chunks | "
        f"Sentence 512: {len(s512)} chunks"
    )

    # comparison table
    def stats(name, chunks):
        toks = [n_tokens(c) for c in chunks]
        ends_clean = sum(c.rstrip()[-1:] in ".!?" for c in chunks)
        return {
            "method": name,
            "chunks": len(chunks),
            "avg_tokens": round(np.mean(toks), 1),
            "max_tokens": max(toks),
            "min_tokens": min(toks),
            "% ending at sentence end": round(100 * ends_clean / len(chunks), 1),
        }

    df = pd.DataFrame([
        stats("Fixed 256/32", f256),
        stats("Fixed 512/50", f512),
        stats("Sentence 512", s512),
        stats("Recursive 512/50 (chars)", r512_chars),
        stats("Recursive 512/50 (tokens)", r512_tok),
    ])
    print("\n", df.to_string(index=False))
    df.to_csv("task1_comparison.csv", index=False)

    show_sentence_cut(f256)


# ----------------------------------------------------------------------
# TASK 2 - chunk size experiment
# ----------------------------------------------------------------------
def page_aware_chunks(pages, size, overlap):
    """
    Fixed token chunks over the whole document, remembering which pages each
    chunk overlaps. Returns list of (text, set_of_pages_1_based).
    """
    all_ids, tok_page = [], []
    for pno, ptxt in enumerate(pages, start=1):
        ids = ENC.encode(ptxt + "\n")
        all_ids.extend(ids)
        tok_page.extend([pno] * len(ids))

    out = []
    for s, e in _windows(len(all_ids), size, overlap):
        out.append((ENC.decode(all_ids[s:e]), set(tok_page[s:e])))
    return out


def task2(pages):
    print("\n" + "=" * 70, "\nTASK 2 - Choosing chunk size by experiment\n", "=" * 70)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    # MiniLM supports up to 512 word-pieces; anything longer is truncated.
    model.max_seq_length = 512

    q_texts = [q for q, _ in QUESTIONS]
    q_pages = [p for _, p in QUESTIONS]
    q_emb = model.encode(q_texts, normalize_embeddings=True)

    sizes = [128, 256, 512, 1024]
    rows, detail = [], {}
    for size in sizes:
        overlap = max(1, size // 10)  # ~10% overlap
        chunks = page_aware_chunks(pages, size, overlap)
        texts = [c[0] for c in chunks]
        chunk_pages = [c[1] for c in chunks]
        c_emb = model.encode(texts, normalize_embeddings=True, batch_size=32)

        sims = q_emb @ c_emb.T                      # cosine (vectors normalised)
        top3 = np.argsort(-sims, axis=1)[:, :3]

        hits = []
        for qi, idxs in enumerate(top3):
            retrieved_pages = set().union(*[chunk_pages[i] for i in idxs])
            hits.append(q_pages[qi] in retrieved_pages)

        hit_rate = sum(hits) / len(hits)
        rows.append({
            "chunk_size": size,
            "overlap": overlap,
            "num_chunks": len(chunks),
            "hits": f"{sum(hits)}/{len(hits)}",
            "hit_rate@3": round(hit_rate, 2),
        })
        detail[size] = hits

    df = pd.DataFrame(rows)
    print("\nHit-rate table:\n", df.to_string(index=False))
    df.to_csv("hit_rate_table.csv", index=False)

    # per-question detail
    det = pd.DataFrame(detail, index=[f"Q{i+1} (p{p})" for i, p in enumerate(q_pages)])
    print("\nPer-question hits:\n", det.replace({True: "Y", False: "N"}).to_string())

    # plot
    plt.figure(figsize=(6, 4))
    plt.plot(df["chunk_size"], df["hit_rate@3"], marker="o")
    plt.xscale("log", base=2)
    plt.xticks(sizes, [str(s) for s in sizes])
    plt.ylim(0, 1.05)
    plt.xlabel("Chunk size (tokens)")
    plt.ylabel("Hit rate @ top-3")
    plt.title("Hit rate vs chunk size")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("hit_rate_vs_chunk_size.png", dpi=150)
    print("\nSaved: hit_rate_vs_chunk_size.png, hit_rate_table.csv")

    print(
        "\nNOTE: a hit means the correct page is among the pages covered by the top-3 chunks.\n"
        "Bigger chunks span more pages, so they get an 'easier' hit. Mention this bias\n"
        "in your discussion, and also consider the context/noise sent to the LLM."
    )


# ----------------------------------------------------------------------
# BONUS - markdown header chunking
# ----------------------------------------------------------------------
SAMPLE_MD = """# Product Guide
Intro text about the product.

## Installation
### Windows
Download the installer and run it.
### Linux
Use the package manager to install.

## Usage
### Basic commands
Run `tool start` to begin.
### Advanced options
Use flags to customise behaviour.
"""


def bonus_markdown(md_text=SAMPLE_MD):
    print("\n" + "=" * 70, "\nBONUS - Markdown-header chunking\n", "=" * 70)
    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    md_docs = md_splitter.split_text(md_text)

    print(f"Markdown-header chunks: {len(md_docs)}")
    for i, d in enumerate(md_docs):
        print(f"[{i}] metadata={d.metadata} | text={d.page_content!r}")

    fixed = fixed_chunks(md_text, 20, 0)
    print(f"\nFixed 20-token chunks on same text: {len(fixed)}")
    for i, c in enumerate(fixed):
        print(f"[{i}] {c!r}")

    print(
        "\nObservation: header-based chunks keep each section intact and attach the\n"
        "heading path as metadata (useful for filtering / citations), while fixed-size\n"
        "chunks ignore structure and can mix or split sections."
    )


# ----------------------------------------------------------------------
if __name__ == "__main__":
    pages = extract_pages(PDF_PATH)
    full_text = "\n".join(pages)
    task1(full_text)
    task2(pages)
    bonus_markdown()  # or bonus_markdown(open("your_file.md", encoding="utf-8").read())


