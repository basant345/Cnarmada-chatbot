"""
Incremental ingestion.

Scans Config.REPORTS_DIR and indexes any file that is new or has changed
since the last run (tracked via manifest.json: filename -> mtime+size).
Unchanged files are skipped entirely — so adding one new report to a
folder of hundreds does NOT require re-embedding everything.

Usage:
    python -m rag.ingest             # incremental (default)
    python -m rag.ingest --rebuild   # wipe and rebuild the whole index
    python -m rag.ingest --file path/to/report.pdf   # index a single file (used by admin upload)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from rag.loaders import load_document, is_supported
from rag.chunking import chunk_document
from rag.embeddings import embed_texts
from rag.vectorstore import get_store, VectorStore

EMBED_BATCH_SIZE = Config.EMBED_BATCH_SIZE


def _embed_with_retry(texts, depth=0):
    """
    Embeds a batch of texts, automatically retrying with smaller sub-batches
    if the embedding backend runs out of memory (common on constrained
    machines with fastembed/onnxruntime). Halves the batch each retry down
    to a single item; if even one item fails, it's skipped with a warning
    rather than aborting the whole ingestion run.
    """
    try:
        return embed_texts(texts)
    except Exception as exc:  # noqa: BLE001 — broad on purpose, see docstring
        if len(texts) == 1:
            print(f"    ! Skipping one chunk — embedding failed even alone: {exc}")
            return [None]
        mid = len(texts) // 2
        print(f"    ! Batch of {len(texts)} failed ({exc}); retrying as two smaller batches...")
        left = _embed_with_retry(texts[:mid], depth + 1)
        right = _embed_with_retry(texts[mid:], depth + 1)
        return left + right


def index_file(store, filepath, filename):
    print(f"  Indexing: {filename}")
    pages = load_document(filepath)
    if not pages:
        print(f"    ! No extractable text found, skipping.")
        return 0

    records = chunk_document(pages, filename)
    if not records:
        print(f"    ! No chunks produced, skipping.")
        return 0

    total = 0
    for i in range(0, len(records), EMBED_BATCH_SIZE):
        batch = records[i:i + EMBED_BATCH_SIZE]
        texts = [r["text"] for r in batch]
        vectors = _embed_with_retry(texts)
        # drop any chunk whose embedding failed even in isolation
        good = [(r, v) for r, v in zip(batch, vectors) if v is not None]
        if good:
            good_records, good_vectors = zip(*good)
            store.add(list(good_records), list(good_vectors))
            total += len(good_records)

    stat = os.stat(filepath)
    store.mark_indexed(filename, stat.st_mtime, stat.st_size, total)
    print(f"    -> {total} chunks")
    return total


def run(rebuild=False, single_file=None):
    os.makedirs(Config.REPORTS_DIR, exist_ok=True)

    if rebuild:
        for path in (Config.FAISS_INDEX_PATH, Config.METADATA_PATH, Config.MANIFEST_PATH):
            if os.path.exists(path):
                os.remove(path)
        store = VectorStore()  # fresh instance after wiping files on disk
    else:
        store = get_store()

    if single_file:
        filename = os.path.basename(single_file)
        store.remove_source(filename)  # in case it's a re-upload/update
        index_file(store, single_file, filename)
        store.save()
        print(f"Done. Total chunks in index: {store.total_chunks()}")
        return

    files = sorted(f for f in os.listdir(Config.REPORTS_DIR) if is_supported(f))
    print(f"Found {len(files)} supported report(s) in {Config.REPORTS_DIR}")

    indexed, skipped = 0, 0
    t0 = time.time()
    for filename in files:
        filepath = os.path.join(Config.REPORTS_DIR, filename)
        stat = os.stat(filepath)
        if not rebuild and store.is_up_to_date(filename, stat.st_mtime, stat.st_size):
            skipped += 1
            continue
        store.remove_source(filename)  # clear stale chunks if this is an update
        index_file(store, filepath, filename)
        indexed += 1

    store.save()
    print(
        f"\nDone in {time.time() - t0:.1f}s — "
        f"indexed {indexed} file(s), skipped {skipped} unchanged file(s). "
        f"Total chunks: {store.total_chunks()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index cNarmada reports into the FAISS vector store.")
    parser.add_argument("--rebuild", action="store_true", help="Wipe and rebuild the entire index.")
    parser.add_argument("--file", type=str, default=None, help="Index a single file (path).")
    args = parser.parse_args()
    run(rebuild=args.rebuild, single_file=args.file)