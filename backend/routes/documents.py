import os
from collections import defaultdict

from flask import Blueprint, jsonify, request, send_from_directory, abort

from config import Config
from rag.vectorstore import get_store
from rag.embeddings import embed_query

documents_bp = Blueprint("documents", __name__)


@documents_bp.route("/api/documents", methods=["GET"])
def list_documents():
    store = get_store()
    counts = defaultdict(int)
    for m in store.metadata:
        counts[m["source"]] += 1

    docs = []
    for filename, info in sorted(store.manifest.items()):
        docs.append({
            "filename": filename,
            "chunk_count": counts.get(filename, 0),
            "indexed_at": info.get("mtime"),
        })
    return jsonify({"documents": docs, "total": len(docs)})


@documents_bp.route("/api/documents/<path:filename>", methods=["GET"])
def get_document(filename):
    # Guard against path traversal — only serve files that are actually indexed.
    store = get_store()
    safe_name = os.path.basename(filename)
    if safe_name not in store.manifest:
        abort(404)
    return send_from_directory(Config.REPORTS_DIR, safe_name, as_attachment=False)


@documents_bp.route("/api/search", methods=["GET"])
def search_reports():
    query = (request.args.get("q") or "").strip()
    if not query:
        return jsonify({"error": "q parameter is required"}), 400

    top_k = min(int(request.args.get("top_k", 10)), 30)
    store = get_store()
    if store.total_chunks() == 0:
        return jsonify({"results": []})

    query_vec = embed_query(query)
    results = store.search(query_vec, top_k=top_k)
    results = [r for r in results if r["score"] >= Config.MIN_SIMILARITY]

    return jsonify({
        "results": [
            {
                "source": r["source"],
                "page": r.get("page"),
                "score": round(r["score"], 3),
                "snippet": r["text"][:320] + ("…" if len(r["text"]) > 320 else ""),
            }
            for r in results
        ]
    })
