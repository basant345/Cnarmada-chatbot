from flask import Blueprint, jsonify
from rag.vectorstore import get_store

health_bp = Blueprint("health", __name__)


@health_bp.route("/api/health", methods=["GET"])
def health():
    store = get_store()
    return jsonify({
        "status": "ok",
        "indexed_reports": len(store.list_indexed_sources()),
        "total_chunks": store.total_chunks(),
    })
