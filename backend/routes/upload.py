import os

from flask import Blueprint, jsonify, request

from config import Config
from rag.loaders import is_supported
from rag.ingest import index_file
from rag.vectorstore import get_store

upload_bp = Blueprint("upload", __name__)


def _authorized(req):
    if not Config.ADMIN_TOKEN:
        return False  # admin upload is disabled unless ADMIN_TOKEN is explicitly set
    return req.headers.get("X-Admin-Token") == Config.ADMIN_TOKEN


@upload_bp.route("/api/admin/upload", methods=["POST"])
def upload_report():
    """
    Add a new report without redeploying: POST a multipart file with
    header 'X-Admin-Token: <ADMIN_TOKEN>'.

    NOTE: On Render's free tier, disk is not guaranteed to persist across
    deploys/restarts. This endpoint is best used either (a) on a paid
    Render tier with a persistent disk attached, or (b) as a convenience
    for adding a report between deploys, followed by committing the same
    file into data/reports/ in git so it survives the next deploy.
    """
    if not _authorized(request):
        return jsonify({"error": "unauthorized"}), 401

    if "file" not in request.files:
        return jsonify({"error": "file is required (multipart/form-data, field name 'file')"}), 400

    file = request.files["file"]
    filename = os.path.basename(file.filename or "")
    if not filename or not is_supported(filename):
        return jsonify({"error": "unsupported file type — use PDF, DOCX, or TXT"}), 400

    os.makedirs(Config.REPORTS_DIR, exist_ok=True)
    filepath = os.path.join(Config.REPORTS_DIR, filename)
    file.save(filepath)

    store = get_store()
    store.remove_source(filename)
    chunk_count = index_file(store, filepath, filename)
    store.save()

    return jsonify({
        "message": f"Indexed {filename} successfully.",
        "filename": filename,
        "chunks_added": chunk_count,
    })
