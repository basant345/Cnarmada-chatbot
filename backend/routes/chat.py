from flask import Blueprint, jsonify, request

from rag.pipeline import answer_question

chat_bp = Blueprint("chat", __name__)

MAX_QUESTION_LEN = 1000
MAX_HISTORY_TURNS = 10


@chat_bp.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("message") or "").strip()
    history = data.get("history") or []

    if not question:
        return jsonify({"error": "message is required"}), 400
    if len(question) > MAX_QUESTION_LEN:
        return jsonify({"error": f"message too long (max {MAX_QUESTION_LEN} characters)"}), 400
    if not isinstance(history, list):
        history = []
    history = history[-MAX_HISTORY_TURNS:]

    try:
        result = answer_question(question, history=history)
    except Exception as exc:  # noqa: BLE001 — surface a clean error to the client
        return jsonify({
            "error": "Something went wrong while generating the answer.",
            "detail": str(exc),
        }), 500

    return jsonify(result)
