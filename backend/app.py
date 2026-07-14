import logging

from flask import Flask, jsonify
from flask_cors import CORS

from config import Config
from routes.health import health_bp
from routes.chat import chat_bp
from routes.documents import documents_bp
from routes.upload import upload_bp

logging.basicConfig(level=logging.INFO)


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

    CORS(app, origins=Config.CORS_ORIGINS, supports_credentials=False)

    app.register_blueprint(health_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(documents_bp)
    app.register_blueprint(upload_bp)

    @app.route("/")
    def root():
        return jsonify({"service": "cnarmada-chatbot-api", "status": "running"})

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"error": "Request too large."}), 413

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not found."}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
