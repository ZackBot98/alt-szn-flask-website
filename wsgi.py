"""WSGI entry point: `gunicorn -c gunicorn.conf.py wsgi:app` (Render) or `python wsgi.py` (local)."""

import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # No reloader: it would import the app twice and start two refreshers.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")),
            debug=os.getenv("FLASK_DEBUG") == "1", use_reloader=False)
