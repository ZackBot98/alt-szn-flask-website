"""
Gunicorn settings for Render (startCommand in render.yaml).

One worker on purpose. The market data cache and its refresher thread live in
the worker process; a second worker would run its own refresher and double
the CoinGecko calls against the 10k/month Demo budget. Pages render from
memory, so threads give plenty of concurrency.
"""

import os

bind = f"0.0.0.0:{os.getenv('PORT', '8000')}"

workers = 1
worker_class = "gthread"
threads = int(os.getenv("GUNICORN_THREADS", "8"))

# Not preloaded: the refresher thread must start inside the worker (threads
# do not survive fork). No max_requests recycling, which would restart the
# worker and drop its in-memory state.
preload_app = False

timeout = int(os.getenv("GUNICORN_TIMEOUT", "30"))
graceful_timeout = 20
keepalive = 5
