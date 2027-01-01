"""Start the single-process production WSGI service."""

import os

from app import app, server_bind_config


def production_config(environ=None):
    environ = os.environ if environ is None else environ
    secret = environ.get("MLBENCH_SESSION_SECRET", "")
    if len(secret) < 32:
        raise ValueError("MLBENCH_SESSION_SECRET must contain at least 32 characters for production.")
    host, port = server_bind_config(environ)
    return host, port


def main():
    from waitress import serve

    host, port = production_config()
    serve(app, host=host, port=port, threads=4)


if __name__ == "__main__":
    main()
