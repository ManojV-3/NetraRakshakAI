"""Local launcher for the NetraRakshak AI web application."""

from __future__ import annotations

import os
import uvicorn


def main() -> None:
    """Start the FastAPI server with Uvicorn."""
    host = os.environ.get("NETRARAKSHAK_HOST", "127.0.0.1")
    port = int(os.environ.get("NETRARAKSHAK_PORT", "8000"))
    uvicorn.run("src.netrarakshak.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
