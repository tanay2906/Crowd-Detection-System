#!/usr/bin/env python3
"""
CrowdVision — Web Server Runner.

Launches the FastAPI + Uvicorn server hosting the web dashboard on localhost.
"""

from __future__ import annotations

import argparse
import sys
import uvicorn


import socket


def get_local_ip() -> str:
    """Detect LAN IP address for network devices."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the CrowdVision Web Dashboard.")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server host IP (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        default=False,
        help="Enable auto-reload on code change",
    )
    args = parser.parse_args()
    local_ip = get_local_ip()

    print("\n" + "=" * 60)
    print("  [*] CrowdVision Web Dashboard Starting")
    print(f"  [*] Local Access (This PC):    http://localhost:{args.port}")
    print(f"  [*] Phone / Network Access:     http://{local_ip}:{args.port}")
    print("=" * 60 + "\n")

    uvicorn.run(
        "web_app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
