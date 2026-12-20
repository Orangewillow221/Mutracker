"""mutracker Web GUI package.

Usage:
    python -m tap_web              # start the server (default 127.0.0.1:8000)
    python -m tap_web --port 8080
"""
from .backend.app import create_app, main

__all__ = ["create_app", "main"]
__version__ = "0.1.0"
