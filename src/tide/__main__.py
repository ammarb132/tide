"""``python -m tide`` delegates to the unified Round 11 conductor CLI."""
from __future__ import annotations

from .conductor import main

if __name__ == "__main__":
    raise SystemExit(main())
