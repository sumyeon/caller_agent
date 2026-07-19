"""Browser-based chat UI for manual agent testing.

For **testers** (browser only, nothing to install locally)::

    python -m agent.web_tester.host

Share ``http://<your-server>:8901/`` — testers just open the link.

For local dev (UI-only, agent runs separately on another port)::

    python -m agent.main
    python -m agent.web_tester
"""

from .app import app

__all__ = ["app"]
