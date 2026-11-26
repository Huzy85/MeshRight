"""The Claude Code plugin files must name the same version as the package."""

import json
from pathlib import Path

from meshright import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_plugin_version_matches_the_package():
    manifest = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["version"] == __version__
    args = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["meshright"]["args"]
    assert f"meshright[mcp]=={__version__}" in args
