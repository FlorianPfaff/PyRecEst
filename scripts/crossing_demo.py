"""Generate the planar and spatial tracking replays during each MkDocs build."""

import runpy
from pathlib import Path

from mkdocs.structure.files import File

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "basic"
REPLAYS = {
    "crossing_extended_objects.py": "assets/crossing.html",
    "crossing_ellipsoids.py": "assets/crossing-ellipsoids.html",
}


def on_files(files, config):
    for script, destination in REPLAYS.items():
        render_html = runpy.run_path(str(EXAMPLES / script))["render_html"]
        files.append(File.generated(config, destination, content=render_html()))
