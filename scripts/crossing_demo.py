"""Include a fresh PyRecEst replay in each MkDocs build."""

import runpy
from pathlib import Path

from mkdocs.structure.files import File


def on_files(files, config):
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "basic"
        / "crossing_extended_objects.py"
    )
    render_html = runpy.run_path(str(example))["render_html"]
    files.append(File.generated(config, "assets/crossing.html", content=render_html()))
