"""Run every example a reader can copy: the README, the docs, the tutorial and examples/."""

import json
import re
import runpy
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parent.parent


def markdown_blocks(path):
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


def rst_blocks(path):
    pattern = r"\.\. code-block:: python\n\n((?:[ ]{3}.*\n|\n)+)"
    return [textwrap.dedent(block) for block in re.findall(pattern, path.read_text("utf-8") + "\n")]


def notebook_cells(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


@pytest.mark.parametrize(
    "name,blocks",
    [
        ("README.md", markdown_blocks),
        ("docs/index.rst", rst_blocks),
        ("docs/quickstart.rst", rst_blocks),
        ("docs/performance.rst", rst_blocks),
        ("notebooks/tutorial.ipynb", notebook_cells),
    ],
)
def test_code_blocks_run(name, blocks):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} isn't part of this copy")
    found = blocks(path)
    assert found
    namespace = {}
    for number, code in enumerate(found, 1):
        exec(compile(code, f"{name}, block {number}", "exec"), namespace)
    plt.close("all")


@pytest.mark.parametrize("script", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.name)
def test_example_scripts_run(script):
    runpy.run_path(str(script), run_name="__main__")
