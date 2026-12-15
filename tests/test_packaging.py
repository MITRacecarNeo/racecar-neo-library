"""pyproject.toml must describe the library as it is laid out: every module in library/
installable with `pip install -e .`, and every third-party import declared as a dependency."""

import ast
import re
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "library"

# import name -> distribution name, for the third-party packages the simulator side uses.
# library/real/ also imports ROS 2 packages (rclpy, *_msgs, cv_bridge); they come with ROS
# on the physical car and are not pip dependencies.
DISTRIBUTION = {"numpy": "numpy", "cv2": "opencv-python", "pandas": "pandas", "matplotlib": "matplotlib"}


def load_pyproject():
    path = ROOT / "pyproject.toml"
    assert path.is_file(), "pyproject.toml is missing, so `pip install -e` cannot install the library"
    with open(path, "rb") as f:
        return tomllib.load(f)


def top_level_imports(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_every_library_module_is_listed():
    setuptools = load_pyproject()["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"": "library"}
    assert sorted(setuptools["py-modules"]) == sorted(p.stem for p in LIBRARY.glob("*.py"))


def test_every_third_party_import_is_a_dependency():
    project = load_pyproject()["project"]
    declared = {re.split(r"[ <>=!~;\[]", d, maxsplit=1)[0].lower() for d in project["dependencies"]}
    used = set()
    for path in list(LIBRARY.glob("*.py")) + list((LIBRARY / "simulation").glob("*.py")):
        used |= top_level_imports(path) & DISTRIBUTION.keys()
    assert used == DISTRIBUTION.keys()
    missing = {DISTRIBUTION[name] for name in used} - declared
    assert not missing, f"imported but not declared in pyproject.toml: {sorted(missing)}"


def test_requirements_txt_matches_pyproject():
    """requirements.txt (used by the docs build and by `pip install -r`) lists the same runtime ranges."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    runtime = {line.replace(" ", "") for line in lines
               if re.split(r"[ <>=!~;\[]", line.strip(), maxsplit=1)[0] in DISTRIBUTION.values()}
    assert runtime == {d.replace(" ", "") for d in load_pyproject()["project"]["dependencies"]}


def test_supports_python_3_9():
    assert load_pyproject()["project"]["requires-python"] == ">=3.9"
