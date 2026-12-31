import json
from pathlib import Path
import re

RELEASE = Path(__file__).resolve().parent.parent / "library" / "release.json"


def test_release_names_a_tag_for_every_repository():
    data = json.loads(RELEASE.read_text())
    assert re.fullmatch(r"20\d\d\.\d+", data["release"])
    for name, tags in data["repositories"].items():
        assert tags, name
        for tag in tags:
            assert re.fullmatch(r"v\d+\.\d+\.\d+(-bot|-sim)?|20\d\d\.\d+", tag), (name, tag)
