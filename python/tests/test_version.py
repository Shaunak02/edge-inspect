import re

import edge_inspect


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", edge_inspect.__version__)
