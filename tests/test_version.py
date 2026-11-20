from importlib.metadata import version

import dash_faithkit


def test_version_matches_metadata():
    assert dash_faithkit.__version__ == version("dash-faithkit")
