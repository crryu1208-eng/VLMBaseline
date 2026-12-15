import pytest


@pytest.fixture(autouse=True)
def _open_map(request):
    """The module-wide SpatialIndex fixtures are shared by the tests: a block one test reports must not close
    passages for the next (idx.blocks is the one block state of the map)."""
    yield
    if "idx" in request.fixturenames:
        idx = request.getfixturevalue("idx")
        if hasattr(idx, "blocks"):
            idx.blocks.reset()
