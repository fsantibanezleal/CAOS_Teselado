import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="session", autouse=True)
def _few_threads():
    """Tiny networks run several times faster on a few threads than on every core of a loaded machine."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(2, before))
    yield
    torch.set_num_threads(before)
