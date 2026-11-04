import os
import socket
import pytest

# Initialize FAISS C++ extension before any subprocess pipe handle manipulation on Windows
try:
    import faiss
except Exception:
    pass

# Ensure hermetic offline mode for test suite
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")
    config.addinivalue_line("markers", "network: mark test as requiring external network access")


def pytest_collection_modifyitems(config, items):
    marker_expr = config.getoption("-m")
    if not marker_expr or "slow" not in marker_expr:
        skip_slow = pytest.mark.skip(reason="need -m slow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def block_external_sockets(request):
    """Autouse fixture that blocks outbound socket connections unless marked 'slow' or 'network'."""
    if "slow" in request.keywords or "network" in request.keywords:
        yield
        return

    orig_connect = socket.socket.connect
    orig_create_connection = socket.create_connection

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) and len(address) > 0 else str(address)
        if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
            return orig_connect(self, address)
        raise RuntimeError(
            f"Network socket blocked during fast test suite execution (attempted connection to {address}). "
            "Mark test with @pytest.mark.network or @pytest.mark.slow if network access is intended."
        )

    def guarded_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and len(address) > 0 else str(address)
        if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
            return orig_create_connection(address, *args, **kwargs)
        raise RuntimeError(
            f"Network socket blocked during fast test suite execution (attempted connection to {address}). "
            "Mark test with @pytest.mark.network or @pytest.mark.slow if network access is intended."
        )

    socket.socket.connect = guarded_connect
    socket.create_connection = guarded_create_connection
    try:
        yield
    finally:
        socket.socket.connect = orig_connect
        socket.create_connection = orig_create_connection


@pytest.fixture(autouse=True)
def fail_if_evaluation_results_created():
    """Ensure no test newly creates 'evaluation_results/' in the workspace root."""
    eval_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation_results")
    existed_before = os.path.exists(eval_dir)
    yield
    if not existed_before and os.path.exists(eval_dir):
        pytest.fail(
            "Test created 'evaluation_results/' directory! "
            "All EvaluationRunner instances in tests must specify out_dir=tmp_path."
        )
