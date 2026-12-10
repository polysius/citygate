import pytest

from tests.console.small_run import build_small_settings


@pytest.fixture
def small_settings(tmp_path):
    return build_small_settings(tmp_path)
