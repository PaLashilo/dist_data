import pytest

from src.spark_utils import build_spark


@pytest.fixture(scope="session")
def spark():
    resources = {
        "master": "local[2]",
        "driver_memory": "2g",
        "driver_max_result_size": "1g",
        "shuffle_partitions": 4,
        "data_partitions": 4,
        "app_name": "hw7-tests",
        "ui_enabled": False,
        "event_log_enabled": False,
        "task_max_failures": 1,
    }
    session = build_spark(resources, app_suffix="tests", enable_ui=False)
    yield session
    session.stop()
