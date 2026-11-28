"""Одна локальная сессия Spark на все распределённые тесты."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

from src.spark_utils import create_spark


@pytest.fixture(scope="session")
def spark():
    session = create_spark(
        app_name="homework05-tests",
        master="local[2]",
        driver_memory="1g",
        executor_memory="1g",
        shuffle_partitions=4,
        show_progress=False,
    )
    yield session
    session.stop()
