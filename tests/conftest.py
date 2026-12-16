import pytest

from labelforge.models import ProjectConfig
from labelforge.store import Store


@pytest.fixture
def store():
    return Store()


@pytest.fixture
def clf_project(store):
    return store.create_project(ProjectConfig(name="sentiment", task_type="classification",
                                              labels=["neg", "neu", "pos"], overlap=2, gold_rate=0.0))
