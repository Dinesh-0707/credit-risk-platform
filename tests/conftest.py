import copy

import pytest
from synthetic import generate

from creditrisk.config import Paths, load_config
from creditrisk.pipeline import run


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="session")
def small_config():
    config = copy.deepcopy(load_config())
    config["training"].update(cv_folds=3, logistic_c_grid=[0.1], early_stopping_rounds=20)
    config["training"]["lightgbm"].update(n_estimators=150, learning_rate=0.05, min_child_samples=20)
    config["evaluation"].update(bootstrap_samples=50, min_group_size=50, min_group_events=5)
    return config


@pytest.fixture(scope="session")
def trained(raw_dir, small_config, tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    paths = Paths.build(raw_dir, work)
    summary = run(small_config, paths, log=lambda *_: None)
    return work, paths, summary
