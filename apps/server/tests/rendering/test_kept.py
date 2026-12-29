"""The models that a worker keeps (see KeptModels)."""

import numpy as np
import pytest

from gbkfit_server.processes.memory import memory_used
from gbkfit_server.rendering.kept import KeptModels, LoadedModel
from gbkfit_server.workspace.file_states import NO_FILES, FileStates


MB = 2 ** 20


class Loader:
    """What loads models, of a size, and counts them."""

    def __init__(self, models):
        self._models = models
        self.loaded = []

    def __call__(self, key, nbytes=0, files=NO_FILES):
        def load():
            self.loaded.append(key)
            model = LoadedModel(files)
            model.values = np.ones(nbytes, np.uint8)
            return model
        model = self._models.get(key, load)
        self._models.trim(None)
        return model


def test_the_models_used_last_are_kept():
    models = KeptModels(most=2)
    get = Loader(models)
    first = get('a')
    get('b')
    assert get('a') is first
    get('c')
    assert models.keys == ('a', 'c')
    get('b')
    assert get.loaded == ['a', 'b', 'c', 'b']
    models.close()
    assert models.keys == ()


def test_a_model_whose_file_changes_is_loaded_again(tmp_path):
    file = tmp_path / 'data.fits'
    file.write_text('one')
    files = FileStates.of([str(file)], file.stat().st_mtime_ns + 10 ** 9)
    get = Loader(KeptModels())
    first = get('a', files=files)
    assert get('a') is first
    file.write_text('another')
    assert get('a') is not first
    assert get.loaded == ['a', 'a']


@pytest.mark.skipif(memory_used() == 0, reason="the memory is not known")
def test_models_are_kept_while_there_is_room():
    # Two are more than there is room for, and so is the last alone
    models = KeptModels(nbytes=300 * MB)
    get = Loader(models)
    get('a', 200 * MB)
    get('b', 200 * MB)
    assert models.keys == ('b',)
    get('c', 400 * MB)
    assert models.keys == ()


def test_the_models_kept_are_all_on_one_driver():
    models = KeptModels()
    get = Loader(models)
    models.be_on(None)
    get('a')
    models.be_on(None)
    assert models.keys == ('a',)
    models.be_on(0)
    assert models.keys == ()
