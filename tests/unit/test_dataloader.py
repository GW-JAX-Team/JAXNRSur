"""Unit tests for loading surrogate data without network access."""

import time

import h5py
import numpy as np
import pytest
import requests

from jaxnrsur.DataLoader import h5Group_to_dict, load_data


class _FakeResponse:
    status_code = 200

    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error

    def iter_content(self, chunk_size):
        yield from self.chunks
        if self.error is not None:
            raise self.error


def test_broken_download_is_retried_on_next_load(tmp_path, monkeypatch):
    """A download that breaks midway must not leave a file that blocks the next load."""
    good = tmp_path / "good.h5"
    with h5py.File(good, "w") as f:
        f["x"] = [1, 2, 3]
    content = good.read_bytes()

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    broken = _FakeResponse([content[:100]], requests.exceptions.ChunkedEncodingError())
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: broken)
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        load_data("https://example.org/model.h5", "model.h5")

    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: _FakeResponse([content])
    )
    with load_data("https://example.org/model.h5", "model.h5") as f:
        assert f["x"][:].tolist() == [1, 2, 3]


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Record the waits between download attempts instead of sleeping."""
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    return waits


def test_transient_download_errors_are_retried(tmp_path, monkeypatch):
    good = tmp_path / "good.h5"
    with h5py.File(good, "w") as f:
        f["x"] = [1, 2, 3]
    content = good.read_bytes()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    unavailable = requests.Response()
    unavailable.status_code = 503
    responses = iter(
        [
            requests.exceptions.ConnectionError(),
            unavailable,
            _FakeResponse([content]),
        ]
    )

    def get(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(requests, "get", get)
    with load_data("https://example.org/model.h5", "model.h5") as f:
        assert f["x"][:].tolist() == [1, 2, 3]


def test_persistent_download_error_leaves_no_files(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    calls = []

    def get(*args, **kwargs):
        calls.append(1)
        return _FakeResponse([b"partial"], requests.exceptions.ChunkedEncodingError())

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        load_data("https://example.org/model.h5", "model.h5")

    assert len(calls) == 3
    assert sleeps == [10, 20]
    assert list((tmp_path / ".JAXNRSur").iterdir()) == []


def test_load_data_uses_cached_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = tmp_path / ".JAXNRSur"
    cache.mkdir()
    with h5py.File(cache / "model.h5", "w") as f:
        f["x"] = [1, 2, 3]

    def reject_request(*args, **kwargs):
        pytest.fail("A cached model must be loaded without a request")

    monkeypatch.setattr(requests, "get", reject_request)
    with load_data("https://example.org/model.h5", "model.h5") as f:
        assert f["x"][:].tolist() == [1, 2, 3]


def test_load_data_leaves_no_files_on_http_error(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    response = requests.Response()
    response.status_code = 404
    calls = []

    def get(*args, **kwargs):
        calls.append(1)
        return response

    monkeypatch.setattr(requests, "get", get)

    with pytest.raises(KeyError, match="Cannot download data"):
        load_data("https://example.org/model.h5", "model.h5")

    assert len(calls) == 1
    cache = tmp_path / ".JAXNRSur"
    assert not (cache / "model.h5").exists()
    assert not (cache / "model.h5.part").exists()


def test_h5group_to_dict_converts_nested_groups(tmp_path):
    with h5py.File(tmp_path / "model.h5", "w") as f:
        model = f.create_group("model")
        model["data_mean"] = 1.5
        gpr = model.create_group("DICT_GPR_params")
        gpr["alpha_"] = [0.2, -0.5]
        kernel = gpr.create_group("DICT_kernel_")
        kernel["name"] = np.bytes_(b"RBF")
        kernel["length_scale"] = 0.8
        result = h5Group_to_dict(model)

    assert isinstance(result, dict)
    assert result.keys() == {"data_mean", "DICT_GPR_params"}
    assert result["data_mean"] == 1.5
    gpr = result["DICT_GPR_params"]
    assert isinstance(gpr, dict)
    assert gpr.keys() == {"alpha_", "DICT_kernel_"}
    np.testing.assert_array_equal(gpr["alpha_"], [0.2, -0.5])
    assert isinstance(gpr["DICT_kernel_"], dict)
    assert gpr["DICT_kernel_"] == {"name": b"RBF", "length_scale": 0.8}
