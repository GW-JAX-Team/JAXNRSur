import os
import time

import equinox as eqx
import h5py
import requests
from jaxtyping import Array, Float


class DataLoader(eqx.Module):
    sur_time: Float[Array, " n_sample"]
    modes: list


# Mapping of (l, m) mode tuples to HDF5 dataset keys
h5_mode_tuple: dict[tuple[int, int], str] = {
    (2, 0): "ITEM_6",  # No Imaginary part
    (2, 1): "ITEM_5",
    (2, 2): "ITEM_8",
    (3, 0): "ITEM_3",  # No Real part
    (3, 1): "ITEM_4",
    (3, 2): "ITEM_0",
    (3, 3): "ITEM_2",
    (4, 2): "ITEM_9",
    (4, 3): "ITEM_7",
    (4, 4): "ITEM_1",
    (5, 5): "ITEM_10",
}


def download_from_zenodo(url: str, local_filename: str) -> bool:
    """Download a file from a Zenodo URL and save it locally.

    Args:
        url (str): The URL to download the file from.
        local_filename (str): The local path where the file will be saved.

    Returns:
        bool: True if the download was successful, False otherwise.

    Raises:
        requests.exceptions.RequestException: If the download fails with a
            network error.
    """
    part_filename = local_filename + ".part"
    n_attempts = 3
    for attempt in range(n_attempts):
        if attempt > 0:
            time.sleep(10 * 2 ** (attempt - 1))
        try:
            response = requests.get(url, stream=True, timeout=60)
            if response.status_code == 200:
                # Write to a temporary file and rename it when complete
                with open(part_filename, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:  # Filter out keep-alive chunks
                            f.write(chunk)
                os.replace(part_filename, local_filename)
                print(f"File downloaded successfully and saved as {local_filename}")
                return True
        except BaseException as error:
            if os.path.exists(part_filename):
                os.remove(part_filename)
            transient = (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
            )
            if not isinstance(error, transient) or attempt == n_attempts - 1:
                raise
            print(f"Download attempt {attempt + 1} failed, retrying")
            continue
        print(f"Failed to download the file. Status code: {response.status_code}")
        if response.status_code != 429 and response.status_code < 500:
            return False
    return False


def _cache_dir() -> str:
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, ".JAXNRSur")


def load_data(url: str, local_filename: str) -> h5py.File:
    """Load an HDF5 file from cache or download it from Zenodo if not present.

    The file is cached under ``$XDG_CACHE_HOME/.JAXNRSur`` (falls back to
    ``~/.cache/.JAXNRSur`` when the env variable is not set).

    Args:
        url (str): The URL to download the file from if not cached.
        local_filename (str): The name of the file to cache and load.

    Returns:
        h5py.File: The loaded HDF5 file object.

    Raises:
        KeyError: If the file cannot be downloaded from Zenodo.
    """
    cache = _cache_dir()
    os.makedirs(cache, exist_ok=True)
    local_path = os.path.join(cache, local_filename)
    try:
        print("Try loading file from cache")
        data = h5py.File(local_path, "r")
        print("Cache found and loading data")
    except FileNotFoundError:
        print("Cache not found, downloading from Zenodo")
        downloaded = download_from_zenodo(url, local_path)
        if downloaded:
            print("Download successful, loading data")
            data = h5py.File(local_path, "r")
        else:
            raise KeyError("Cannot download data from zenodo")
    return data


def h5Group_to_dict(h5_group: h5py.Group) -> dict:
    """Recursively convert an h5py.Group to a nested Python dictionary.

    Args:
        h5_group (h5py.Group): The HDF5 group to convert.

    Returns:
        dict: A nested dictionary representation of the HDF5 group.

    Raises:
        TypeError: If an unknown data type is encountered in the group.
    """
    result = {}
    for key in h5_group:
        local_data = h5_group[key]
        if isinstance(local_data, h5py.Dataset):
            result[key] = local_data[()]
        elif isinstance(local_data, h5py.Group):
            result[key] = h5Group_to_dict(local_data)
        else:
            raise TypeError("Unknown HDF5 object type")
    return result
