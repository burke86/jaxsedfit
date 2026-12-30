"""Provision the published Tsuzuki et al. (2006) Fig. 7 UV spectrum."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

UV_URL = "https://www.ioa.s.u-tokyo.ac.jp/~kkawara/quasars/uvtemp.tab"
UV_SHA256 = "0d5797aa1769d9ed0b64203895c6cb46852f8de4e7262429fd3f70c11581b4e7"


def _verify(data: bytes, source: str | Path) -> bytes:
    if sha256(data).hexdigest() != UV_SHA256:
        raise ValueError(
            f"Unexpected SHA-256 for Tsuzuki Fe II data from {source}. "
            f"Restore {UV_URL} with SHA-256 {UV_SHA256}."
        )
    return data


def uv_table() -> bytes:
    """Read verified bytes, populating the user cache atomically on first use."""
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = root / "jaxsedfit" / "uvtemp.tab"
    try:
        return _verify(path.read_bytes(), path)
    except FileNotFoundError:
        pass
    try:
        with urlopen(UV_URL, timeout=30) as response:
            data = _verify(response.read(), UV_URL)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
            tmp.write(data)
            tmp.close()
            os.replace(tmp.name, path)
    except OSError as exc:
        raise RuntimeError(
            f"Could not cache Tsuzuki Fe II data. Copy {UV_URL} to {path} "
            "or run python -m jaxsedfit.context.tsuzuki on a connected host with a shared cache."
        ) from exc
    return data


if __name__ == "__main__":
    uv_table()
