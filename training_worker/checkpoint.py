"""A runner's weights file is a ``torch.save`` zip; its index is read here, never loaded.

The file is third-party output that users download and later load. ``unsafe_checkpoint`` reads the one index
pickle (``<folder>/data.pkl``) with a restricted ``pickle.Unpickler``: every global the pickle names goes through
``find_class``, which hands back an inert stand-in for the few names a tensor checkpoint needs and refuses all
others, and persistent ids (where the tensor data is) return a stub. Nothing outside the index is read, no tensor
is built and ``torch`` is not imported. Scanning the opcodes instead cannot see a name that was pushed, memoised and
fetched back, so every name is resolved by the unpickler itself.
"""

from __future__ import annotations

import pickle
import re
import zipfile
from collections import OrderedDict
from pathlib import Path

MAX_INDEX_BYTES = 64 * 1024 * 1024

# What a torch.save checkpoint of tensors, plain dicts and lists may name: nothing else is resolved when it is read.
_ALLOWED_GLOBALS = frozenset({
    ("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"), ("torch", "device"),
})
_STORAGE = re.compile(r"torch\.(Float|Double|Half|BFloat16|Long|Int|Short|Char|Byte|Bool|Complex(Float|Double))Storage")
_INDEX = re.compile(r"[^/]+/data\.pkl")


class _Inert:
    """Stands in for a torch class: calling it or building one from arguments does nothing, so a pickle can name it safely."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        pass


def _inert(*args, **kwargs):
    return _Inert()


class _Refused(pickle.UnpicklingError):
    pass


class _IndexUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) in _ALLOWED_GLOBALS or _STORAGE.fullmatch(f"{module}.{name}"):
            return _Inert if name[0].isupper() else _inert
        raise _Refused("the weights file would run code when loaded")

    def persistent_load(self, pid):
        return _Inert()


def unsafe_checkpoint(path: Path) -> str | None:
    """None when the checkpoint's index names only what a tensor checkpoint needs; otherwise the reason it is refused."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = [member.filename for member in archive.infolist()]
            pickles = [member for member in archive.infolist() if member.filename.endswith(".pkl")]
            if len(names) != len(set(names)):
                return "the weights file lists a name twice"
            if len(pickles) != 1 or not _INDEX.fullmatch(pickles[0].filename) or pickles[0].file_size > MAX_INDEX_BYTES:
                return "the weights file holds no single checkpoint index, or its index is too large"
            with archive.open(pickles[0]) as stream:
                _IndexUnpickler(stream).load()
    except _Refused as exc:
        return str(exc)
    except Exception:  # noqa: BLE001 - whatever a hostile file makes the reader raise, it is refused as unreadable
        return "the weights file is not a readable checkpoint"
    return None
