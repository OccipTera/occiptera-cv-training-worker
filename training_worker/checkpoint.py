"""A runner's weights file is a ``torch.save`` zip; its index is read here, never loaded.

The file is third-party output that users download and later load. ``unsafe_checkpoint`` reads the one index
pickle (``<folder>/data.pkl``) with a restricted ``pickle.Unpickler``: every global the pickle names goes through
``find_class``, which hands back an inert stand-in for the few names a tensor checkpoint needs and refuses all
others, and persistent ids (where the tensor data is) return a stub. Nothing outside the index is read, no tensor
is built and ``torch`` is not imported. Scanning the opcodes instead cannot see a name that was pushed, memoised and
fetched back, so every name is resolved by the unpickler itself.
"""

from __future__ import annotations

import io
import pickle
import pickletools
import re
import zipfile
from collections import OrderedDict
from pathlib import Path

MAX_INDEX_BYTES = 64 * 1024 * 1024
# The highest memo slot an index may store into: a real checkpoint uses a few thousand, and one opcode can ask for 2**32.
MAX_MEMO_INDEX = 1_000_000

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


def _bad_name(name: str) -> bool:
    parts = name.split("/")
    return (
        not name or "\\" in name or "\x00" in name or name.startswith("/") or ":" in parts[0]
        or any(part in ("", ".", "..") for part in parts[:-1] + ([parts[-1]] if not name.endswith("/") else []))
    )


def _memo_index_too_high(data: bytes) -> bool:
    """True when the pickle stores into a memo slot above ``MAX_MEMO_INDEX`` (one such opcode makes the loader allocate that much)."""
    for opcode, argument, _ in pickletools.genops(data):
        if opcode.name in ("PUT", "BINPUT", "LONG_BINPUT") and isinstance(argument, int) and argument > MAX_MEMO_INDEX:
            return True
    return False


def unsafe_checkpoint(path: Path) -> str | None:
    """None when the checkpoint's index names only what a tensor checkpoint needs; otherwise the reason it is refused."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if any(_bad_name(name) for name in names):
                return "the weights file holds a member name that is not allowed"
            # Names are compared in lower case: the loader that reads the file later does not tell data.pkl from data.PKL.
            folded = [name.casefold() for name in names]
            if len(folded) != len(set(folded)):
                return "the weights file lists a name twice"
            prefix = names[0].split("/", 1)[0] if names else ""
            if not prefix or any(not name.startswith(prefix + "/") for name in names):
                return "the weights file does not keep its members in one folder"
            index_name = f"{prefix}/data.pkl"
            pickles = [member for member in members if member.filename.casefold().endswith(".pkl")]
            if len(pickles) != 1 or pickles[0].filename != index_name or pickles[0].file_size > MAX_INDEX_BYTES:
                return "the weights file holds no single checkpoint index, or its index is too large"
            data = archive.read(pickles[0])
            if _memo_index_too_high(data):
                return "the weights file's index is not a checkpoint index"
            _IndexUnpickler(io.BytesIO(data)).load()
    except _Refused as exc:
        return str(exc)
    except Exception:  # noqa: BLE001 - whatever a hostile file makes the reader raise, it is refused as unreadable
        return "the weights file is not a readable checkpoint"
    return None
