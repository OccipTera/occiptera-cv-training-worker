"""The restricted reader of a runner's weights index: what a tensor checkpoint names passes, everything else is refused."""

import copyreg
import os
import pickle
import warnings
import zipfile
from collections import OrderedDict

import pytest

from cvf_core.worker.runner import NonRetryable
from training_worker import checkpoint
from training_worker.handlers import training as training_handler


def _zip(path, members: dict[str, bytes]):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _index(path, pickled: bytes):
    return _zip(path, {"archive/data.pkl": pickled})


def _refused(path) -> bool:
    return checkpoint.unsafe_checkpoint(path) is not None


# protocol 4 opcodes
SHORT, MEMO, GET, STACK_GLOBAL, REDUCE, POP, TUPLE1, STOP = b"\x8c", b"\x94", b"h", b"\x93", b"R", b"0", b"\x85", b"."


def _short(text: str) -> bytes:
    return SHORT + bytes([len(text)]) + text.encode()


def test_the_memo_and_pop_bypass_is_refused(tmp_path):
    # push 'os' and 'system' and memoise them, push and pop decoys, fetch both back and call: a scan of the strings in order is fooled, the reader is not.
    body = (
        b"\x80\x04" + _short("os") + MEMO + _short("system") + MEMO
        + _short("torch._utils") + _short("_rebuild_tensor_v2") + POP + POP
        + GET + b"\x00" + GET + b"\x01" + STACK_GLOBAL + _short("echo pwned") + TUPLE1 + REDUCE + STOP
    )
    # the standard loader would call os.system here; the reader refuses the name itself, not just an unreadable file
    assert checkpoint.unsafe_checkpoint(_index(tmp_path / "memo.pth", body)) == "the weights file would run code when loaded"


@pytest.mark.parametrize(
    "body",
    [
        b"cos\nsystem\n(S'echo pwned'\ntR.",                      # GLOBAL then REDUCE
        b"(S'echo pwned'\nios\nsystem\n.",                         # INST
        b"cbuiltins\neval\n(S'1'\ntR.",                            # REDUCE of a callable that is not allowed
        b"cbuiltins\nobject\n)\x81}b.",                            # a class that is not allowed, built and given state
        b"\x80\x04" + _short("os") + _short("system") + STACK_GLOBAL + _short("x") + TUPLE1 + REDUCE + STOP,
        b"ctorch._utils\n_rebuild_tensor_v3\n.",                   # a name beside an allowed one
        b"ccollections\nOrderedDict2\n.",
        b"ctorch\nLongStorage2\n.",
    ],
    ids=["global", "inst", "reduce", "build", "stack-global", "near-miss-function", "near-miss-class", "near-miss-storage"],
)
def test_a_name_that_is_not_allowed_is_refused(tmp_path, body):
    assert checkpoint.unsafe_checkpoint(_index(tmp_path / "bad.pth", body)) == "the weights file would run code when loaded"


def test_an_extension_code_for_a_name_that_is_not_allowed_is_refused(tmp_path):
    copyreg.add_extension("os", "system", 240)
    try:
        assert _refused(_index(tmp_path / "ext.pth", b"\x82\xf0" + _short("echo") + TUPLE1 + REDUCE + STOP))
    finally:
        copyreg.remove_extension("os", "system", 240)


def test_an_unregistered_extension_code_is_refused(tmp_path):
    assert _refused(_index(tmp_path / "ext.pth", b"\x82\xf1."))


def test_more_than_one_index_or_a_repeated_name_is_refused(tmp_path):
    plain = pickle.dumps({"a": 1}, protocol=2)
    assert _refused(_zip(tmp_path / "two.pth", {"a/data.pkl": plain, "b/data.pkl": plain}))
    assert _refused(_zip(tmp_path / "extra.pth", {"a/data.pkl": plain, "a/other.pkl": plain}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _refused(_duplicate(tmp_path / "dup.pth", plain))


def _duplicate(path, plain: bytes):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a/data.pkl", plain)
        archive.writestr("a/data.pkl", plain)
    return path


@pytest.mark.parametrize("order", ["benign-first", "variant-first"])
def test_a_case_variant_of_the_index_is_refused_in_either_order(tmp_path, order):
    plain = pickle.dumps({"a": 1}, protocol=2)
    evil = b"cos\nsystem\n(S'echo pwned'\ntR."
    members = [("benign/data.pkl", plain), ("benign/data.PKL", evil)]
    if order == "variant-first":
        members.reverse()
    path = tmp_path / "case.pth"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    assert _refused(path)


@pytest.mark.parametrize("name", ["benign/Data.pkl", "benign/data.PkL", "benign/sub.pkl", "benign/data.pkl.PKL"])
def test_any_other_pickle_member_is_refused_whatever_its_case(tmp_path, name):
    plain = pickle.dumps({"a": 1}, protocol=2)
    assert _refused(_zip(tmp_path / "other.pth", {"benign/data.pkl": plain, name: plain}))
    assert _refused(_zip(tmp_path / "alone.pth", {name: plain}) if name != "benign/data.pkl.PKL" else _zip(tmp_path / "alone.pth", {"benign/x.txt": b"1", name: plain}))


def test_names_that_differ_only_in_case_are_a_collision(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = _zip(tmp_path / "c.pth", {"benign/data.pkl": pickle.dumps(1, protocol=2), "benign/Byteorder": b"little", "benign/byteorder": b"little"})
    assert _refused(path)


@pytest.mark.parametrize("other", ["../escape", "/abs/x", pytest.param("benign\\x", marks=pytest.mark.skipif(os.sep == "\\", reason="zipfile reads a backslash as a slash on Windows")), "other/x", "benign/../x", "benign//x"])
def test_odd_member_names_are_refused(tmp_path, other):
    path = tmp_path / "odd.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("benign/data.pkl", pickle.dumps(1, protocol=2))
        info = zipfile.ZipInfo("placeholder")
        info.filename = other  # set after the constructor, which rewrites a backslash on Windows
        archive.writestr(info, b"x")
    assert _refused(path)


def test_the_prefix_is_the_first_entries_folder(tmp_path):
    plain = pickle.dumps({"a": 1}, protocol=2)
    assert _refused(_zip(tmp_path / "p.pth", {"first/readme": b"x", "second/data.pkl": plain}))
    assert checkpoint.unsafe_checkpoint(_zip(tmp_path / "ok.pth", {"first/readme": b"x", "first/data.pkl": plain})) is None


def test_a_memo_slot_far_above_the_bound_is_refused_before_loading(tmp_path, monkeypatch):
    # LONG_BINPUT to slot 2**31 - 1: nine bytes that would make the loader allocate gigabytes
    nine = b"\x80\x02N\x72\xff\xff\xff\x7f."
    assert len(nine) == 9
    loaded = []
    monkeypatch.setattr(checkpoint._IndexUnpickler, "load", lambda self: loaded.append(1))
    assert _refused(_index(tmp_path / "memo.pth", nine)) and not loaded
    ok = pickle.dumps(["x"] * 3, protocol=2)
    assert checkpoint.unsafe_checkpoint(_index(tmp_path / "fine.pth", ok)) is None and loaded


def test_no_index_a_misplaced_index_or_a_huge_one_is_refused(tmp_path, monkeypatch):
    plain = pickle.dumps({"a": 1}, protocol=2)
    assert _refused(_zip(tmp_path / "none.pth", {"a/readme.txt": b"x"}))
    assert _refused(_zip(tmp_path / "flat.pth", {"data.pkl": plain}))
    assert _refused(_zip(tmp_path / "deep.pth", {"a/b/data.pkl": plain}))
    monkeypatch.setattr(checkpoint, "MAX_INDEX_BYTES", 4)
    assert _refused(_zip(tmp_path / "big.pth", {"a/data.pkl": plain}))


def test_a_truncated_or_garbage_index_is_refused(tmp_path):
    assert _refused(_index(tmp_path / "cut.pth", pickle.dumps({"a": [1] * 10}, protocol=2)[:-5]))
    assert _refused(_index(tmp_path / "junk.pth", b"\xff\xfe not a pickle"))
    (tmp_path / "plain.pth").write_bytes(b"not a zip")
    assert _refused(tmp_path / "plain.pth")
    assert _refused(tmp_path / "missing.pth")


def test_a_checkpoint_of_plain_python_values_is_accepted(tmp_path):
    state = {
        "arch": "resnet18", "class_names": ["car", "van"], "image_size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "state_dict": OrderedDict(weight=[1.0, 2.0]),
    }
    path = _index(tmp_path / "ok.pth", pickle.dumps(state, protocol=2))
    assert checkpoint.unsafe_checkpoint(path) is None
    training_handler._check_external_weights(path, "r")


def test_a_real_torch_checkpoint_with_tensors_is_accepted(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "best.pth"
    torch.save(
        {
            "arch": "resnet18", "class_names": ["a", "b"], "image_size": 224, "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2],
            "state_dict": OrderedDict(w=torch.zeros(2, 2), b=torch.arange(3, dtype=torch.int64), h=torch.zeros(2, dtype=torch.float16)),
        },
        path,
    )
    assert checkpoint.unsafe_checkpoint(path) is None
    training_handler._check_external_weights(path, "r")


def test_a_real_torch_checkpoint_with_an_added_evil_global_is_refused(tmp_path):
    torch = pytest.importorskip("torch")

    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.pth"
    torch.save({"w": torch.zeros(1), "x": Evil()}, path)
    assert _refused(path)
    with pytest.raises(NonRetryable) as caught:
        training_handler._check_external_weights(path, "r")
    assert caught.value.safe_message == training_handler.RESULT_MISMATCH
