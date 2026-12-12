"""Unit tests for native_bpe success-path call parity and load-triggered noexec relocation."""

from __future__ import annotations

import atexit
import ctypes
import errno
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

from halo.data.pipeline.native_bpe import engine as native_bpe


def _reset_engine_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_bpe, "_LIB_HANDLE", None)
    monkeypatch.setattr(native_bpe, "_LIB_INIT_DONE", False)
    monkeypatch.setattr(native_bpe, "_PREWARM_THREAD", None)
    monkeypatch.setitem(vars(native_bpe), "_TMPDIR_HANDLE", None)


class _FakeProc:
    returncode = 0

    def communicate(self) -> tuple[str, str]:
        return ("", "")


def _fake_link_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    Path(cmd[-1]).write_bytes(b"fake-so-bytes")
    return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.mark.cpu
def test_native_bpe_success_path_call_sequence_matches_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Success path executes the lock's exact call sequence with zero upfront statvfs/env probes;
    compiler startup ENOENT on a noexec mount warns once with zero statvfs or dlopen calls."""
    _reset_engine_state(monkeypatch)

    calls: list[tuple[str, object]] = []
    build_dir = tmp_path / "halo_native_bpe_lock"
    build_dir.mkdir()

    def fake_find_cc() -> str:
        calls.append(("find_cc", None))
        return "gcc"

    def fake_mkdtemp(*args: object, **kwargs: object) -> str:
        calls.append(("mkdtemp", (args, kwargs)))
        return str(build_dir)

    def fake_atexit_register(fn: object, *args: object, **kwargs: object) -> object:
        calls.append(("atexit_register", getattr(fn, "__name__", str(fn))))
        return fn

    def fake_popen(cmd: list[str], **_kwargs: object) -> _FakeProc:
        calls.append(("popen", Path(cmd[-3]).name))
        return _FakeProc()

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        so_out = Path(cmd[-1])
        so_out.write_bytes(b"fake-so")
        calls.append(("link", so_out.name))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    sentinel_lib = types.SimpleNamespace(name="bound_lib")

    def fake_cdll(path: str) -> object:
        calls.append(("cdll", Path(path).name))
        return sentinel_lib

    def fake_bind(lib: object) -> object:
        calls.append(("bind", lib))
        return lib

    def fake_lut(lib: object) -> bool:
        calls.append(("lut", lib))
        return True

    def forbid(name: str):
        def _boom(*_a: object, **_k: object) -> object:
            raise AssertionError(f"Unexpected call on success/compile-error path: {name}")

        return _boom

    monkeypatch.setattr(native_bpe, "_find_c_compiler", fake_find_cc)
    monkeypatch.setattr(tempfile, "mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(atexit, "register", fake_atexit_register)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(native_bpe, "_bind_lib", fake_bind)
    monkeypatch.setattr(native_bpe, "_load_unicode16_lut_into", fake_lut)
    monkeypatch.setattr(os, "statvfs", forbid("os.statvfs"), raising=False)
    monkeypatch.setattr(tempfile, "gettempdir", forbid("tempfile.gettempdir"))
    monkeypatch.setattr(shutil, "copy2", forbid("shutil.copy2"))
    if hasattr(native_bpe, "env_str"):
        monkeypatch.setattr(native_bpe, "env_str", forbid("env_str"))

    lib = native_bpe._get_native_lib()
    assert lib is sentinel_lib
    expected_calls = [
        ("find_cc", None),
        ("mkdtemp", ((), {"prefix": "halo_native_bpe_"})),
        ("atexit_register", "cleanup"),
        *[("popen", src) for src, _opt in native_bpe._TU_SPECS],
        ("link", "libnative_bpe.so"),
        ("cdll", "libnative_bpe.so"),
        ("bind", sentinel_lib),
        ("lut", sentinel_lib),
    ]
    assert calls == expected_calls

    # Compiler startup ENOENT (even if TMPDIR were ST_NOEXEC) must warn once without statvfs/CDLL/retries.
    _reset_engine_state(monkeypatch)
    warnings_seen: list[str] = []
    enoent_dir = tmp_path / "halo_native_bpe_enoent"
    enoent_dir.mkdir()
    popen_attempts = 0

    def fake_mkdtemp_enoent(*_args: object, **_kwargs: object) -> str:
        return str(enoent_dir)

    def fake_popen_enoent(*_args: object, **_kwargs: object) -> object:
        nonlocal popen_attempts
        popen_attempts += 1
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", "gcc")

    monkeypatch.setattr(tempfile, "mkdtemp", fake_mkdtemp_enoent)
    monkeypatch.setattr(subprocess, "Popen", fake_popen_enoent)
    monkeypatch.setattr(ctypes, "CDLL", forbid("ctypes.CDLL"))
    monkeypatch.setattr(native_bpe, "_warn_fallback", warnings_seen.append)

    assert native_bpe._get_native_lib() is None
    assert popen_attempts == 1
    assert len(warnings_seen) == 1
    assert not enoent_dir.exists()


@pytest.mark.cpu
def test_native_bpe_noexec_dlopen_relocates_once_and_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a dlopen failure on a noexec mount, relocate the built .so once to an exec-capable dir and load,
    independently of the host temp filesystem mount."""
    _reset_engine_state(monkeypatch)
    noexec_tmp = tmp_path / "noexec_tmp"
    unwritable_root = tmp_path / "unwritable_root"
    exec_home = tmp_path / "exec_home"
    noexec_tmp.mkdir()
    unwritable_root.mkdir()
    exec_home.mkdir()

    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(unwritable_root))
    monkeypatch.setenv("HOME", str(exec_home))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: exec_home))

    real_mkdtemp = tempfile.mkdtemp
    real_compile = native_bpe._compile_native_lib
    compile_dirs: list[Path] = []
    cdll_paths: list[Path] = []
    mkdtemp_parents: list[Path | None] = []
    sentinel_lib = types.SimpleNamespace(name="relocated_bound_lib")

    def tracked_mkdtemp(prefix: str = "tmp", dir: str | os.PathLike[str] | None = None) -> str:
        parent = Path(dir).resolve() if dir is not None else None
        mkdtemp_parents.append(parent)
        if parent == unwritable_root.resolve():
            raise PermissionError(errno.EACCES, "Permission denied", str(unwritable_root))
        return real_mkdtemp(prefix=prefix, dir=dir)

    def tracked_compile(compiler: str, path: Path, *, werror: bool = False) -> ctypes.CDLL:
        compile_dirs.append(path)
        return real_compile(compiler, path, werror=werror)

    def fail_noexec_cdll(name: str, *_args: object, **_kwargs: object) -> object:
        p = Path(name).resolve()
        cdll_paths.append(p)
        if p.is_relative_to(noexec_tmp.resolve()):
            raise OSError(f"{name}: failed to map segment from shared object")
        assert p.is_file()
        assert p.read_bytes() == b"fake-so-bytes"
        return sentinel_lib

    monkeypatch.setattr(native_bpe, "_find_c_compiler", lambda: "gcc")
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _FakeProc())
    monkeypatch.setattr(subprocess, "run", _fake_link_run)
    monkeypatch.setattr(native_bpe, "_bind_lib", lambda lib: lib)
    monkeypatch.setattr(native_bpe, "_load_unicode16_lut_into", lambda _lib: True)
    monkeypatch.setattr(os, "ST_NOEXEC", 8, raising=False)
    monkeypatch.setattr(
        os,
        "statvfs",
        lambda p: types.SimpleNamespace(f_flag=8 if Path(p).resolve().is_relative_to(noexec_tmp.resolve()) else 0),
        raising=False,
    )
    monkeypatch.setattr(tempfile, "mkdtemp", tracked_mkdtemp)
    monkeypatch.setattr(native_bpe, "_compile_native_lib", tracked_compile)
    monkeypatch.setattr(ctypes, "CDLL", fail_noexec_cdll)

    lib = native_bpe._get_native_lib()
    try:
        assert lib is sentinel_lib
        assert len(compile_dirs) == 1
        assert compile_dirs[0].resolve().is_relative_to(noexec_tmp.resolve())
        assert not compile_dirs[0].exists(), "failed noexec build dir was not cleaned up"
        assert len(cdll_paths) == 2
        assert cdll_paths[0].is_relative_to(noexec_tmp.resolve())
        assert cdll_paths[1].is_relative_to(exec_home.resolve())
        assert native_bpe._TMPDIR_HANDLE is not None
        assert Path(native_bpe._TMPDIR_HANDLE.name).resolve().is_relative_to(exec_home.resolve())
        assert mkdtemp_parents.count(unwritable_root.resolve()) == 1
        assert noexec_tmp.resolve() not in mkdtemp_parents
        assert native_bpe._is_protected_dir(Path(sys.prefix))
        assert native_bpe._is_protected_dir(Path(native_bpe.__file__).resolve().parents[4])
        assert not native_bpe._is_protected_dir(exec_home)
    finally:
        if native_bpe._TMPDIR_HANDLE is not None:
            native_bpe._TMPDIR_HANDLE.cleanup()


@pytest.mark.cpu
def test_native_bpe_noexec_relocate_fails_falls_back_to_stock_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When relocation hits no exec parent, probe failures (EACCES/symlink loop), a copy failure, or relocated dlopen
    failure, warn and fall back to stock without escaping or doing a second copy."""
    noexec_tmp = tmp_path / "noexec_tmp"
    exec_dir_a = tmp_path / "exec_a"
    exec_dir_b = tmp_path / "exec_b"
    eacces_dir = tmp_path / "eacces_dir"
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    noexec_tmp.mkdir()
    exec_dir_a.mkdir()
    exec_dir_b.mkdir()
    eacces_dir.mkdir()
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    # Case A: all candidates are noexec or protected -> empty fallback list, never retries noexec TMPDIR.
    _reset_engine_state(monkeypatch)
    warnings_a: list[str] = []
    cdll_calls_a: list[Path] = []
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(sys.prefix))
    monkeypatch.setenv("HOME", str(noexec_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: noexec_tmp))
    monkeypatch.setattr(native_bpe, "_find_c_compiler", lambda: "gcc")
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _FakeProc())
    monkeypatch.setattr(subprocess, "run", _fake_link_run)
    monkeypatch.setattr(os, "ST_NOEXEC", 8, raising=False)
    monkeypatch.setattr(os, "statvfs", lambda _p: types.SimpleNamespace(f_flag=8), raising=False)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: (cdll_calls_a.append(Path(name).resolve()), (_ for _ in ()).throw(OSError("noexec")))[1],
    )
    monkeypatch.setattr(native_bpe, "_warn_fallback", warnings_a.append)

    assert native_bpe._get_native_lib() is None
    assert native_bpe._LIB_INIT_DONE is True
    assert len(cdll_calls_a) == 1
    assert len(warnings_a) == 1
    assert "falling back to stock HF/TRL" in warnings_a[0]
    assert list(noexec_tmp.iterdir()) == []

    # Case B: two exec-capable alternates exist, relocated dlopen fails on the first -> relocates at most ONCE, warns, cleans up.
    _reset_engine_state(monkeypatch)
    warnings_b: list[str] = []
    cdll_calls_b: list[Path] = []
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(exec_dir_a))
    monkeypatch.setenv("HOME", str(exec_dir_b))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: exec_dir_b))
    monkeypatch.setattr(
        os,
        "statvfs",
        lambda p: types.SimpleNamespace(f_flag=8 if Path(p).resolve().is_relative_to(noexec_tmp.resolve()) else 0),
        raising=False,
    )
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: (cdll_calls_b.append(Path(name).resolve()), (_ for _ in ()).throw(OSError("bad elf")))[1],
    )
    monkeypatch.setattr(native_bpe, "_warn_fallback", warnings_b.append)

    assert native_bpe._get_native_lib() is None
    assert native_bpe._LIB_INIT_DONE is True
    assert len(cdll_calls_b) == 2
    assert cdll_calls_b[0].is_relative_to(noexec_tmp.resolve())
    assert cdll_calls_b[1].is_relative_to(exec_dir_a.resolve())
    assert len(warnings_b) == 1
    assert "falling back to stock HF/TRL" in warnings_b[0]
    assert list(noexec_tmp.iterdir()) == []
    assert list(exec_dir_a.iterdir()) == []
    assert list(exec_dir_b.iterdir()) == []

    # Case C: directory-probe failures (EACCES on is_dir, symlink loop on resolve) never escape the fallback.
    real_is_dir = Path.is_dir

    def eacces_is_dir(self: Path) -> bool:
        if self == eacces_dir or self.resolve() == eacces_dir.resolve():
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_is_dir(self)

    # C1: skips EACCES HALO_DATA_ROOT and succeeds on exec_dir_b.
    _reset_engine_state(monkeypatch)
    sentinel_c = types.SimpleNamespace(name="after_probe_skip")
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(eacces_dir))
    monkeypatch.setenv("HOME", str(exec_dir_b))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: exec_dir_b))
    monkeypatch.setattr(Path, "is_dir", eacces_is_dir)
    monkeypatch.setattr(native_bpe, "_bind_lib", lambda lib: lib)
    monkeypatch.setattr(native_bpe, "_load_unicode16_lut_into", lambda _lib: True)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: (
            (_ for _ in ()).throw(OSError("noexec"))
            if Path(name).resolve().is_relative_to(noexec_tmp.resolve())
            else sentinel_c
        ),
    )
    lib_c1 = native_bpe._get_native_lib()
    try:
        assert lib_c1 is sentinel_c
        assert native_bpe._TMPDIR_HANDLE is not None
        assert Path(native_bpe._TMPDIR_HANDLE.name).resolve().is_relative_to(exec_dir_b.resolve())
    finally:
        if native_bpe._TMPDIR_HANDLE is not None:
            native_bpe._TMPDIR_HANDLE.cleanup()
    assert list(noexec_tmp.iterdir()) == []
    assert list(exec_dir_b.iterdir()) == []

    # C2: every candidate fails probe (EACCES + symlink loop) -> warns once, completes init, falls back to stock.
    _reset_engine_state(monkeypatch)
    warnings_c2: list[str] = []
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(eacces_dir))
    monkeypatch.setenv("HOME", str(loop_a))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: loop_a))
    monkeypatch.setattr(native_bpe, "_warn_fallback", warnings_c2.append)

    assert native_bpe._get_native_lib() is None
    assert native_bpe._LIB_INIT_DONE is True
    assert len(warnings_c2) == 1
    assert "falling back to stock HF/TRL" in warnings_c2[0]
    assert list(noexec_tmp.iterdir()) == []
    monkeypatch.setattr(Path, "is_dir", real_is_dir)

    # Case D: copy2 fails once after mkdtemp succeeds -> at most ONE copy2 attempt, warns and falls back to stock.
    _reset_engine_state(monkeypatch)
    warnings_d: list[str] = []
    cdll_calls_d: list[Path] = []
    copy_attempts = 0
    real_copy2 = shutil.copy2

    def fail_first_copy2(src: str | os.PathLike[str], dst: str | os.PathLike[str], *a: object, **kw: object) -> object:
        nonlocal copy_attempts
        copy_attempts += 1
        if copy_attempts == 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy2(src, dst, *a, **kw)

    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("HALO_DATA_ROOT", str(exec_dir_a))
    monkeypatch.setenv("HOME", str(exec_dir_b))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: exec_dir_b))
    monkeypatch.setattr(shutil, "copy2", fail_first_copy2)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: (
            cdll_calls_d.append(Path(name).resolve()),
            (_ for _ in ()).throw(OSError("noexec"))
            if Path(name).resolve().is_relative_to(noexec_tmp.resolve())
            else types.SimpleNamespace(name="should_not_load"),
        )[1],
    )
    monkeypatch.setattr(native_bpe, "_warn_fallback", warnings_d.append)

    assert native_bpe._get_native_lib() is None
    assert native_bpe._LIB_INIT_DONE is True
    assert copy_attempts == 1
    assert len(cdll_calls_d) == 1
    assert len(warnings_d) == 1
    assert "falling back to stock HF/TRL" in warnings_d[0]
    assert list(noexec_tmp.iterdir()) == []
    assert list(exec_dir_a.iterdir()) == []
    assert list(exec_dir_b.iterdir()) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
