"""Regression tests for concurrent and interrupted registry skill installs."""

from __future__ import annotations

import base64
import io
from multiprocessing import get_context
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event as ProcessEvent
from pathlib import Path
import shutil
import tarfile
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from crewai.skills.cache import SkillCacheManager
from crewai.skills.registry import resolve_registry_ref
import pytest


_ORG = "acme"
_NAME = "my-skill"
_SKILL_MD = "---\nname: my-skill\ndescription: Test skill.\n---\n\nInstructions.\n"
_FILES: dict[str, str] = {"SKILL.md": _SKILL_MD}
_FILES.update({f"references/r{k}.md": f"reference {k}\n" * 20 for k in range(8)})
_WAIT_SECONDS = 10
_RACE_WINDOW_SECONDS = 1.0


def _tar_archive(files: dict[str, str] | None = None) -> bytes:
    payload = files or _FILES
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, content in payload.items():
            data = content.encode()
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _zip_archive() -> bytes:
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, content in _FILES.items():
            archive.writestr(name, content)
    return buf.getvalue()


def _assert_complete_cache(cache: SkillCacheManager) -> Path:
    cached = cache.get_cached_path(_ORG, _NAME)
    assert cached is not None
    for name, content in _FILES.items():
        path = cached / name
        assert path.is_file(), f"missing {name}"
        assert path.read_text(encoding="utf-8") == content
    return cached


def _skill_dir(cache_root: Path) -> Path:
    return cache_root / _ORG / _NAME


def _paused_extractall(
    original_extractall: Any,
    tf: tarfile.TarFile,
    path: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    pause: bool,
    mid_extract: threading.Event | ProcessEvent,
    release: threading.Event | ProcessEvent,
) -> Any:
    result = original_extractall(tf, path, *args, **kwargs)
    if pause:
        mid_extract.set()
        if not release.wait(_WAIT_SECONDS):
            raise TimeoutError("installer A was not released")
    return result


class _StoreRace:
    """Force installer B to delete the live cache while A is mid-extract.

    The original store() extracts into the published skill directory, so this
    interleaving makes A fail or leave an incomplete cache. A correct install
    extracts elsewhere and holds a per-skill lock, so B never deletes A's work.
    """

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.a_mid_extract = threading.Event()
        self.b_deleted_live_cache = threading.Event()
        self.release_a = threading.Event()
        self.release_b = threading.Event()
        self._original_extractall = tarfile.TarFile.extractall
        self._original_rmtree = shutil.rmtree

    def install(self) -> None:
        race = self

        def extractall(tf: tarfile.TarFile, path: Any, *args: Any, **kwargs: Any) -> Any:
            return _paused_extractall(
                race._original_extractall,
                tf,
                path,
                args,
                kwargs,
                pause=threading.current_thread().name == "A",
                mid_extract=race.a_mid_extract,
                release=race.release_a,
            )

        def rmtree(path: Any, *args: Any, **kwargs: Any) -> Any:
            result = race._original_rmtree(path, *args, **kwargs)
            if (
                threading.current_thread().name == "B"
                and Path(path) == _skill_dir(race.cache_root)
            ):
                race.b_deleted_live_cache.set()
                if not race.release_b.wait(_WAIT_SECONDS):
                    raise TimeoutError("installer B was not released")
            return result

        tarfile.TarFile.extractall = extractall  # type: ignore[method-assign]
        shutil.rmtree = rmtree  # type: ignore[assignment]

    def restore(self) -> None:
        tarfile.TarFile.extractall = self._original_extractall  # type: ignore[method-assign]
        shutil.rmtree = self._original_rmtree  # type: ignore[assignment]


def _store_in_thread(
    cache: SkillCacheManager,
    archive: bytes,
    results: dict[str, BaseException | Path],
    key: str,
) -> None:
    try:
        results[key] = cache.store(_ORG, _NAME, "1.0.0", archive)
    except BaseException as exc:  # noqa: BLE001 - record any install failure
        results[key] = exc


def _coordinate_store_race(
    a_mid_extract: threading.Event | ProcessEvent,
    b_deleted_live_cache: threading.Event | ProcessEvent,
    release_a: threading.Event | ProcessEvent,
    release_b: threading.Event | ProcessEvent,
    start_b: Any,
    wait_a_done: Any,
) -> None:
    assert a_mid_extract.wait(_WAIT_SECONDS)
    start_b()
    if b_deleted_live_cache.wait(_RACE_WINDOW_SECONDS):
        # Original in-place extract: resume A while the live directory is gone.
        release_a.set()
        wait_a_done()
        release_b.set()
        return
    # Locked install: B never touched the live cache. Let A finish first.
    release_a.set()
    release_b.set()


def _store_worker(
    role: str,
    cache_root: str,
    archive: bytes,
    a_mid_extract: ProcessEvent,
    b_deleted_live_cache: ProcessEvent,
    release_a: ProcessEvent,
    release_b: ProcessEvent,
    results: Queue[tuple[str, str]],
) -> None:
    original_extractall = tarfile.TarFile.extractall
    original_rmtree = shutil.rmtree
    live_dir = _skill_dir(Path(cache_root))

    def extractall(tf: tarfile.TarFile, path: Any, *args: Any, **kwargs: Any) -> Any:
        return _paused_extractall(
            original_extractall,
            tf,
            path,
            args,
            kwargs,
            pause=role == "A",
            mid_extract=a_mid_extract,
            release=release_a,
        )

    def rmtree(path: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_rmtree(path, *args, **kwargs)
        if role == "B" and Path(path) == live_dir:
            b_deleted_live_cache.set()
            if not release_b.wait(_WAIT_SECONDS):
                raise TimeoutError("installer B was not released")
        return result

    tarfile.TarFile.extractall = extractall  # type: ignore[method-assign]
    shutil.rmtree = rmtree  # type: ignore[assignment]
    try:
        dest = SkillCacheManager(cache_root=Path(cache_root)).store(
            _ORG, _NAME, "1.0.0", archive
        )
        results.put((role, f"ok:{dest}"))
    except BaseException as exc:  # noqa: BLE001 - record any install failure
        results.put((role, f"{type(exc).__name__}: {exc}"))
    finally:
        tarfile.TarFile.extractall = original_extractall  # type: ignore[method-assign]
        shutil.rmtree = original_rmtree  # type: ignore[assignment]


class TestConcurrentSkillStore:
    def test_concurrent_threads_publish_a_complete_cache(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _tar_archive()
        race = _StoreRace(tmp_path)
        results: dict[str, BaseException | Path] = {}
        race.install()
        try:
            thread_a = threading.Thread(
                target=_store_in_thread,
                args=(cache, archive, results, "A"),
                name="A",
            )
            thread_b = threading.Thread(
                target=_store_in_thread,
                args=(cache, archive, results, "B"),
                name="B",
            )
            thread_a.start()
            _coordinate_store_race(
                race.a_mid_extract,
                race.b_deleted_live_cache,
                race.release_a,
                race.release_b,
                thread_b.start,
                lambda: thread_a.join(_WAIT_SECONDS),
            )
            thread_a.join(_WAIT_SECONDS)
            thread_b.join(_WAIT_SECONDS)
        finally:
            race.restore()

        assert not isinstance(results.get("A"), BaseException), results.get("A")
        assert not isinstance(results.get("B"), BaseException), results.get("B")
        _assert_complete_cache(cache)

    def test_concurrent_processes_publish_a_complete_cache(self, tmp_path: Path) -> None:
        archive = _tar_archive()
        context = get_context("fork")
        a_mid_extract = context.Event()
        b_deleted_live_cache = context.Event()
        release_a = context.Event()
        release_b = context.Event()
        results: Queue[tuple[str, str]] = context.Queue()
        worker_a = context.Process(
            target=_store_worker,
            args=(
                "A",
                str(tmp_path),
                archive,
                a_mid_extract,
                b_deleted_live_cache,
                release_a,
                release_b,
                results,
            ),
        )
        worker_b = context.Process(
            target=_store_worker,
            args=(
                "B",
                str(tmp_path),
                archive,
                a_mid_extract,
                b_deleted_live_cache,
                release_a,
                release_b,
                results,
            ),
        )
        worker_a.start()
        _coordinate_store_race(
            a_mid_extract,
            b_deleted_live_cache,
            release_a,
            release_b,
            worker_b.start,
            lambda: worker_a.join(_WAIT_SECONDS),
        )
        worker_a.join(_WAIT_SECONDS)
        worker_b.join(_WAIT_SECONDS)
        assert worker_a.exitcode == 0
        assert worker_b.exitcode == 0
        outcomes = dict(results.get(timeout=_WAIT_SECONDS) for _ in range(2))
        assert outcomes["A"].startswith("ok:"), outcomes
        assert outcomes["B"].startswith("ok:"), outcomes
        _assert_complete_cache(SkillCacheManager(cache_root=tmp_path))


class TestInterruptedSkillStore:
    def test_interrupted_replace_keeps_the_previous_complete_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        previous = dict(_FILES)
        previous["extra.txt"] = "keep-me\n"
        cache.store(_ORG, _NAME, "1.0.0", _tar_archive(previous))

        original = tarfile.TarFile.extractall

        def extractall(self: tarfile.TarFile, *args: Any, **kwargs: Any) -> Any:
            original(self, *args, **kwargs)
            raise RuntimeError("interrupted install")

        monkeypatch.setattr(tarfile.TarFile, "extractall", extractall)

        with pytest.raises(RuntimeError, match="interrupted install"):
            cache.store(
                _ORG,
                _NAME,
                "2.0.0",
                _tar_archive({"SKILL.md": _SKILL_MD, "references/r0.md": "new\n"}),
            )

        cached = cache.get_cached_path(_ORG, _NAME)
        assert cached is not None
        assert (cached / "extra.txt").read_text(encoding="utf-8") == "keep-me\n"
        assert (cached / "SKILL.md").read_text(encoding="utf-8") == _SKILL_MD
        for name, content in _FILES.items():
            assert (cached / name).read_text(encoding="utf-8") == content

    def test_interrupted_first_install_is_not_treated_as_complete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        original = tarfile.TarFile.extractall

        def extractall(
            self: tarfile.TarFile, path: Any, *args: Any, **kwargs: Any
        ) -> Any:
            dest = Path(path)
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "SKILL.md").write_text(_SKILL_MD, encoding="utf-8")
            (dest / ".crewai_meta.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("interrupted install")

        monkeypatch.setattr(tarfile.TarFile, "extractall", extractall)

        with pytest.raises(RuntimeError, match="interrupted install"):
            cache.store(_ORG, _NAME, "1.0.0", _tar_archive())

        assert cache.get_cached_path(_ORG, _NAME) is None
        skill_dir = tmp_path / _ORG / _NAME
        assert not (skill_dir / ".crewai_meta.json").exists()

        monkeypatch.setattr(tarfile.TarFile, "extractall", original)
        cache.store(_ORG, _NAME, "1.0.0", _tar_archive())
        _assert_complete_cache(cache)


def _skill_response() -> MagicMock:
    response = MagicMock()
    response.json.return_value = {
        "latest_version": "1.0.0",
        "file": base64.b64encode(_zip_archive()).decode(),
    }
    response.raise_for_status.return_value = None
    return response


def _resolve_worker(
    cache_root: str,
    started: ProcessEvent,
    release: ProcessEvent,
    results: Queue[str],
) -> None:
    cache = SkillCacheManager(cache_root=Path(cache_root))
    api = MagicMock()

    def get_skill(*_args: object, **_kwargs: object) -> MagicMock:
        started.set()
        if not release.wait(_WAIT_SECONDS):
            raise TimeoutError("download was not released")
        return _skill_response()

    api.get_skill.side_effect = get_skill
    try:
        with (
            patch.object(Path, "cwd", return_value=Path(cache_root)),
            patch("crewai.auth.token.get_auth_token", return_value="saved-login"),
            patch("crewai.skills.registry.SkillCacheManager", return_value=cache),
            patch("crewai_core.plus_api.PlusAPI", return_value=api),
        ):
            skill = resolve_registry_ref("@acme/my-skill")
        results.put("ok" if skill.name == _NAME else skill.name)
    except BaseException as exc:  # noqa: BLE001 - record any resolve failure
        results.put(f"{type(exc).__name__}: {exc}")


class TestConcurrentRegistryResolve:
    def test_concurrent_threads_download_once_and_load_the_complete_skill(
        self, tmp_path: Path
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path / "cache")
        api = MagicMock()
        first_download = threading.Event()
        release_download = threading.Event()
        downloads = {"count": 0}
        lock = threading.Lock()

        def get_skill(*_args: object, **_kwargs: object) -> MagicMock:
            with lock:
                downloads["count"] += 1
            first_download.set()
            if not release_download.wait(_WAIT_SECONDS):
                raise TimeoutError("download was not released")
            return _skill_response()

        api.get_skill.side_effect = get_skill
        outcomes: dict[str, BaseException | str] = {}

        def resolve(key: str) -> None:
            try:
                skill = resolve_registry_ref("@acme/my-skill")
                outcomes[key] = skill.name
            except BaseException as exc:  # noqa: BLE001
                outcomes[key] = exc

        with (
            patch.object(Path, "cwd", return_value=tmp_path),
            patch("crewai.auth.token.get_auth_token", return_value="saved-login"),
            patch("crewai.skills.registry.SkillCacheManager", return_value=cache),
            patch("crewai_core.plus_api.PlusAPI", return_value=api),
        ):
            thread_a = threading.Thread(target=resolve, args=("A",), name="A")
            thread_b = threading.Thread(target=resolve, args=("B",), name="B")
            thread_a.start()
            assert first_download.wait(_WAIT_SECONDS)
            thread_b.start()
            deadline = time.time() + 2
            while (
                time.time() < deadline
                and downloads["count"] < 2
                and thread_b.is_alive()
            ):
                time.sleep(0.01)
            release_download.set()
            thread_a.join(_WAIT_SECONDS)
            thread_b.join(_WAIT_SECONDS)

        assert outcomes == {"A": _NAME, "B": _NAME}
        assert downloads["count"] == 1
        _assert_complete_cache(cache)

    def test_concurrent_processes_download_once_and_load_the_complete_skill(
        self, tmp_path: Path
    ) -> None:
        cache_root = tmp_path / "cache"
        context = get_context("fork")
        started_a = context.Event()
        started_b = context.Event()
        release = context.Event()
        results: Queue[str] = context.Queue()
        worker_a = context.Process(
            target=_resolve_worker,
            args=(str(cache_root), started_a, release, results),
        )
        worker_b = context.Process(
            target=_resolve_worker,
            args=(str(cache_root), started_b, release, results),
        )
        worker_a.start()
        assert started_a.wait(_WAIT_SECONDS)
        worker_b.start()
        started_b.wait(2)
        release.set()
        worker_a.join(_WAIT_SECONDS)
        worker_b.join(_WAIT_SECONDS)
        assert worker_a.exitcode == 0
        assert worker_b.exitcode == 0
        outcomes = [results.get(timeout=_WAIT_SECONDS) for _ in range(2)]
        assert outcomes == ["ok", "ok"]
        _assert_complete_cache(SkillCacheManager(cache_root=cache_root))
        assert not started_b.is_set()


def _chmod_tree(root: Path, *, writable: bool) -> None:
    mode_dir = 0o755 if writable else 0o555
    mode_file = 0o644 if writable else 0o444
    for path in [root, *root.rglob("*")]:
        path.chmod(mode_dir if path.is_dir() else mode_file)


class TestReadOnlyCachedResolve:
    def test_resolves_a_preinstalled_skill_from_a_read_only_cache(
        self, tmp_path: Path
    ) -> None:
        cache_root = tmp_path / "cache"
        cache = SkillCacheManager(cache_root=cache_root)
        cache.store(_ORG, _NAME, "1.0.0", _tar_archive())
        lock_file = cache_root / _ORG / f".{_NAME}.lock"
        if lock_file.exists():
            lock_file.unlink()

        api = MagicMock()
        api.get_skill.side_effect = AssertionError("cached skill should not download")
        _chmod_tree(cache_root, writable=False)
        try:
            with (
                patch.object(Path, "cwd", return_value=tmp_path),
                patch("crewai.auth.token.get_auth_token", return_value="saved-login"),
                patch("crewai.skills.registry.SkillCacheManager", return_value=cache),
                patch("crewai_core.plus_api.PlusAPI", return_value=api),
            ):
                skill = resolve_registry_ref("@acme/my-skill")
        finally:
            _chmod_tree(cache_root, writable=True)

        assert skill.name == _NAME
        api.get_skill.assert_not_called()
        _assert_complete_cache(cache)
