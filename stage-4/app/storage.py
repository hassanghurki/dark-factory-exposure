"""Crash-safe epoch snapshot + CRC32-framed WAL storage and Stage 1+2+3+4 export/import."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any

from app.domain import ExposureState
from app.strict_json import (
    ApiError,
    canonical_json,
    require_dict,
    require_exact_keys,
    require_str,
)

EXPORT_FORMAT_V1 = "exposure.stage1.snapshot.v1"
EXPORT_FORMAT_V2 = "exposure.stage2.snapshot.v1"
EXPORT_FORMAT_V3 = "exposure.stage3.snapshot.v1"
EXPORT_FORMAT_V4 = "exposure.stage4.snapshot.v1"
HEADER_STRUCT = struct.Struct(">II")
MAX_WAL_RECORD_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Some virtual filesystems do not support fsync on directory fds
        pass


def _atomic_write_bytes(path: Path, data: bytes, fsync: bool = True) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(data)
        fp.flush()
        if fsync:
            os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def compute_export_checksum(fmt: str, state_dict: dict[str, Any]) -> str:
    payload = f"{fmt}:{canonical_json(state_dict)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_export_document(state: ExposureState) -> dict[str, Any]:
    state_dict = state.to_snapshot_dict()
    return {
        "format": EXPORT_FORMAT_V4,
        "checksum": compute_export_checksum(EXPORT_FORMAT_V4, state_dict),
        "state": state_dict,
    }


def validate_import_document(doc: dict[str, Any]) -> ExposureState:
    require_exact_keys(doc, {"format", "checksum", "state"}, context="import")
    fmt = require_str(doc["format"], "format", min_len=1)
    if fmt not in (EXPORT_FORMAT_V4, EXPORT_FORMAT_V3, EXPORT_FORMAT_V2, EXPORT_FORMAT_V1):
        raise ApiError(422, "validation_failed", f"unsupported export format: {fmt!r}")
    checksum = require_str(doc["checksum"], "checksum", min_len=64, max_len=64)
    state_obj = require_dict(doc["state"], "state")

    expected = compute_export_checksum(fmt, state_obj)
    if not hmac.compare_digest(checksum, expected):
        raise ApiError(422, "validation_failed", "export checksum verification failed")

    if fmt == EXPORT_FORMAT_V4:
        return ExposureState.from_snapshot_dict_v4(state_obj)
    if fmt == EXPORT_FORMAT_V3:
        return ExposureState.from_snapshot_dict_v3(state_obj)
    if fmt == EXPORT_FORMAT_V2:
        return ExposureState.from_snapshot_dict_v2(state_obj)
    return ExposureState.from_snapshot_dict_v1(state_obj)


class PersistentStore:
    """Single-writer durable store using atomic epoch snapshots and CRC32 WAL."""

    def __init__(self, data_dir: str | Path, fsync: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.fsync = fsync
        self.epoch: int = 0
        self.state: ExposureState = ExposureState()
        self._wal_fp = None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._load_or_init()

    def _manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    def _snap_path(self, epoch: int) -> Path:
        return self.data_dir / f"snap.{epoch}.json"

    def _wal_path(self, epoch: int) -> Path:
        return self.data_dir / f"wal.{epoch}.log"

    def _close_wal(self) -> None:
        if self._wal_fp is not None:
            try:
                self._wal_fp.close()
            finally:
                self._wal_fp = None

    def close(self) -> None:
        self._close_wal()

    def _open_wal_append(self, epoch: int) -> None:
        self._close_wal()
        wal_path = self._wal_path(epoch)
        self._wal_fp = open(wal_path, "ab")

    def _load_or_init(self) -> None:
        manifest_path = self._manifest_path()
        if not manifest_path.is_file():
            self.epoch = 0
            self.replace_state(ExposureState())
            return

        with open(manifest_path, "rb") as fp:
            manifest = json.loads(fp.read().decode("utf-8"))
        epoch = int(manifest["epoch"])
        snap_path = self._snap_path(epoch)
        with open(snap_path, "rb") as fp:
            snap_data = json.loads(fp.read().decode("utf-8"))
        state = ExposureState.from_snapshot_dict(snap_data)

        wal_path = self._wal_path(epoch)
        if wal_path.is_file():
            self._replay_wal(wal_path, state)
        else:
            with open(wal_path, "wb") as fp:
                if self.fsync:
                    os.fsync(fp.fileno())

        self.epoch = epoch
        self.state = state
        self._open_wal_append(epoch)
        self._cleanup_stale_files(keep_epoch=epoch)

    def _replay_wal(self, wal_path: Path, state: ExposureState) -> None:
        valid_offset = 0
        truncated = False
        with open(wal_path, "r+b") as fp:
            while True:
                header = fp.read(HEADER_STRUCT.size)
                if not header:
                    break
                if len(header) < HEADER_STRUCT.size:
                    truncated = True
                    break
                length, expected_crc = HEADER_STRUCT.unpack(header)
                if length == 0 or length > MAX_WAL_RECORD_BYTES:
                    truncated = True
                    break
                payload = fp.read(length)
                if len(payload) < length:
                    truncated = True
                    break
                actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    truncated = True
                    break
                try:
                    event = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    truncated = True
                    break
                state.apply_event(event)
                valid_offset = fp.tell()

            if truncated:
                fp.truncate(valid_offset)
                fp.flush()
                if self.fsync:
                    os.fsync(fp.fileno())

    def _cleanup_stale_files(self, keep_epoch: int) -> None:
        keep_names = {
            "manifest.json",
            f"snap.{keep_epoch}.json",
            f"wal.{keep_epoch}.log",
        }
        try:
            for entry in self.data_dir.iterdir():
                if entry.name not in keep_names and (
                    entry.name.startswith("snap.")
                    or entry.name.startswith("wal.")
                    or entry.name.endswith(".tmp")
                ):
                    try:
                        entry.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def append_and_apply(self, event: dict[str, Any]) -> None:
        """Persist WAL record durably (flush + fsync) BEFORE applying to in-memory state."""
        payload = json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        frame = HEADER_STRUCT.pack(len(payload), crc) + payload

        assert self._wal_fp is not None
        self._wal_fp.write(frame)
        self._wal_fp.flush()
        if self.fsync:
            os.fsync(self._wal_fp.fileno())

        self.state.apply_event(event)

    def replace_state(self, new_state: ExposureState) -> None:
        """Atomically swap to a new epoch snapshot + empty WAL for reset/import."""
        next_epoch = self.epoch + 1
        snap_bytes = json.dumps(
            new_state.to_snapshot_dict(),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        snap_path = self._snap_path(next_epoch)
        wal_path = self._wal_path(next_epoch)

        _atomic_write_bytes(snap_path, snap_bytes, fsync=self.fsync)
        with open(wal_path, "wb") as fp:
            if self.fsync:
                os.fsync(fp.fileno())
        if self.fsync:
            _fsync_dir(self.data_dir)

        manifest_bytes = json.dumps(
            {"epoch": next_epoch}, separators=(",", ":")
        ).encode("utf-8")
        _atomic_write_bytes(self._manifest_path(), manifest_bytes, fsync=self.fsync)
        if self.fsync:
            _fsync_dir(self.data_dir)

        self._open_wal_append(next_epoch)
        self.epoch = next_epoch
        self.state = new_state
        self._cleanup_stale_files(keep_epoch=next_epoch)
