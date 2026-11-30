# -*- coding: utf-8 -*-
"""Reader-side contract of the bc.selmany3 capture-many-supplied stream.

The native batch entry ``sample_file_execution_capture_many_supplied`` returns a dict whose
``format`` field declares the stream version::

    "bc.selmany3.capture-many-supplied/1"   serial
    "bc.selmany3.capture-many-supplied/2"   shot-parallel (bitwise-equivalent content to /1)

Reader obligation: consumers must declare explicitly which versions they accept; a mismatch
raises :class:`CaptureStreamVersionError` and is never silently misread. The production
readers (correction pass and pass3) accept ``config.driver.CAPTURE_STREAM_VERSIONS`` =
(1, 2): the native side picks /2 by default and both versions carry identical content.

Pure Python; does not import the native module.
#
"""
from __future__ import annotations

from route2production_gpu.config import defaults as D

#: Stream family prefix (matches phase_set("format", ...) in bindings/bc_capture_supplied.hpp)
CAPTURE_MANY_BASE = D.CAPTURE_MANY_BASE
#: Versions accepted by the production readers
SUPPORTED_VERSIONS = tuple(D.CAPTURE_STREAM_VERSIONS)


class CaptureStreamVersionError(ValueError):
    """Stream version does not match the reader's expectation (explicit rejection)."""


def parse_format(value: object) -> tuple[str, int]:
    """Parse the stream format field -> ``(family prefix, version)``; malformed raises ValueError."""
    if not isinstance(value, str):
        raise ValueError(f"stream format is not a str: {value!r}")
    prefix = CAPTURE_MANY_BASE + "/"
    if not value.startswith(prefix):
        raise ValueError(f"not a {prefix}* capture stream format: {value!r}")
    tail = value[len(prefix):]
    if not tail.isdigit() or not tail.isascii():
        raise ValueError(f"malformed version suffix in stream format: {value!r}")
    return CAPTURE_MANY_BASE, int(tail)


def check_stream(stream: object, *, expected_versions: tuple[int, ...] = SUPPORTED_VERSIONS,
                 source: str = "") -> int:
    """Check the format version of a capture-stream dict; returns the version number."""
    if not isinstance(stream, dict):
        raise ValueError(f"capture stream is not a dict: {type(stream).__name__}")
    if "format" not in stream:
        raise ValueError(f"capture stream dict has no 'format' field{_where(source)}")
    _base, version = parse_format(stream["format"])
    if version not in tuple(expected_versions):
        raise CaptureStreamVersionError(
            f"capture stream{_where(source)} declares {CAPTURE_MANY_BASE}/{version}; "
            f"this reader supports only "
            f"{', '.join(f'{CAPTURE_MANY_BASE}/{v}' for v in expected_versions)} "
            f"(no silent misread)")
    return version


def check_batch(batch: object, expected_count: int, *, source: str = "") -> int:
    """check_stream + row-count check (shared by the correction pass and pass3)."""
    version = check_stream(batch, source=source)
    got = int(batch["count"])
    if got != int(expected_count):
        raise ValueError(f"capture stream{_where(source)} count {got} != expected {int(expected_count)}")
    return version


def _where(source: str) -> str:
    return f" from {source}" if source else ""
