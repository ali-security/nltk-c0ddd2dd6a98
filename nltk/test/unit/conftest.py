# Natural Language Toolkit: shared pathsec sandbox fixtures for unit tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Shared pathsec sandbox fixtures.

``sandbox`` / ``restricted_sandbox`` / ``pathsec_sandbox`` turn pathsec
enforcement on and pin ``nltk.data.path`` to one fresh, throwaway data root, so a
containment test behaves the same on Linux (where the shared ``/tmp`` is NOT an
allowed root), macOS and Windows. The "outside" directory is created under the
real home directory, never a temp dir: the private system temp directory is
itself an allowed root on macOS and Windows, so a temp target would be a false
"outside".
"""

import collections
import os
import pathlib
import shutil
import tempfile

import pytest

import nltk.data
import nltk.pathsec as pathsec

PathsecSandbox = collections.namedtuple("PathsecSandbox", ["root", "outside"])


def _make_outside_dir():
    """A fresh directory under ``$HOME``, outside every allowed pathsec root."""
    return pathlib.Path(
        tempfile.mkdtemp(prefix=".nltk_outside_", dir=str(pathlib.Path.home()))
    )


def _enforce_single_root(monkeypatch):
    """Turn ENFORCE on, restrict the allowed roots to one fresh data root, and
    invalidate the cached roots. Returns the data-root path. monkeypatch restores
    every mutated global at teardown."""
    # realpath folds an 8.3 short component (a Windows runner's temp under
    # RUNNER~1) to long form, so an in-root path clears the short-name guard.
    data_root = os.path.realpath(tempfile.mkdtemp(prefix="nltk_sandbox_root_"))
    monkeypatch.setattr(pathsec, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", [data_root])
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    return data_root


@pytest.fixture
def sandbox(monkeypatch):
    """Enforce pathsec with a single data root; yield an OUTSIDE directory."""
    saved_cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield outside
    finally:
        os.chdir(saved_cwd)
        shutil.rmtree(outside, ignore_errors=True)
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def restricted_sandbox(monkeypatch):
    """Enforce pathsec with a single data root; yield that root (a str)."""
    data_root = _enforce_single_root(monkeypatch)
    try:
        yield data_root
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def enforce_off(monkeypatch):
    """Run with pathsec enforcement disabled (warn-only)."""
    monkeypatch.setattr(pathsec, "ENFORCE", False)
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    yield


@pytest.fixture
def pathsec_sandbox(monkeypatch):
    """Enforce pathsec with a single data root; yield ``(root, outside)``."""
    saved_cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield PathsecSandbox(root=pathlib.Path(data_root), outside=outside)
    finally:
        os.chdir(saved_cwd)
        shutil.rmtree(outside, ignore_errors=True)
        shutil.rmtree(data_root, ignore_errors=True)
