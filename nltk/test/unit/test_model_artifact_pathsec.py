# Natural Language Toolkit: model-artifact path sandbox tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Exploit tests for GHSA-8mgp-746c-j5xp (CWE-22/59/73).

The model import/export helpers used the builtin ``open()`` on a
caller-supplied path, so with pathsec enforcement on they still read and wrote
files outside every allowed NLTK data root. Each vector is paired with an
in-root control proving the API still works.
"""

import pickle

import pytest

import nltk.pathsec as pathsec

_GOLD = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def test_transitionparser_train_refuses_outside_model_file(sandbox):
    """TransitionParser.train() must not write the model outside the roots."""
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    gold = DependencyGraph(
        _GOLD
    )
    target = sandbox / "evil.model"
    with pytest.raises(PermissionError):
        TransitionParser("arc-standard").train([gold], str(target), verbose=False)
    assert not target.exists(), "model was written outside the sandbox"


def test_transitionparser_parse_refuses_outside_model_file(sandbox):
    """TransitionParser.parse() must not read a model from outside the roots."""
    from nltk.parse.transitionparser import TransitionParser

    planted = sandbox / "planted.model"
    planted.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(PermissionError):
        TransitionParser("arc-standard").parse([], str(planted))


def test_transitionparser_in_root_round_trip(restricted_sandbox):
    """Over-block control: an in-root model trains and loads back."""
    pytest.importorskip("sklearn")
    import os

    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    gold = DependencyGraph(
        _GOLD
    )
    model = os.path.join(restricted_sandbox, "tp.model")
    parser = TransitionParser("arc-standard")
    parser.train([gold], model, verbose=False)
    assert len(parser.parse([gold], model)) == 1


@pytest.mark.parametrize(
    "url",
    [
        "http://../../../etc/passwd",
        "HTTP://../../etc/passwd",
        "  https://evil.example/x",
        "ftp://../x",
        "file://pwned",
        "file:///etc/passwd?x=1",
    ],
)
def test_validate_path_refuses_url_shaped_paths(restricted_sandbox, url):
    """A URL is not a filesystem path: to the kernel "http://.." is the
    directory "http:" then "..", so it must not be waved through."""
    with pytest.raises(PermissionError):
        pathsec.validate_path(url, context="probe")
