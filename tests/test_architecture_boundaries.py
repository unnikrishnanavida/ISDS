from __future__ import annotations

import sys

import pytest


def test_baseline_and_candidate_classes_are_distinct():
    from ISDS.dpminer import DPMinier as BaselineDPMinier
    from isdsx.core.dpminer import DPMinier as CandidateDPMinier

    assert BaselineDPMinier is not CandidateDPMinier


def test_candidate_compatibility_shims_resolve_to_core():
    from ISDS_X.ISDS.dpminer import DPMinier as ShimDPMinier
    from isdsx.core.dpminer import DPMinier

    assert ShimDPMinier is DPMinier


def test_candidate_activation_does_not_mutate_import_state():
    from isdsx.cli import _activate_package

    before_path = list(sys.path)
    before_modules = set(sys.modules)
    _activate_package(True)

    assert sys.path == before_path
    assert set(sys.modules) == before_modules


def test_baseline_adapter_reexports_original_implementation():
    from baseline.original_isds import DPMinier as AdapterDPMinier
    from ISDS.dpminer import DPMinier

    assert AdapterDPMinier is DPMinier


def test_unique_artifact_writer_refuses_overwrite(tmp_path):
    from isdsx.artifacts.writer import create_unique_run_dir

    first = create_unique_run_dir(tmp_path, "run-1")

    with pytest.raises(FileExistsError):
        create_unique_run_dir(tmp_path, "run-1")

    assert first.exists()
