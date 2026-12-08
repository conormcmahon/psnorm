"""The shared run-script options reach pipeline.run_pipeline as intended."""

import argparse
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_multi_reference_pipeline as multi  # noqa: E402
from psnorm import pipeline  # noqa: E402


def _kwargs(argv):
    parser = argparse.ArgumentParser()
    multi.add_pipeline_arguments(parser)
    return multi._run_pipeline_kwargs(parser.parse_args(argv))


def test_min_fit_pixels_defaults_to_run_pipelines_default():
    default = inspect.signature(pipeline.run_pipeline).parameters["min_fit_pixels"].default
    assert _kwargs([])["min_fit_pixels"] == default == 500


def test_min_fit_pixels_option_is_passed_through():
    assert _kwargs(["--min-fit-pixels", "100"])["min_fit_pixels"] == 100


def test_every_forwarded_option_is_a_run_pipeline_argument():
    accepted = set(inspect.signature(pipeline.run_pipeline).parameters)
    assert set(_kwargs([])) <= accepted


def test_normalized_rasters_are_off_unless_asked_for():
    default = inspect.signature(pipeline.run_pipeline).parameters["write_normalized"].default
    assert _kwargs([])["write_normalized"] is default is False
    assert _kwargs(["--write-normalized"])["write_normalized"] is True
