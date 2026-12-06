"""CLI tests for cli/cli.py using click's CliRunner."""

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.mylib import CLASS_NAMES


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (80, 40), color=(10, 200, 30)).save(path)
    return path


def test_predict_prints_known_class(runner, image_file):
    result = runner.invoke(cli, ["predict", str(image_file)])
    assert result.exit_code == 0
    assert result.output.strip() in CLASS_NAMES


def test_predict_missing_file_fails(runner, tmp_path):
    result = runner.invoke(cli, ["predict", str(tmp_path / "missing.jpg")])
    assert result.exit_code == 2


def test_predict_invalid_image_fails(runner, tmp_path):
    text_file = tmp_path / "notes.txt"
    text_file.write_text("this is not an image")
    result = runner.invoke(cli, ["predict", str(text_file)])
    assert result.exit_code != 0


def test_resize_writes_image_with_requested_size(runner, image_file, tmp_path):
    output = tmp_path / "small.png"
    result = runner.invoke(cli, ["resize", str(image_file), "16", "8", str(output)])
    assert result.exit_code == 0
    with Image.open(output) as saved:
        assert saved.size == (16, 8)
    assert "Saved resized image" in result.output


def test_resize_non_positive_dimensions_shows_error(runner, image_file, tmp_path):
    output = tmp_path / "out.png"
    result = runner.invoke(cli, ["resize", str(image_file), "0", "10", str(output)])
    assert result.exit_code == 1
    assert "width and height must be positive" in result.output
    assert not output.exists()


def test_resize_non_integer_dimensions_fail(runner, image_file, tmp_path):
    output = tmp_path / "out.png"
    result = runner.invoke(cli, ["resize", str(image_file), "abc", "10", str(output)])
    assert result.exit_code == 2


def test_grayscale_writes_mode_l_image(runner, image_file, tmp_path):
    output = tmp_path / "gray.png"
    result = runner.invoke(cli, ["grayscale", str(image_file), str(output)])
    assert result.exit_code == 0
    with Image.open(output) as saved:
        assert saved.mode == "L"
    assert "Saved grayscale image" in result.output


def test_grayscale_missing_input_file_fails(runner, tmp_path):
    result = runner.invoke(
        cli, ["grayscale", str(tmp_path / "nope.png"), str(tmp_path / "o.png")]
    )
    assert result.exit_code == 2
