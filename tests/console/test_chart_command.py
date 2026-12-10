import io

import pytest
from PIL import Image
from rich.console import Console

from citygate import cli
from citygate.console import chart_command
from citygate.core.settings import Settings


def _console() -> Console:
    return Console(file=io.StringIO(), width=120, color_system=None)


@pytest.mark.parametrize("chart", ["plan", "forecast"])
def test_without_image_support_the_chart_is_printed_as_unicode(small_settings, chart, monkeypatch):
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    console = _console()
    assert chart_command.show_chart(small_settings, chart, console) == 0
    assert ("█" if chart == "plan" else "●") in console.file.getvalue()


def test_png_path_writes_the_image_instead_of_drawing(small_settings, tmp_path):
    target = tmp_path / "plan.png"
    assert chart_command.show_chart(small_settings, "plan", _console(), png_path=target) == 0
    assert Image.open(target).format == "PNG"


def test_a_terminal_that_shows_images_gets_the_escape_sequence(small_settings, monkeypatch, capsys):
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    chart_command.show_chart(small_settings, "forecast", _console())
    assert capsys.readouterr().out.startswith("\x1b_Ga=T,f=100,m=")


def test_without_a_run_the_command_says_to_run_the_demo(tmp_path):
    console = _console()
    assert chart_command.show_chart(Settings(data_dir=tmp_path), "plan", console) == 1
    assert "citygate demo" in console.file.getvalue()


def test_the_cli_knows_the_console_serve_and_chart_commands():
    parser = cli.build_parser()
    assert parser.parse_args(["serve", "--port", "9000", "--live"]).port == 9000
    assert parser.parse_args(["console"]).handler is cli._cmd_console
    assert parser.parse_args(["chart", "plan", "--png", "x.png"]).png == "x.png"
