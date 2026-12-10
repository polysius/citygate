from pathlib import Path

from citygate.console import theme

SNIPPET = Path(__file__).parents[2] / "contrib" / "ghostty" / "citygate.ghostty"


def _settings() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for line in SNIPPET.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition(" = ")
            found.setdefault(key, []).append(value)
    return found


def test_the_snippet_uses_the_consoles_colours():
    settings = _settings()
    assert settings["background"] == [theme.BACKGROUND]
    assert settings["foreground"] == [theme.FOREGROUND]
    assert settings["cursor-color"] == [theme.FLAME]
    palette = dict(entry.split("=") for entry in settings["palette"])
    assert len(palette) == 16
    assert (palette["1"], palette["2"], palette["3"], palette["4"], palette["8"]) == (
        theme.BAD,
        theme.GOOD,
        theme.AMBER,
        theme.FLAME,
        theme.MUTED,
    )


def test_the_keybind_opens_the_console():
    (keybind,) = _settings()["keybind"]
    trigger, _, action = keybind.partition("=")
    assert trigger == "ctrl+shift+g"
    assert action.startswith("text:") and "citygate console" in action and action.endswith("\\r")
