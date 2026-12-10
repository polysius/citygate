# Ghostty settings for citygate

`citygate.ghostty` is a Ghostty config snippet. It does three things:

- It sets the console's colours (background, foreground, cursor, selection and the 16 ANSI colours),
  a font size of 13 and a little window padding.
- It binds Ctrl+Shift+G to type `uv run --project <path> citygate console` into the focused shell
  and press Enter.
- It adds the same command to the command palette as "Open the citygate console".

Ghostty, kitty and WezTerm can draw images, so `citygate chart plan` and `citygate chart forecast`
show a PNG chart inline in a terminal using these settings. Other terminals get a Unicode chart.

## Load it

1. Edit the two `--project` paths in `citygate.ghostty` so they point at your citygate folder.
2. Add one line to your Ghostty config. On Windows that file is
   `%LOCALAPPDATA%\ghostty\config.ghostty`:

   ```
   config-file = ?C:/path/to/citygate/contrib/ghostty/citygate.ghostty
   ```

   The `?` in front of the path makes Ghostty skip the line without an error if the file is missing.
   Do not put quotes around it: Ghostty then reads the `?` as part of the file name. Settings from
   a file named by `config-file` load after the rest of your config, so they win.
3. Reload the config (Ghostty's reload shortcut, or restart it), then press Ctrl+Shift+G.

To check the file, run `ghostty +validate-config`.

Ctrl+Shift+G is unbound in Ghostty's default keybinds on Windows and Linux. If you already use it,
change the trigger on the `keybind` line.
