# True Color to Alpha

A Krita Python plugin that implements a GIMP-style “Color to Alpha” filter.

Unlike Krita’s built-in Color to Alpha (As of December 2026), this version preserves residual color (legacy GIMP behavior). It is useful when you want to remove a background color while keeping the original hue of semi-transparent areas.



https://github.com/user-attachments/assets/3ebf2272-d0f4-4b24-8b16-33ee7dc1694f



## Features

- Target color picker
- Transparency Threshold and Opacity Threshold (sliders with numeric readout)
- Live preview (runs in the background so the UI stays responsive)
- Progress bar
- Non-destructive: the result is always written to a new layer
- Option to keep or remove the original layer
- Automatic NumPy download on first run (tested on Windows 64-bit only)

## Requirements

- Krita 5.2 or later (tested with Python 3.13)
- NumPy (for processing speed)

## Installation

1. Download the release `.zip`.
2. In Krita: **Tools → Scripts → Import Python Plugin…**
3. Select the zip and restart Krita.
4. **Settings → Configure Krita → Python Plugin Manager** → enable **True Color to Alpha**.
5. Restart Krita again.

The command appears under **Tools → Scripts → True Color to Alpha**.

## Usage

1. Select a layer.
2. Run the plugin.
3. Pick the color you want to make transparent.
4. Adjust the two thresholds if needed.
5. Click **OK**.
   - By default the original layer is removed and the result layer remains.
   - Tick **Keep original layer** if you want to preserve it (it stays hidden).

## Important Notes

- Currently supports only 8-bit RGBA layers. (8-bit per channel is the default in Krita and the practical default for the vast majority of digital images.)
- The result is always written to a new layer to avoid destructive changes with direct `setPixelData` on existing layers. This is a workaround for Krita's current API limit. (As of December 2026)
- Preview also uses the temporary layer (the original layer is hidden during preview). **This will create undo steps in Krita's undo history.**
- NumPy is downloaded on first use and stored inside the plugin folder (`libs/`). Deleting the plugin folder removes everything.
- I checked the overall plugin architecture by myself and addressed all the bugs I could find, but the code itself is written by Grok for the most part. Use it at your own risk.

## License

GPL-3.0. See the `LICENSE` file.

## Credits

- Algorithm inspired by GIMP’s legacy Color to Alpha.
- Development assistance: Grok 4.7 (xAI).

