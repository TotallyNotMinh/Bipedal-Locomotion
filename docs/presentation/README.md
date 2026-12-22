# Presentation (11 January 2027)

Offline copy of the slide deck "Temporal context for robust bipedal locomotion".
The editable original is the Claude slides artifact:
https://claude.ai/artifact/3DmLLa8rfzYjHRJZ56GZ5z (Share › Export gives PPTX/PDF from there).

| File | What it is |
|---|---|
| `slides.html` | Offline viewer. ←/→ or Space to move, F fullscreen, N speaker notes. Videos play on their slide. Needs internet only for the Google fonts. |
| `slides.pdf` | 14 pages, 1920×1080; videos shown as a still frame |
| `png/` | One PNG per slide |
| `speaker_notes.md` | All speaker notes |
| `source/` | Deck sources exported from the artifact (deck.json, deck.css, slides/*.html) |
| `assets/` | Images and videos used by the slides |
| `build.py`, `render_pdf.py` | Rebuild `slides.html` from `source/`, then render the PDF/PNGs (headless Firefox) |

If you edit the artifact, re-export `source/` and run `python build.py && python render_pdf.py`.
