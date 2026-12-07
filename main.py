"""Astral Age Sprint entry: hand in the sheet of stills from video.mp4.

Copies keyframes.jpg (the 8-still sheet made from video.mp4 with the
competition's exact ffmpeg commands) to /output/entry.png and prints its path.
Standard library only.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(src):
        raise SystemExit("keyframes.jpg not found next to main.py")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    main()
