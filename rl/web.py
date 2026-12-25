"""Write the best model into the browser game.

    python -m rl.web
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "training" / "best_model" / "best_model.npz"
TARGET = ROOT / "assets" / "js" / "model.js"
NAMES = {"w1": "v1_w", "b1": "v1_b", "w2": "v2_w", "b2": "v2_b", "w3": "v3_w", "b3": "v3_b"}


def export(source: Path = SOURCE, target: Path = TARGET) -> None:
    with np.load(source) as data:
        rows = [
            f'  {name}: "{base64.b64encode(data[key].astype("<f4").tobytes()).decode()}",'
            for name, key in NAMES.items()
        ]
    text = "\n".join([
        "// The trained network. Written by `python -m rl.web`, do not edit.",
        "const LUDO_MODEL = {", *rows, "};", "",
        "// Base64 text to numbers.",
        "for (const [name, text] of Object.entries(LUDO_MODEL)) {",
        "  LUDO_MODEL[name] = new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);",
        "}", "",
        'if (typeof module !== "undefined") module.exports = { LUDO_MODEL };', "",
    ])
    target.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    export()
    print(f"Wrote {TARGET}")
