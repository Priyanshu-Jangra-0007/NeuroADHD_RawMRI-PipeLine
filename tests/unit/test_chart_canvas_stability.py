"""Regression: repeated ROI clicks must not make the time-series canvas grow without bound."""

from __future__ import annotations

import subprocess
from pathlib import Path

APP_JS = Path(__file__).resolve().parents[2] / "frontend" / "app.js"

NODE_SCRIPT = r"""
const assert = require("assert");
global.document = {
  readyState: "complete", getElementById: () => null, addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null,
};
global.window = { devicePixelRatio: 2 };
const app = require(process.argv[1]);

// Like a real <canvas>: assigning .width/.height rewrites the width/height attributes.
const attrs = { width: "520", height: "160" };
const canvas = {
  dataset: {},
  clientWidth: 491,
  getAttribute: (name) => attrs[name] ?? null,
  get width() { return Number(attrs.width); },
  set width(v) { attrs.width = String(v); },
  get height() { return Number(attrs.height); },
  set height(v) { attrs.height = String(v); },
  getContext: () => ({
    scale() {}, clearRect() {}, fillRect() {}, fillText() {}, beginPath() {}, moveTo() {},
    lineTo() {}, stroke() {}, strokeRect() {},
  }),
};
for (let i = 0; i < 12; i++) {
  app.drawMultipleTimeseries(canvas, [{ values: [0.1, 0.2, 0.15, 0.3], color: "#000", label: "ROI_001" }]);
}
assert.strictEqual(canvas.height, 320, `canvas height grew to ${canvas.height}`);
assert.strictEqual(canvas.width, 982, `canvas width grew to ${canvas.width}`);
console.log("OK");
"""


def test_repeated_timeseries_draws_keep_canvas_size_constant() -> None:
    proc = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(APP_JS)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
