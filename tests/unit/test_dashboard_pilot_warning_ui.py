"""Unit tests verifying endpoint-driven fail-closed pilot warning rendering."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from scripts import serve_dashboard


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_HTML = REPO_ROOT / "frontend" / "index.html"
PILOT_JS = REPO_ROOT / "frontend" / "pilot-readiness.js"


class TestDashboardPilotWarningUI(unittest.TestCase):
    """Ensure pilot-readiness warning is CSP-served and endpoint-driven."""

    def test_index_loads_external_pilot_script_without_inline_js_dependency(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        self.assertIn('<script defer src="/pilot-readiness.js"></script>', html)
        self.assertIn('id="pilot-readiness"', html)
        self.assertIn('id="pilotWarningBanner"', html)
        self.assertIn('id="pilotTopWarningBar"', html)
        self.assertIn('id="pilotPersistentWarning"', html)

    def test_server_serves_pilot_script_and_blocked_readiness_payload(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve_dashboard.DashboardHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                page = resp.read().decode("utf-8")
                self.assertIn("/pilot-readiness.js", page)
                self.assertIn(
                    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED",
                    page,
                )

            with urlopen(f"http://127.0.0.1:{port}/pilot-readiness.js", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                script = resp.read().decode("utf-8")
                self.assertIn("/api/pilot/readiness", script)

            with urlopen(f"http://127.0.0.1:{port}/api/pilot/readiness", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(payload["real_data_authorized"])
                self.assertEqual(payload["authorization_status"], "NOT_AUTHORIZED")
        finally:
            server.shutdown()
            server.server_close()

    def test_warning_renders_when_endpoint_says_blocked_and_hides_only_when_authorized(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node runtime required to execute frontend pilot-readiness script")

        blocked_payload = serve_dashboard.DashboardApplication().pilot_readiness_status()
        node_script = r"""
const fs = require("fs");
const assert = require("assert");
const mod = require(process.argv[1]);
const html = fs.readFileSync(process.argv[2], "utf-8");
const blockedPayload = JSON.parse(process.argv[3]);

function makeEl(id, hiddenInit = false) {
  const attrs = new Map();
  return {
    id,
    hidden: hiddenInit,
    textContent: "",
    innerHTML: "",
    className: "",
    dataset: {},
    classList: {
      toggle(cls, force) {
        if (force) attrs.set("cls:" + cls, "1");
        else attrs.delete("cls:" + cls);
      },
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    removeAttribute(k) { attrs.delete(k); },
    getAttribute(k) { return attrs.get(k); },
  };
}

// Verify all required element IDs exist in frontend/index.html
const requiredIds = [
  "pilotTopWarningBar",
  "pilotTopWarningText",
  "pilotWarningBanner",
  "pilotPersistentWarning",
  "pilotWarningSubtext",
  "pilotAuthBadge",
  "pilotAuthStatus",
  "pilotSlotsCount",
  "pilotSynthStatus",
  "pilotQcSummary",
  "pilotResourceSummary",
  "pilotToolsSummary",
  "pilotToolWarningsList",
  "pilotSlotsBody",
];

const elements = {};
for (const id of requiredIds) {
  assert(html.includes(`id="${id}"`), `Missing id="${id}" in frontend/index.html`);
  elements[id] = makeEl(id, false);
}

const doc = {
  getElementById(id) {
    return elements[id] || null;
  },
};

(async () => {
  // 1. Endpoint reports blocked -> warning renders visibly
  const blockedRes = await mod.refreshPilotReadiness(
    async () => ({ ok: true, json: async () => blockedPayload }),
    doc
  );
  assert.strictEqual(blockedRes.authorized, false);
  assert.strictEqual(blockedRes.warningShown, true);
  assert.strictEqual(elements.pilotWarningBanner.hidden, false);
  assert.strictEqual(elements.pilotTopWarningBar.hidden, false);
  assert.strictEqual(
    elements.pilotPersistentWarning.textContent,
    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED"
  );
  assert.strictEqual(
    elements.pilotTopWarningText.textContent,
    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED"
  );
  assert.strictEqual(elements.pilotAuthBadge.textContent, "NOT AUTHORIZED FOR REAL MRI");
  assert.strictEqual(elements.pilotSlotsCount.textContent, "6");
  assert(elements.pilotSlotsBody.innerHTML.includes("PENDING_NOT_AUTHORIZED"));

  // 2. Endpoint reports authorized -> warning hides (not hard-coded always on)
  const authPayload = {
    ...blockedPayload,
    real_data_authorized: true,
    authorization_status: "AUTHORIZED",
    readiness_state: "AUTHORIZED",
  };
  const authRes = await mod.refreshPilotReadiness(
    async () => ({ ok: true, json: async () => authPayload }),
    doc
  );
  assert.strictEqual(authRes.authorized, true);
  assert.strictEqual(authRes.warningShown, false);
  assert.strictEqual(elements.pilotWarningBanner.hidden, true);
  assert.strictEqual(elements.pilotTopWarningBar.hidden, true);
  assert.strictEqual(elements.pilotAuthBadge.textContent, "REAL MRI AUTHORIZED");

  // 3. Endpoint failure / network outage -> fails closed (warning renders again)
  const failRes = await mod.refreshPilotReadiness(
    async () => { throw new Error("network down"); },
    doc
  );
  assert.strictEqual(failRes.authorized, false);
  assert.strictEqual(failRes.warningShown, true);
  assert.strictEqual(elements.pilotWarningBanner.hidden, false);
  assert.strictEqual(elements.pilotTopWarningBar.hidden, false);
  assert.strictEqual(
    elements.pilotPersistentWarning.textContent,
    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED"
  );
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run(
            [
                node,
                "-e",
                node_script,
                str(PILOT_JS),
                str(INDEX_HTML),
                json.dumps(blocked_payload),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
