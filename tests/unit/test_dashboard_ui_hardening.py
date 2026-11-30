"""Unit tests covering CSP hygiene, removal of simulations, live endpoint wiring, and API docs."""
from __future__ import annotations

import json
import re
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
WORKBENCH_CSS = REPO_ROOT / "frontend" / "workbench.css"
WORKBENCH_JS = REPO_ROOT / "frontend" / "workbench.js"
DESIGN_FRONT = REPO_ROOT / "frontend" / "website_design.html"
DESIGN_DOC = REPO_ROOT / "project_documentation" / "website_design.html"


class TestDashboardUIHardening(unittest.TestCase):
    """Verify strict CSP external assets, no client simulation, and live authorization/API docs."""

    def test_item2_strict_csp_and_external_assets(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        self.assertNotIn("<style>", html)
        self.assertIsNone(re.search(r"<script>(?!\s*</script>)", html))
        self.assertIsNone(re.search(r'\sstyle="', html))
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", html, flags=re.IGNORECASE))
        self.assertIn('<link rel="stylesheet" href="/workbench.css">', html)
        self.assertIn('<script defer src="/workbench.js"></script>', html)
        self.assertIn('<script defer src="/pilot-readiness.js"></script>', html)
        self.assertTrue(WORKBENCH_CSS.is_file())
        self.assertTrue(WORKBENCH_JS.is_file())

        server = ThreadingHTTPServer(("127.0.0.1", 0), serve_dashboard.DashboardHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            for route in ("/", "/workbench.css", "/workbench.js", "/pilot-readiness.js"):
                with urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    csp = resp.headers.get("Content-Security-Policy", "")
                    self.assertIn("style-src 'self'", csp)
                    self.assertIn("script-src 'self'", csp)
                    self.assertNotIn("unsafe-inline", csp)
        finally:
            server.shutdown()
            server.server_close()

    def test_item3_no_hardcoded_probabilities_or_client_simulation(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        js = WORKBENCH_JS.read_text(encoding="utf-8")
        js_no_comments = re.sub(r"//.*", "", js)

        for forbidden in ("52.4%", "47.6%", "probAdhd", "probCtrl", "simulatePipelineRun", "Math.sin"):
            self.assertNotIn(forbidden, html)
            self.assertNotIn(forbidden, js_no_comments)

        self.assertIn("Not available (no live inference endpoint)", html)
        self.assertIn("Synthetic demonstration only", html)

    def test_item4_verification_and_defacing_labels_replace_static_claims(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        js = WORKBENCH_JS.read_text(encoding="utf-8")

        for stale in ("VERIFIED SAFE", "0.0 BRAIN TISSUE LOSS", "0.0mm LOSS (VERIFIED)"):
            self.assertNotIn(stale, html)

        self.assertIn('id="pipelineVerificationBadge"', html)
        self.assertIn('id="defacingStatusBadge"', html)
        self.assertIn('id="specDefacingStatus"', html)
        self.assertIn("SKIPPED_TOOL_UNAVAILABLE", html)
        self.assertIn("outputs/step3_validation/step3_validation_report.json", html)
        self.assertIn("docs/STEP6_MRI_DEFACING_AND_ANONYMIZATION.md", html)
        self.assertIn("/api/pipeline/verification", js)
        self.assertIn("SKIPPED_TOOL_UNAVAILABLE", js)

    def test_item5_server_pill_and_auth_kpi_reflect_authorization_endpoint(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node runtime required to execute frontend workbench.js")

        not_auth_payload = serve_dashboard.DashboardApplication().authorization_status()
        node_script = r"""
const fs = require("fs");
const assert = require("assert");
const mod = require(process.argv[1]);
const html = fs.readFileSync(process.argv[2], "utf-8");
const notAuthPayload = JSON.parse(process.argv[3]);

function makeEl(id) {
  return { id, textContent: "", className: "" };
}

const els = {
  serverPillText: makeEl("serverPillText"),
  kpiAuthState: makeEl("kpiAuthState"),
  kpiAuthPending: makeEl("kpiAuthPending"),
};
for (const id of Object.keys(els)) {
  assert(html.includes(`id="${id}"`), `Missing id="${id}" in frontend/index.html`);
}
const doc = { getElementById: (id) => els[id] || null };

(async () => {
  // 1. Mocked NOT_AUTHORIZED response
  const resBlocked = await mod.refreshAuthorizationTelemetry(
    async () => ({ ok: true, json: async () => notAuthPayload }),
    doc
  );
  assert.strictEqual(resBlocked.authorized, false);
  assert.strictEqual(els.serverPillText.textContent, "SYNTHETIC ONLY - REAL DATA LOCKED");
  assert.strictEqual(els.kpiAuthState.textContent, "NOT_AUTHORIZED");
  assert(els.kpiAuthPending.textContent.includes("23/23"));

  // 2. HTTP / network error -> fail closed
  const resErr = await mod.refreshAuthorizationTelemetry(
    async () => { throw new Error("offline"); },
    doc
  );
  assert.strictEqual(resErr.authorized, false);
  assert.strictEqual(els.serverPillText.textContent, "SYNTHETIC ONLY - REAL DATA LOCKED");
  assert.strictEqual(els.kpiAuthState.textContent, "NOT_AUTHORIZED");

  // 3. Explicit AUTHORIZED response -> updates pill out of locked text
  const resAuth = await mod.refreshAuthorizationTelemetry(
    async () => ({
      ok: true,
      json: async () => ({
        ...notAuthPayload,
        real_data_authorized: true,
        authorization_status: "AUTHORIZED",
        pending_items_count: 0,
        total_items_count: 23,
      }),
    }),
    doc
  );
  assert.strictEqual(resAuth.authorized, true);
  assert.strictEqual(els.kpiAuthState.textContent, "AUTHORIZED");
  assert.notStrictEqual(els.serverPillText.textContent, "SYNTHETIC ONLY - REAL DATA LOCKED");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run(
            [node, "-e", node_script, str(WORKBENCH_JS), str(INDEX_HTML), json.dumps(not_auth_payload)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")

    def test_item6_api_tab_and_static_prototype_banners(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        self.assertIn('id="tab-api"', html)
        api_tab = html.split('id="tab-api"', 1)[1]
        for expected in (
            "/api/health",
            "/api/authorization",
            "/api/authorization/readiness",
            "/api/pilot/readiness",
            "/api/pipeline/verification",
            "/api/runs",
            "/api/intake/sessions",
        ):
            self.assertIn(expected, api_tab)
        for stale in ("/api/pilot/tracker", "/api/inference", "/api/timeseries/", "/api/artifacts/", "overall_state"):
            self.assertNotIn(stale, api_tab)

        for path in (DESIGN_FRONT, DESIGN_DOC):
            self.assertIn("static design prototype - not functional", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
