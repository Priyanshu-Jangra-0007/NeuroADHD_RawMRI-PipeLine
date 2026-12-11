# Brain template record

**Choice:** `MNI152NLin6Asym` (FSL MNI152, 6th generation asymmetric), 2 mm for anatomical
registration. Functional data stays on the 3 mm CC200 atlas grid.

**Status:** approved by the project owner on 2026-12-10, provisional. It may be changed if it
does not work well. Supervisor approval is not recorded.

The machine-readable record is `configs/template_resources.json`.

## Get and check the files

The images are not stored in this repository. On your own computer:

```bash
pip install templateflow
python - <<'PY'
import shutil, pathlib
from templateflow import api

out = pathlib.Path("data/templates")
out.mkdir(parents=True, exist_ok=True)
for desc, suffix in [("brain", "T1w"), (None, "T1w"), ("brain", "mask")]:
    path = api.get("MNI152NLin6Asym", resolution=2, desc=desc, suffix=suffix, atlas=None)
    shutil.copy(path, out)
PY
python scripts/verify_templates.py --dir data/templates
```

The sizes and MD5 checksums come from the TemplateFlow repository at the commit in the manifest.
The SHA-256 values come from the project owner's download on 2026-12-10 (templateflow 25.1.2),
where all three files also matched size and MD5. The checker now requires all of these to match.

## Check registration with these files

```bash
python scripts/check_template_registration.py --profile full
python scripts/check_template_registration.py --profile converged
```

The script moves and bends a copy of the brain template by a known amount, registers it back, and
reports the overlap (Dice) and correlation before and after. The pass limits (0.95 and 0.90) are
provisional. A pass shows that the code works with these files. It does not show accuracy on real
brains.

## Use the template in a synthetic pipeline run

```bash
NEUROADHD_HMAC_KEY=local_test_key python scripts/run_poc_v2.py \
  --mode synthetic --atlas-mode canonical \
  --template-dir data/templates --output-dir outputs/approved_template_run
```

All recorded files are verified before the run starts. The scans are still synthetic; only the
registration target changes. `provenance.json` records the template under `template`. The
dashboard does not use this option, and real scans stay blocked.

## What is not established

- **Historical parity:** C-PAC 0.3.9.1's
  [default settings](https://github.com/FCP-INDI/C-PAC/blob/v0.3.9.1/configs/pipeline_config.yml)
  point to FSL's `MNI152_T1_2mm` files. The historical run did not use all defaults (its tissue
  thresholds differ), so its template is likely but unconfirmed.
- **Identical results:** C-PAC defaulted to ANTs registration; this pipeline uses DIPY.
- **Pipeline use:** only synthetic runs given `--template-dir` use these files.
  Without the option, a generated stand-in template is used.
- **Licence:** no LICENSE file was found in the source repository, and the
  [FSL licence](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) is free for non-commercial use only.

## Changing the choice

Edit `configs/template_resources.json` and this page together, then update the expected values in
`tests/unit/test_template_resources.py`.
