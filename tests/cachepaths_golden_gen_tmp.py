# Temporary: writes the golden for this machine from the current module. Removed in the commit after the goldens.
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_cachepaths_parity as parity  # noqa: E402

base = Path(sys.argv[1])
out = Path(sys.argv[2])
base.mkdir(parents=True, exist_ok=False)
answers = parity.collect(base)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(answers, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(f"wrote {len(answers)} cases to {out}")
