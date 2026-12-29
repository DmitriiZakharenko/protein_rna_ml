#!/usr/bin/env python3
"""Append one dated line to docs/KD_AUDIT_LOG.md. Usage: python3 scripts/log_entry.py "what was done"."""
import datetime, sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "docs/KD_AUDIT_LOG.md"
if len(sys.argv) < 2:
    sys.exit(__doc__)
with open(LOG, "a") as f:
    f.write(f"- {datetime.date.today().isoformat()} {datetime.datetime.now().strftime('%H:%M')}: {' '.join(sys.argv[1:])}\n")
print("logged")
