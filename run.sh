#!/usr/bin/env bash
# Start the app on macOS or Linux. Same as `python3 run.py`, which does all the
# work: it used to be duplicated here, and this copy had none of run.py's
# checks (Python version, a failed install retried, changed dependencies).
cd "$(dirname "$0")"
exec python3 run.py "$@"
