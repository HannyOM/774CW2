#!/usr/bin/env bash
# Run the load test against Azure at 10, 50 and 100 users, recording replica counts.
# Usage (from the project root, in Git Bash):  bash loadtest/run_azure.sh
set -u
URL=https://ca-incident-api.mangowave-5638650b.swedencentral.azurecontainerapps.io
REV=ca-incident-api--v3
OUT=loadtest/results
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

# Wake the app first, so the results measure steady load, not the cold start.
$PY -m src.smoke_test "$URL" | tail -1

# Record how many replicas Azure is running, every 15 seconds, in the background.
( echo "time,replicas" > "$OUT/replicas.csv"
  while true; do
    n=$(az containerapp replica list -n ca-incident-api -g rg-incident-mlops --revision "$REV" --query "length(@)" -o tsv 2>/dev/null)
    echo "$(date +%H:%M:%S),${n:-?}" >> "$OUT/replicas.csv"
    sleep 15
  done ) &
WATCH=$!

for USERS in 10 50 100; do
  echo "=== $USERS users"
  echo "$(date +%H:%M:%S),start-$USERS-users" >> "$OUT/replicas.csv"
  $PY -m locust -f loadtest/locustfile.py --host "$URL" --headless \
      -u "$USERS" -r 10 -t 90s --csv "$OUT/azure_u$USERS" --only-summary 2>&1 \
      | grep -E "Aggregated|Type|/predict|/health|Percentage|^-+$" | head -20
done

kill $WATCH
echo "=== replicas over time"; cat "$OUT/replicas.csv"
