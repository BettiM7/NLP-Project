#!/usr/bin/env bash
# Create the L4 Workbench instance in the first zone that has capacity (based on docs/google_cloud_manual.pdf).
# Usage (Git Bash):  bash scripts/gcp_create_vm.sh [PROJECT_ID] [INSTANCE_NAME]
#   ROUNDS=12 WAIT=600 bash scripts/gcp_create_vm.sh   # retry the whole zone list 12 times, 10 min apart
#   GPU=T4 bash scripts/gcp_create_vm.sh nlp-mtq nlp-t4  # fallback: NVIDIA T4 16 GB on n1-standard-4
#   ZONES_OVERRIDE="zone1 zone2" ...                      # custom zone list
# L4s are often sold out (STOCKOUT); failed attempts cost nothing. Billing starts once the instance runs.
# Stop it with:  gcloud workbench instances stop <INSTANCE_NAME> --location=<ZONE> --project=<PROJECT_ID>
set -u
PROJECT="${1:-nlp-mtq}"
NAME="${2:-nlp-course}"
ROUNDS="${ROUNDS:-1}"
WAIT="${WAIT:-600}"
GPU="${GPU:-L4}"
if [ "$GPU" = "T4" ]; then
  ACCEL=NVIDIA_TESLA_T4; MACHINE=n1-standard-4
  # T4 zones in Europe and North America (gcloud compute accelerator-types list)
  ZONES_OVERRIDE="${ZONES_OVERRIDE:-europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c europe-west1-d
       europe-west3-b europe-west2-a europe-west2-b us-central1-a us-central1-b us-central1-c us-central1-f
       us-east1-c us-east1-d us-east4-a us-east4-b us-east4-c us-west1-a us-west1-b}"
else
  ACCEL=NVIDIA_L4; MACHINE=g2-standard-4
fi
# Every zone offering L4 (gcloud compute accelerator-types list), Europe first, then North America, then Asia.
ZONES="europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c
       europe-west3-a europe-west3-b europe-west6-b europe-west6-c europe-west2-a europe-west2-b
       us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-central1-a us-central1-b us-central1-c
       northamerica-northeast1-b northamerica-northeast1-c northamerica-northeast2-a northamerica-northeast2-b
       us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c
       asia-south1-a asia-south1-b asia-south1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c
       asia-east1-a asia-east1-b asia-east1-c asia-northeast1-a asia-northeast1-b asia-northeast1-c
       asia-northeast3-a asia-northeast3-b"
ZONES="${ZONES_OVERRIDE:-$ZONES}"

for round in $(seq 1 "$ROUNDS"); do
  echo "##### round $round/$ROUNDS  $(date -u +%H:%M:%SZ)"
  for zone in $ZONES; do
    while true; do
      out=$(gcloud workbench instances create "$NAME" --project="$PROJECT" --location="$zone" \
            --machine-type=$MACHINE --accelerator-type=$ACCEL --accelerator-core-count=1 \
            --install-gpu-driver --boot-disk-type=PD_BALANCED --boot-disk-size=150 \
            --data-disk-type=PD_BALANCED \
            --metadata=idle-timeout-seconds=3600 2>&1) && { echo "$out"; echo "Created in $zone"; exit 0; }
      if echo "$out" | grep -qi "already exists"; then echo "Instance $NAME already exists"; exit 1; fi
      if echo "$out" | grep -qiE "STOCKOUT|enough resources|RESOURCE_POOL_EXHAUSTED"; then
        echo "$zone: no capacity"; break
      fi
      echo "=== $zone ==="; echo "$out" | head -3
      echo "$out" | grep -qi quota || break          # other error: try the next zone
      echo "Quota still held, waiting 2 minutes before retrying $zone"
      sleep 120
    done
  done
  [ "$round" -lt "$ROUNDS" ] && { echo "no zone had capacity; next round in $WAIT s"; sleep "$WAIT"; }
done
echo "No zone had capacity. Try again later."
exit 1
