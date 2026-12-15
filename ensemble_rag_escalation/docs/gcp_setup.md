# GCP setup: L4 Workbench VM, controllable from your laptop and Claude Code

**Current team VM:** project `nlp-mtq`, instance `nlp-course`, zone **`us-central1-a`**
(g2-standard-4 + 1× L4, created 2026-11-22 with `scripts/gcp_create_vm.sh`. L4s were sold out in all European zones.)

This follows [google_cloud_manual.pdf](google_cloud_manual.pdf) but uses the `gcloud` CLI on your own
machine instead of Cloud Shell. Then Claude Code (or you) can list, start, stop and SSH into the VM from the project folder.

**Which tooling:** Claude Code drives the plain **gcloud CLI** through its shell. This is the recommended path.

- The official MCP servers add little here:
  - `@google-cloud/gcloud-mcp` just wraps `gcloud` in a single `run_gcloud_command` tool.
  - The remote Compute Engine MCP server (`https://compute.googleapis.com/mcp`) does not cover Workbench instances, and it needs a custom OAuth client to set up.
- The MCP route is described as optional in step 8.

Run the commands in **PowerShell** unless noted. Replace `<PROJECT_ID>` and the other placeholders.

---

## 0. Per person: redeem your coupon

Each student gets one **USD 50** coupon: request it with your USI email, then redeem it in the console. Check the balance under **Billing → Credits**.

- Each coupon creates its own billing account, so each member runs their own project and VM.
- To share one VM, the owner adds teammates to the project: **IAM → Grant access**, role *Editor*, or *Notebooks Admin* + *Compute Instance Admin*.
- **Set a budget alert now:** go to **Billing → Budgets & alerts → Create budget**, set the amount to 50 USD, and add alerts at 50 / 80 / 100 %. This sends emails; it doesn't stop billing.

## 1. Update gcloud and create a separate configuration

Your default gcloud configuration points to another account and project. Keep it untouched and add a named one:

```powershell
gcloud components update
gcloud config configurations create nlp-usi
gcloud auth login                      # browser opens: sign in with the Google account holding the coupon
gcloud config set account <YOUR_GOOGLE_ACCOUNT>
```

Switch between configurations later with `gcloud config configurations activate nlp-usi` (or `default`).

## 2. Create the project and link billing

```powershell
gcloud projects create <PROJECT_ID> --name="NLP-MTQ"     # id must be globally unique, e.g. nlp-mtq-<yourname>
gcloud config set project <PROJECT_ID>
gcloud billing accounts list                              # find the coupon's billing account (ACCOUNT_ID)
gcloud billing projects link <PROJECT_ID> --billing-account=<ACCOUNT_ID>
```

## 3. Enable the APIs

```powershell
gcloud services enable compute.googleapis.com notebooks.googleapis.com aiplatform.googleapis.com
```

The Compute API takes a few minutes the first time.

## 4. Request GPU quota (console only)

1. Open **IAM & Admin → Quotas & System Limits** and filter by `GPUS_ALL_REGIONS`.
2. If the value is 0, click **Edit quota** and request **1**, with a justification like the one in the manual (NLP course at USI, education credits).
3. Wait for the approval email. It usually takes minutes to hours.

Check the value:

```powershell
gcloud compute project-info describe --format="value(quotas)" | Select-String GPUS_ALL_REGIONS
```

## 5. Create the Workbench VM

This is the manual's zone loop. It retries zones until one has a free L4. Run it in **Git Bash**:

```bash
PROJECT=<PROJECT_ID>
for zone in europe-west4-b europe-west4-c europe-west1-b europe-west1-c \
            europe-west3-a europe-west3-b europe-west6-b europe-west6-c \
            europe-west2-a europe-west2-b us-central1-a us-central1-b us-central1-c \
            us-east4-a us-east4-c us-east1-b us-east1-c us-west4-a us-west4-c; do
  echo "=== $zone ==="
  if gcloud workbench instances create nlp-course --project="$PROJECT" --location="$zone" \
       --machine-type=g2-standard-4 --accelerator-type=NVIDIA_L4 --accelerator-core-count=1 \
       --install-gpu-driver --boot-disk-type=PD_BALANCED --boot-disk-size=150 \
       --data-disk-type=PD_BALANCED --metadata=idle-timeout-seconds=3600; then
    echo "Created in $zone"; break
  fi
done
```

- Note the zone it prints, then save it as the default:
  ```powershell
  gcloud config set compute/zone <ZONE>
  ```
- `idle-timeout-seconds=3600` stops the VM after 60 idle minutes. Idle means no JupyterLab activity;
  **SSH work does not count**, so long installs over SSH can be cut off. We use 60 min rather than the
  manual's 20: every stop releases the L4, and restarting can fail with STOCKOUT.
  Change it while the VM is stopped:
  `gcloud workbench instances update nlp-course --location=us-central1-a --metadata=idle-timeout-seconds=3600`
- The manual's version also waits and retries when the error mentions quota. Use that version if step 4 is still pending.

## 6. Daily operations

```powershell
gcloud workbench instances list --location=<ZONE>
gcloud workbench instances start nlp-course --location=<ZONE>
gcloud workbench instances stop  nlp-course --location=<ZONE>      # ALWAYS when done
gcloud workbench instances describe nlp-course --location=<ZONE> --format="value(state,gceSetup.machineType)"
```

- **JupyterLab:** open **Vertex AI → Workbench** in the console and click *Open JupyterLab*. Then create the `sandbox` conda env from manual step 2 (the GPU stack).
- **If start fails** with "zone does not have enough resources", the L4s are taken. Retry later, or create an instance in another zone. The data disk stays in the original zone.

## 7. SSH from your laptop (for VS Code Remote-SSH, scp, or running Claude Code on the VM)

A Workbench instance is a normal Compute Engine VM with the same name:

```powershell
gcloud compute ssh nlp-course --zone=<ZONE>                       # first run creates an SSH key
gcloud compute config-ssh                                         # writes ~/.ssh/config entries for VS Code Remote-SSH
gcloud compute scp --recurse .\data nlp-course:~/mtq/ --zone=<ZONE>
```

- **If SSH times out**, the firewall may block port 22. Add `--tunnel-through-iap`, which needs the IAP firewall rule `35.235.240.0/20 → tcp:22`.
- **Getting the repo onto the VM:** use `git clone` (preferred once the repo is on GitHub/GitLab) or `scp`. Keep the HF cache on the persistent disk, e.g. `export HF_HOME=/home/jupyter/hf_cache`.

## 8. Claude Code access

**Recommended: gcloud through the shell.** Nothing to install. Once steps 1–3 are done in the `nlp-usi` configuration, Claude Code can run `gcloud ...` from this project.

- Per [AGENTS.md](../AGENTS.md) §9, it asks before creating, starting or stopping VMs.
- To skip prompts for read-only commands, add this to `.claude/settings.local.json` (personal, not committed):

```json
{
  "permissions": {
    "allow": [
      "Bash(gcloud workbench instances list:*)",
      "Bash(gcloud workbench instances describe:*)",
      "Bash(gcloud compute instances list:*)",
      "Bash(gcloud config list:*)",
      "Bash(gcloud billing accounts list:*)"
    ],
    "ask": [
      "Bash(gcloud workbench instances start:*)",
      "Bash(gcloud workbench instances stop:*)",
      "Bash(gcloud workbench instances create:*)",
      "Bash(gcloud workbench instances delete:*)",
      "Bash(gcloud compute instances delete:*)"
    ]
  }
}
```

**Optional: the gcloud MCP server.** It's in preview. It runs with your active gcloud account, and some commands are blocked by default:

```powershell
claude mcp add gcloud --scope user -- cmd /c npx -y @google-cloud/gcloud-mcp
claude mcp list
```

**Not recommended for this project: the remote Compute Engine MCP server** (`https://compute.googleapis.com/mcp`).

- It needs an OAuth web client (Google Auth Platform → Clients, redirect URI `https://claude.ai/api/mcp/auth_callback`), registered as a custom connector in Claude, plus the `roles/mcp.toolUser` role.
- It doesn't manage Workbench instances.

## 9. Cost checklist

- **Stop the VM** whenever you're done. The 60-minute idle stop is a safety net, not a plan.
- **A stopped VM still costs disk storage:** about 150 GB boot + 100 GB data PD-balanced, roughly USD 25/month. Delete the instance when the project is over.
- **Check credits weekly** under Billing → Credits.
