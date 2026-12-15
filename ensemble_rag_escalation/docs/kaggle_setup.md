# Kaggle: free T4 for prototyping

Use this while Google Cloud has no GPU capacity. Kaggle gives about 30 GPU hours per week for free.
It has **GPU T4 x2**, but we use only one T4, because the rules cap us at one GPU of up to 24 GB.

## One-time setup

1. **Sign in** at kaggle.com with your own account.
2. **Verify your phone number:** *Settings → Phone verification*. Without it, notebooks have no internet, so Ollama can't be installed and models can't be pulled.
3. **Upload the code and data bundle** as a private dataset:
   - Rebuild it after code changes:
     ```powershell
     python -I -c "import zipfile,pathlib as P; z=zipfile.ZipFile('data/kaggle/mtq-bundle.zip','w',8); [z.write(p,p.as_posix()) for p in P.Path('src').rglob('*.py')]; [z.write(p,'questions/'+p.name) for p in P.Path('data/questions').glob('*.jsonl')]"
     ```
   - On Kaggle: *Datasets → New Dataset*, upload `data/kaggle/mtq-bundle.zip`, title **mtq-bundle**, visibility **Private**. Kaggle unpacks the zip.
   - After a code change, upload a **new version** of the same dataset.
4. **Create the notebook:** *Code → New Notebook → File → Import Notebook*, and pick
   [notebooks/kaggle_prototype.ipynb](../notebooks/kaggle_prototype.ipynb).
5. **Notebook settings** (right panel):
   - *Accelerator*: **GPU T4 x2**. The notebook pins GPU 0.
   - *Internet*: **On**.
   - *Input → Add Input*: your **mtq-bundle** dataset.
6. **Run All.** The first run installs Ollama (about 1 minute) and pulls `qwen3:8b` (about 5 GB, 1–2 minutes).

## Notes

- **Credentials:** the prototype notebook doesn't touch the quiz server. When a notebook needs to play,
  store `MTQ_USERNAME` / `MTQ_PASSWORD` in *Add-ons → Secrets* and read them with
  `from kaggle_secrets import UserSecretsClient`. Never paste them into a cell.
- **One process per team account still applies:** don't play from Kaggle while the harvester or
  another member's bot is running.
- **Sessions are temporary:** `/kaggle/working` is kept only if you *Save Version*. Download result files
  from the Output panel into `artifacts/`.
- **GPU quota:** about 30 h per week per account, shown under *Settings → Quotas*. Turn the accelerator off
  when you're only reading.
