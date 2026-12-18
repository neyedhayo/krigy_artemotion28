# Run in Colab (CPU is enough). Makes one Codabench ZIP per experiment from the predictions saved on Drive.
import re, zipfile
from pathlib import Path
BASE = Path("/content/drive/MyDrive/artemotion-28-st1-reproduction/final_all_tasks")
if not BASE.exists():
    from google.colab import drive
    drive.mount("/content/drive")
NEED = {"st1": ["predictions_text.csv", "predictions_multimodal.csv"], "st2": ["predictions.csv"], "st3": ["predictions.csv"]}
out = BASE / "codabench_zips"; out.mkdir(exist_ok=True)
for task, names in NEED.items():
    for run in sorted((BASE / "predictions" / task).iterdir()):
        if not all((run / n).exists() for n in names):
            print("skipped, files missing:", run.name); continue
        path = out / f"{task}_{re.sub(r'[^A-Za-z0-9]+', '_', run.name).strip('_')}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names: z.write(run / n, n)
        print(path.name)
print("Saved in", out)
