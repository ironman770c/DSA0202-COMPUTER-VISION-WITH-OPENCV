"""Download the public sample data used by the eight tasks (needs Git and internet)."""
import shutil, subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

def git(*args, cwd=DATA):
    subprocess.run(["git", *args], cwd=cwd, check=True)

def sparse(url, folder, path, branch=None):
    if not (DATA / folder).exists():
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse",
            *(["--branch", branch] if branch else []), url, folder)
        git("sparse-checkout", "set", path, cwd=DATA / folder)

sparse("https://github.com/opencv/opencv.git", "opencv", "samples/data")
sparse("https://github.com/opencv/opencv.git", "cv4", "data/haarcascades", "4.x")
shutil.copy(DATA / "cv4/data/haarcascades/haarcascade_frontalface_default.xml", DATA)
if not (DATA / "castle").exists():
    git("clone", "--depth", "1", "https://github.com/openMVG/ImageDataset_SceauxCastle.git", "castle")
print("Sample data ready in", DATA)
