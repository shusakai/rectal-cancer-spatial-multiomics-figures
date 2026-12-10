"""Helpers of the figure notebooks: run one script of reproduce/ and show the pictures it wrote.

The scripts need different conda environments (see README, "Installation").  Their names are taken from the
environment variables RCSM_ENV_MAIN, RCSM_ENV_SKNY, RCSM_ENV_STORIES and RCSM_ENV_INVITRO (defaults below).
"""
import glob
import io
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import config  # noqa: E402

ENVS = {
    "main": os.environ.get("RCSM_ENV_MAIN", "rcsm"),
    "skny": os.environ.get("RCSM_ENV_SKNY", "skny"),
    "stories": os.environ.get("RCSM_ENV_STORIES", "stories-rsc-cuda126"),
    "invitro": os.environ.get("RCSM_ENV_INVITRO", "invitro"),
}
_last = {"t": time.time()}


def run(script, *args, env="main"):
    """Run `python reproduce/<script> <args>` in the given environment; print the run time and the summary."""
    t0 = time.time()
    _last["t"] = t0
    cmd = ["conda", "run", "--no-capture-output", "-n", ENVS[env], "python", os.path.join("reproduce", script), *args]
    log = os.path.join(config.out_dir("logs"), os.path.basename(script).replace(".py", "") + ".log")
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    print("%s %s: %s in %.0f s (environment: %s)" % (script, " ".join(args), "finished" if rc == 0 else "FAILED (exit %d)" % rc,
                                                    time.time() - t0, env))
    for f in sorted(glob.glob(os.path.join(config.out_dir("summary"), "*.json"))):
        if os.path.getmtime(f) >= t0 - 1:
            s = json.load(open(f))
            print("\nsummary/%s" % os.path.basename(f))
            print(json.dumps(s, indent=1)[:6000])
    return rc


def show(*patterns, max_files=12, width=1300):
    """Show the pictures written by the last run that match the patterns (relative to the output directory)."""
    from IPython.display import Image, display
    from PIL import Image as PILImage
    PILImage.MAX_IMAGE_PIXELS = None
    out = config.out_dir("")
    files = []
    for p in patterns:
        files += sorted(glob.glob(os.path.join(out, p), recursive=True))
    files = [f for f in dict.fromkeys(files) if f.lower().endswith(".png") and os.path.getmtime(f) >= _last["t"] - 1]
    if not files:
        print("no picture written by the last run matches", patterns)
    for f in files[:max_files]:
        im = PILImage.open(f).convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)))
        b = io.BytesIO()
        im.save(b, "PNG", optimize=True)
        print(os.path.relpath(f, out))
        display(Image(data=b.getvalue()))
    if len(files) > max_files:
        print("... and %d more pictures in the output directory" % (len(files) - max_files))
