"""Verification tests for the offline Kaggle submission notebook compiler."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_kaggle_notebook import MODULE_ORDER, build_notebook


def test_build_notebook_and_unpack_import(tmp_path: Path):
    nb_path = build_notebook(REPO_ROOT, tmp_path / "gga_submission.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaRtxPro6000"
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is False
    assert len(nb["cells"]) >= len(MODULE_ORDER) + 5

    # Unpack every %%writefile cell into an isolated working directory and check AST + runtime import
    work_dir = tmp_path / "working"
    work_dir.mkdir()
    written = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("%%writefile /kaggle/working/"):
            first, body = src.split("\n", 1)
            rel = first.replace("%%writefile /kaggle/working/", "").strip()
            ast.parse(body, filename=rel)
            dest = work_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
            written.append(rel)
        else:
            ast.parse(src)

    assert written == MODULE_ORDER

    # Smoke-test importing unpacked agent.Agent and running one step in a clean subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{work_dir}{os.pathsep}{DATA_ROOT}"
    env["GGA_BACKEND"] = "mock"
    env["GGA_BYPASS_SOLVERS"] = "1"
    smoke = (
        "import io; from PIL import Image; "
        "from gga import protocol; from agent import Agent; "
        "buf = io.BytesIO(); Image.new('RGB', (320, 240), (30, 40, 50)).save(buf, format='JPEG'); "
        "obs = protocol.Observation(image=buf.getvalue(), elapsed_s=0.2, "
        "info={'description': 'Test game', 'controls': 'Use arrow keys', 'width': 320, 'height': 240, "
        "'remaining_s': 599.8, 'fps': 20, 'grid_frames': 4, 'watchdog_frames': 200, 'max_keys': 8, 'max_steps': 200}, "
        "frames=[(0.2, buf.getvalue())], held={'keys': [], 'buttons': [], 'pointer': None}, "
        "program_left_s=0.0, last_action={}, frame=4, program=[], history=[]); "
        "ag = Agent(); act = ag.step(obs, protocol.tools(320, 240)); "
        "protocol.validate(act.tool, act.params, 320, 240); print('OK:', act.tool)"
    )
    res = subprocess.run([sys.executable, "-c", smoke], cwd=str(work_dir), env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"Unpacked import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "OK:" in res.stdout
