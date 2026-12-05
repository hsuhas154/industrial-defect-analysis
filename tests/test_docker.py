"""The Docker files agree with the project (Phase 4-7).

The image itself is built and run by continuous integration (the ``docker`` job
in ``.github/workflows/tests.yml``). These checks are the cheap part that can
drift silently: what the build context leaves out, what the image copies, and
how docker-compose.yml mounts the models.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO_ROOT / "Dockerfile"

# The image holds only the repository, not the Docker files' own copies of them.
pytestmark = pytest.mark.skipif(not DOCKERFILE.exists(), reason="the Docker files are not inside the image")


def _ignored() -> list:
    lines = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def _is_ignored(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pat) or path.split("/")[0] == pat for pat in _ignored())


def _copies() -> list:
    """Source paths of the Dockerfile's COPY lines."""
    out = []
    for line in DOCKERFILE.read_text().splitlines():
        if line.startswith("COPY "):
            parts = [p for p in line.split()[1:] if not p.startswith("--")]
            out += parts[:-1]
    return out


def test_build_context_leaves_out_data_models_and_private_files():
    for path in ("data", "experiments", "local_notes", ".git", "Project_Cram_Sheet.pdf", "Project_2.pdf",
                 ".venv", "notebooks"):
        assert _is_ignored(path), path


def test_image_copies_what_the_services_need_and_nothing_ignored():
    copies = _copies()
    for needed in ("requirements.txt", "src", "app", "configs"):
        assert needed in copies, needed
    for src in copies:
        assert (REPO_ROOT / src).exists(), src
        assert not _is_ignored(src), src


def test_image_python_is_tested_by_ci():
    version = re.search(r"^FROM python:(\d+\.\d+)", DOCKERFILE.read_text(), re.M).group(1)
    ci = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text())
    assert version in ci["jobs"]["pytest"]["strategy"]["matrix"]["python"]


def test_compose_mounts_models_read_only_and_runs_both_services():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    assert set(services) == {"api", "app"}
    for name, svc in services.items():
        mounts = svc["volumes"]
        assert "./experiments:/app/experiments:ro" in mounts, name
        assert "./data:/app/data:ro" in mounts, name
    cmd = re.search(r"^CMD (.+)$", DOCKERFILE.read_text(), re.M).group(1)
    assert yaml.safe_load(cmd) == services["api"]["command"]
    assert services["app"]["command"][:3] == ["streamlit", "run", "app/streamlit_app.py"]
    assert (REPO_ROOT / services["app"]["command"][2]).exists()


def _pins() -> dict:
    pins = {}
    for line in (REPO_ROOT / "docker" / "constraints.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, sep, version = line.partition("==")
            assert sep and version and "*" not in version, f"not an exact pin: {line}"
            pins[re.sub(r"[-_.]+", "-", name).lower()] = version
    return pins


def test_every_requirement_is_pinned_exactly_in_the_image():
    pins = _pins()
    for line in (REPO_ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name = re.sub(r"[-_.]+", "-", re.split(r"[<>=!~\[ ]", line)[0]).lower()
        name = "xgboost-cpu" if name == "xgboost" else name     # the image installs the CPU-only package
        assert name in pins, f"{name} is not pinned in docker/constraints.txt"


def test_image_keeps_the_training_versions():
    # The versions every NEU metrics file records as the training environment:
    # scikit-learn unpickles the classical models; scikit-image, OpenCV and NumPy compute their inputs.
    pins = _pins()
    assert pins["scikit-learn"] == "1.8.0" and pins["scikit-image"] == "0.26.0"
    assert pins["numpy"] == "2.4.3" and pins["opencv-python-headless"].startswith("4.13.0.")
    assert re.search(r"^FROM python:3\.12\.12-slim$", DOCKERFILE.read_text(), re.M)


def test_every_pip_install_in_the_image_uses_the_constraints():
    text = DOCKERFILE.read_text().replace("\\\n", " ")
    installs = re.findall(r"pip install [^&\n]+", text)
    assert installs
    for cmd in installs:
        assert "-c constraints.txt" in cmd, cmd
