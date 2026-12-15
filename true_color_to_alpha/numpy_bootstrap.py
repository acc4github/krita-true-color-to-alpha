import sys
import os
import json
import urllib.request
import zipfile
import platform
from PyQt5.QtWidgets import QMessageBox

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
LIBS_DIR = os.path.join(PLUGIN_DIR, "libs")
np = None


def version_key(v):
    return tuple(int(x) for x in v.split(".") if x.isdigit())


def get_platform_tag():
    system = sys.platform
    machine = platform.machine().lower()

    if system == "win32":
        if machine in ("amd64", "x86_64"):
            return "win_amd64"
        if machine in ("arm64", "aarch64"):
            return "win_arm64"
        if machine in ("x86", "i386", "i686"):
            return "win32"
    elif system == "darwin":
        if machine == "arm64":
            return "macosx_11_0_arm64"
        if machine == "x86_64":
            return "macosx_10_9_x86_64"
    elif system.startswith("linux"):
        if machine in ("x86_64", "amd64"):
            return "manylinux_2_17_x86_64"
        if machine in ("aarch64", "arm64"):
            return "manylinux_2_17_aarch64"
    return None


def _pick_wheel(releases, py_tag, plat_tag):
    """
    Select the newest wheel matching the current interpreter and platform.
    Returns (url, filename) or raises RuntimeError if none match.
    """
    candidates = []
    for version, files in releases.items():
        for f in files:
            name = f["filename"]
            if f"-{py_tag}-{py_tag}-" in name and plat_tag in name:
                candidates.append((version, f["url"], name))

    if not candidates:
        raise RuntimeError("No matching wheel found on PyPI")

    candidates.sort(key=lambda x: version_key(x[0]), reverse=True)
    return candidates[0][1], candidates[0][2]


def get_numpy():
    """Return the loaded numpy module, or None if it has not been loaded yet."""
    return np


def ensure_numpy():
    global np
    if np is not None:
        return np

    if LIBS_DIR not in sys.path:
        sys.path.insert(0, LIBS_DIR)

    try:
        import numpy
        np = numpy
        return np
    except ImportError:
        pass

    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat_tag = get_platform_tag()

    if plat_tag is None:
        QMessageBox.warning(None, "True Color to Alpha",
            "Automatic NumPy download is not available for this platform.\n"
            "Please place a matching NumPy into the plugin’s libs folder and restart.")
        return None

    reply = QMessageBox.question(
        None, "True Color to Alpha",
        "True Color to Alpha needs NumPy for speed.\n"
        "Download a matching NumPy wheel now?",
        QMessageBox.Yes | QMessageBox.No
    )
    if reply != QMessageBox.Yes:
        return None

    try:
        with urllib.request.urlopen("https://pypi.org/pypi/numpy/json", timeout=30) as r:
            data = json.loads(r.read().decode())

        url, filename = _pick_wheel(data["releases"], py_tag, plat_tag)

        os.makedirs(LIBS_DIR, exist_ok=True)
        wheel_path = os.path.join(LIBS_DIR, filename)
        urllib.request.urlretrieve(url, wheel_path)

        with zipfile.ZipFile(wheel_path, "r") as zf:
            zf.extractall(LIBS_DIR)
        os.remove(wheel_path)

        if "numpy" in sys.modules:
            del sys.modules["numpy"]

        try:
            import numpy
            np = numpy
            return np
        except ImportError:
            QMessageBox.information(
                None, "Restart required",
                "NumPy was downloaded successfully.\n"
                "Please restart Krita so the plugin can load it."
            )
            return None

    except Exception as e:
        QMessageBox.critical(
            None, "Download failed",
            f"Could not download NumPy:\n{e}\n\n"
            "Manual option:\n"
            "1. Download a matching numpy wheel from pypi.org\n"
            "2. Extract it into:\n"
            f"{LIBS_DIR}\n"
            "3. Restart Krita."
        )
        return None