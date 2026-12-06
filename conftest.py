"""Isolation for the WormDB domain tests (mirrors MemPalace's tests/conftest.py).

HOME is redirected and the developer's MEMPALACE_* settings are dropped before
any mempalace import, so nothing here can reach a real palace or a running
hub. Only this backend's own MEMPALACE_WORMDB_* switches are kept.

The tests run MemPalace's shared backend assertions, which live in the
MemPalace source tree (``tests/_backend_conformance.py``) and are not part of
an installed wheel. They are looked for, in this order: where
``MEMPALACE_WORMDB_CONFORMANCE`` says, beside the ``mempalace`` package this
interpreter imports (an editable or source install), and in a ``mempalace``
checkout next to this one.
"""

import importlib.util
import os
import sys
import tempfile

_session_home = tempfile.mkdtemp(prefix="mempalace_wormdb_")
os.environ["HOME"] = _session_home
os.environ["USERPROFILE"] = _session_home
os.environ["HOMEDRIVE"] = os.path.splitdrive(_session_home)[0] or "C:"
os.environ["HOMEPATH"] = os.path.splitdrive(_session_home)[1] or _session_home
for _name in [
    name
    for name in os.environ
    if name.startswith(("MEMPALACE_", "MEMPAL_")) and not name.startswith("MEMPALACE_WORMDB_")
]:
    os.environ.pop(_name)

_here = os.path.dirname(os.path.abspath(__file__))
CONFORMANCE_ENV = "MEMPALACE_WORMDB_CONFORMANCE"
CONFORMANCE_FILE = "_backend_conformance.py"


def _conformance_dir():
    """The directory holding MemPalace's shared backend assertions, or None."""
    places = []
    if os.environ.get(CONFORMANCE_ENV):
        places.append(os.environ[CONFORMANCE_ENV])
    # Found, not imported: nothing of mempalace runs before the settings above are gone.
    spec = importlib.util.find_spec("mempalace")
    if spec is not None and spec.origin:
        places.append(os.path.join(os.path.dirname(os.path.dirname(spec.origin)), "tests"))
    places.append(os.path.join(os.path.dirname(_here), "mempalace", "tests"))
    for place in places:
        if os.path.isfile(os.path.join(place, CONFORMANCE_FILE)):
            return place
    return None


_shared = _conformance_dir()
if _shared is None:
    raise RuntimeError(
        f"MemPalace's shared backend assertions ({CONFORMANCE_FILE}) were not found. "
        f"Set {CONFORMANCE_ENV} to the tests directory of a MemPalace checkout."
    )
for _path in (_here, _shared):
    if _path not in sys.path:
        sys.path.insert(0, _path)
