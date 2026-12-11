"""Make the response_signing modules + test helpers importable as top-level names.

The subsystem lives under sglang.srt but must be testable offline (no torch).
Inserting the module directory (and the tests directory, for shared helpers)
onto sys.path lets tests ``import canonical`` / ``import helpers`` directly,
bypassing the heavy sglang package __init__ chain.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULE_DIR = os.path.dirname(_HERE)

for _path in (_MODULE_DIR, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)