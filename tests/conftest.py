"""No test plays or records real sound, so the audio library is replaced by an empty stand-in.

This lets the tests run on machines without a microphone, such as the GitHub Actions runner.
"""

import sys
from types import ModuleType

sys.modules["sounddevice"] = ModuleType("sounddevice")
