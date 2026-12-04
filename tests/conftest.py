"""Suite-wide test configuration.

The only thing here is the Qt platform, and it has to be set before PyQt6 is
imported by any test module -- `conftest.py` is imported first, which is exactly
why it belongs here rather than in a fixture.
"""

from __future__ import annotations

import os

# "offscreen" renders into a buffer with no window manager, so the GUI tests
# (tests/integration/test_gui.py) never flash windows onto a developer's screen
# and run on a CI machine with no display at all. Widget geometry, painting and
# signals all behave normally; only the compositing is skipped.
#
# `setdefault`, not assignment: someone debugging a layout by hand wants to run
# `QT_QPA_PLATFORM=windows pytest tests/integration/test_gui.py` and actually see
# the windows.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
