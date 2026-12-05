"""Stop-rule cases. No network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer_offline import confirm_stop


def test_confirm_stop_rule():
    assert confirm_stop([5, 8], 2, 4) == 8
    assert confirm_stop([5, 9], 2, 4) is None
    assert confirm_stop([5, 14], 2, 10) == 14
    assert confirm_stop([5, 15], 2, 10) is None
    assert confirm_stop([7], 1, 1) == 7
    assert confirm_stop([], 2, 4) is None
