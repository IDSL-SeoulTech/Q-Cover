"""Register the Q-Cover lmms-eval plugins, then run the lmms-eval CLI.

lmms-eval v0.2.0 does not auto-discover external models, so the plugins
(which call @register_model themselves) are imported before cli_evaluate.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# datasets 2.16.1 compat shim: some HF Hub feature schemas use `_type='List'`,
# which this datasets version does not register — aliasing to `Sequence` lets
# the GQA / ScienceQA loaders proceed.
import datasets.features.features as _datasets_features
_datasets_features.List = _datasets_features.Sequence

# Side-effect import: triggers the @register_model decorator at module load.
from plugin.llava_qcover import LlavaQCover  # noqa: F401

from lmms_eval.__main__ import cli_evaluate


if __name__ == "__main__":
    # Register the custom tasks bundled under tasks/ (mmstar).
    _custom_tasks = os.path.join(_ROOT, "tasks")
    if "--include_path" not in sys.argv and os.path.isdir(_custom_tasks):
        sys.argv += ["--include_path", _custom_tasks]
    cli_evaluate()
