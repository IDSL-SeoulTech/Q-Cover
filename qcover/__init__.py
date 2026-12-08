"""Q-Cover — query-axis coverage optimization for visual token pruning."""

from .config import PruningConfig
from .registry import select_visual_tokens
from .selector import qcover_select
