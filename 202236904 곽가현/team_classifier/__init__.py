"""유니폼 색으로 축구 선수의 팀을 구분하는 패키지."""
from .field import grass_mask, field_mask
from .detector import detect_players, jersey_color
from .classifier import TeamClassifier, classify_frame
from .visualize import draw_results

__all__ = [
    "grass_mask", "field_mask", "detect_players", "jersey_color",
    "TeamClassifier", "classify_frame", "draw_results",
]
__version__ = "1.0.0"
