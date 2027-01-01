"""車牌辨識：正規化、格式判定、可讀性閘門、多幀投票。"""

from .base import normalize_plate, is_known_format, is_plausible

__all__ = ["normalize_plate", "is_known_format", "is_plausible"]
