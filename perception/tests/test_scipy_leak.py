"""scipy 的 `splprep` 不可以每次呼叫都漏記憶體。

2026-09-14：基底映像帶的 scipy 1.18.0 每次 `splprep` 洩漏約 6.9 KB（容器內實測
3,000 次 +20 MB），監看 HUD 的 `sv.TraceAnnotator(smooth=True)` 每幀每台車呼叫一次，
長時間執行會耗盡記憶體。上游 scipy/scipy#25435（1.18.0 FITPACK 移植到 C
時引進的 fitpack_parcur 參考計數錯誤），1.18.1 修掉。修法是 Dockerfile 釘 `scipy==1.18.1`
（同一段程式 +0；1.16.3 也是 +0）加 `smooth=False`。這條測試守的是**根因本身**：不管誰呼叫
splprep，只要基底映像升版把有洩漏的 scipy 帶回來，在映像裡跑測試就會紅。

門檻 1 MB：正常版本 2,000 次的成長是 0 KB 量級；有洩漏的版本是 13 MB。
"""

import tracemalloc

import numpy as np
import pytest

splprep = pytest.importorskip("scipy.interpolate", reason="scipy 未安裝").splprep

N_CALLS = 2000
MAX_GROWTH_BYTES = 1 * 1024 * 1024


def _many_splprep(rng, n):
    for _ in range(n):
        xy = np.cumsum(rng.normal(size=(30, 2)), axis=0) * 10
        splprep([xy[:, 0], xy[:, 1]], s=20)


def test_splprep_重複呼叫不累積記憶體():
    rng = np.random.default_rng(0)
    tracemalloc.start(1)
    try:
        _many_splprep(rng, 100)                 # 暖機：模組層快取等一次性配置
        base = tracemalloc.get_traced_memory()[0]
        _many_splprep(rng, N_CALLS)
        grown = tracemalloc.get_traced_memory()[0] - base
    finally:
        tracemalloc.stop()
    assert grown < MAX_GROWTH_BYTES, (
        f"{N_CALLS} 次 splprep 後 Python 配置 +{grown / 1024:.0f} KB（每次 {grown / N_CALLS:.0f} B）——"
        "這版 scipy 會洩漏，Dockerfile 要釘回沒問題的版本（見檔頭）")
