"""產出的 gRPC 程式碼必須跟得上 proto。

**這一組是實際 Unimplemented 之後補的。** proto 加了 `ApplyCrossAlignment`
與 `AlignmentLine`、服務端也寫好了實作，但**沒有重新產碼** ——
產出的 `lpss_pb2_grpc.py` 是 commit 進版控的。

於是：測試全過、映像上線、方法確實存在於 `service.py`，
但 gRPC 沒有註冊它，呼叫端只拿到
`Status(StatusCode="Unimplemented", Detail="Method not found!")`。
`rpc/__init__.py` 的檔頭第一行就寫著「proto 改動後必須重跑」。

守法：拿 proto 的文字當真相，檢查每一個 rpc 與 message 都出現在產出檔裡。

**比對要用詞界，不能用子字串。** 用 `in` 寫的第一版完全擋不住 ——
把 `ApplyCrossAlignment` 改成 `ApplyCrossAlignmentXX` 之後 `in` 仍然成立，
測試照樣綠。那一版是實際驗證過才發現沒用的。
"""

import os
import re

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROTO = os.path.join(os.path.dirname(_ROOT), "proto", "lpss.proto")
_GRPC = os.path.join(_ROOT, "rpc", "lpss_pb2_grpc.py")
_PB2 = os.path.join(_ROOT, "rpc", "lpss_pb2.py")

_CODEGEN = ("python -m grpc_tools.protoc -I proto "
            "--python_out=perception/rpc --grpc_python_out=perception/rpc "
            "--pyi_out=perception/rpc proto/lpss.proto")


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _proto_or_skip():
    """讀 proto；讀不到就跳過。

    **測試容器可能只掛 `perception/`**，
    而 proto/ 是它的兄弟目錄 —— 在容器裡不存在。硬讀會讓測試紅在一個
    與程式碼無關的地方。

    代價是「忘了重新產碼」這件事**在容器裡擋不住，只在開發機擋得住**。
    容器裡也擋得住的是下面那條「服務端有沒有覆寫」—— 它不需要 proto。
    """
    if not os.path.isfile(_PROTO):
        pytest.skip(f"找不到 {_PROTO}（容器只掛 perception/），"
                    "這條只在開發機上檢查")
    return _read(_PROTO)


def _missing(names, text):
    """哪些名字沒有以完整詞的形式出現在 text 裡。"""
    return [name for name in names
            if re.search(r"\b" + re.escape(name) + r"\b", text) is None]


def test_每一個_rpc_都有產出():
    names = re.findall(r"^\s*rpc\s+(\w+)", _proto_or_skip(), re.MULTILINE)
    assert names, "proto 裡一個 rpc 都沒有，測試本身壞了"
    missing = _missing(names, _read(_GRPC))
    assert not missing, (
        f"這些 rpc 沒有出現在產出的 gRPC 程式碼裡：{missing}。"
        f"改了 proto 要重新產碼：{_CODEGEN}")


def test_每一個_message_都有產出():
    """**問產出模組本身，不要比對檔案文字。**

    新版 protobuf 把 schema 存成序列化的描述元，訊息名只有一部分會以可讀的
    ASCII 出現在 .py 裡 —— 用文字比對會謊報「沒產出」（實測 PlateRead、
    ApplyAlignmentReply、Alert 三個就是這樣被誤判的）。
    """
    from rpc import lpss_pb2

    names = re.findall(r"^message\s+(\w+)", _proto_or_skip(), re.MULTILINE)
    assert names
    produced = set(lpss_pb2.DESCRIPTOR.message_types_by_name)
    missing = [n for n in names if n not in produced]
    assert not missing, f"這些 message 沒有產出：{missing}。要重新產碼：{_CODEGEN}"


def test_服務端實作了_proto_宣告的每一個_rpc():
    """**產碼跟得上還不夠，實作也要跟得上。**

    少實作一個的症狀與沒產碼一樣（Unimplemented），但修法完全不同：
    前者是忘了跑產碼指令，後者是忘了寫方法。

    **不能用 hasattr。** 產出的 servicer 基底類已經替每個方法定義了樁
    （內容是回 Unimplemented），繼承之後 hasattr 永遠成立 ——
    而那正是真實故障的樣子。要比的是「有沒有覆寫掉基底的那一份」。
    這一版是實際驗證過才改的：hasattr 版本在「刪掉實作」時完全不會紅。
    """
    from rpc import lpss_pb2_grpc
    from rpc import service as service_module

    # **方法清單取自產出的 servicer，不是 proto** —— 這樣在容器裡
    # （只掛 perception/、沒有 proto）一樣跑得動，而這條正是唯一能在那裡
    # 擋下 Unimplemented 的檢查。
    base = lpss_pb2_grpc.PerceptionServiceServicer
    names = [n for n in vars(base) if not n.startswith("_")]
    assert names, "產出的 servicer 一個方法都沒有，測試本身壞了"
    impl = service_module.PerceptionService
    missing = [n for n in names
               if getattr(impl, n, None) is getattr(base, n, None)]
    assert not missing, f"service.py 沒有覆寫（等於沒實作）：{missing}"
