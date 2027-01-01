"""由 proto/lpss.proto 產出的 gRPC 程式碼與事件分發。

產碼指令（proto 改動後必須重跑）：

    python -m grpc_tools.protoc -I proto \
        --python_out=perception/rpc --grpc_python_out=perception/rpc \
        --pyi_out=perception/rpc proto/lpss.proto

grpc_tools 產出的 lpss_pb2_grpc.py 使用絕對 import（`import lpss_pb2`），
在 package 內會找不到。把本目錄加進 sys.path 是最小侵入的解法 ——
另一種是產碼後改寫 import，但那會在每次重新產碼時被覆蓋。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from . import lpss_pb2, lpss_pb2_grpc  # noqa: E402

__all__ = ["lpss_pb2", "lpss_pb2_grpc"]
