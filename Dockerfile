# 感知層的執行映像。
#
# ── 基底用 digest 釘死，不用 :latest ────────────────────────────────
# latest 會在無人知情時被重推，症狀是「同一份程式碼昨天好好的今天壞了」，
# 而那種問題最難查——因為看起來什麼都沒改。
#
# 這個 digest 對應 2026-08-12 實測的：
#   ultralytics 8.4.118 / python 3.12.3 / torch 2.11.0+cu128
# 要升版時連同上面這行註解一起更新，否則下一個人無從得知釘的是什麼。
FROM ultralytics/ultralytics@sha256:7349b7de90154da9023e9723c22aa7c2933c5ab1c5eabc129e64ec2326d20b89

ENV TZ=Asia/Taipei \
    LANG=C.UTF-8 \
    # 不緩衝：緩衝會讓容器 log 看不到剛發生的事，而追蹤問題全靠 log
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# ultralytics 映像沒有的四個套件。**在 build 階段裝好，不要留到啟動時。**
#
# 原本是容器啟動時 pip install，失敗只印一行 echo 就繼續跑——而少了 lap
# （ByteTrack 的相依）會變成「偵測得到、追蹤不到」：tracker_id 全是 None、
# 畫面上沒有框也沒有軌跡，**且沒有任何錯誤訊息**。已實際踩過。
# 裝進映像之後，裝不起來就是建置失敗，馬上看得見。
#
# 版本全部釘死（2026-08-12 實測），避免建置時間不同就拿到
# 不同的套件版本。
#
# **boxmot 的 `__version__` 是錯的，不要拿它釘版本。** 22.0.0 的 wheel 裡
# `boxmot/__init__.py` 仍寫著 `__version__ = "19.0.0"`（上游忘了改），而
# dist-info 與 `importlib.metadata.version("boxmot")` 給的才是 22.0.0。
# 照 `__version__` 釘成 19.0.0 的話 pip 會裝到一個**API 完全不同**的版本：
# 19 沒有 `boxmot.trackers.registry`，`create_tracker` / `get_tracker_config`
# 都在那裡面，於是 CameraThread 建構子第一行就 ModuleNotFoundError、
# 兩支攝影機執行緒開機即死，而映像建置本身是成功的。
# 要查版本用：
#   python -c "from importlib.metadata import version; print(version('boxmot'))"
# **車輛偵測（PP-YOLOE+）走 onnxruntime-gpu，不是 paddlepaddle-gpu。**
#
# 試過 paddlepaddle-gpu，服務起不來。原因是它與
# torch 對同一組 CUDA 套件釘死了不同版本：
#
#     paddlepaddle-gpu 3.3.1  要求  nccl==2.25.1  cusparselt==0.6.3
#     torch 2.11.0+cu128      要求  nccl==2.28.9  cusparselt==0.7.1
#                                   cudnn==9.19.0.56
#
# paddle 把 nccl 降到 2.25.1，torch 的 libtorch_cuda.so 就少了
# `ncclCommShrink` 符號，而**車牌模型仍需要 ultralytics → torch**，
# 於是 load_models() 一 import 就死。那不是挑版本的問題，是無解的衝突。
#
# onnxruntime 不釘死那些套件（動態載入 CUDA 庫），與 torch 共存沒問題 ——
# alpr/ocr.py 早就這樣跑了。轉出來的 ONNX 結果與 Paddle Inference **完全
# 相同**（同一批 70 張都是 509 個偵測），而且快 3.4 倍。
#
# **`onnxruntime-gpu` 取代原本的 `onnxruntime`**（CPU 版）。同時裝兩個會讓
# 載入哪一個變成看 import 順序，那是最難查的一種問題。OCR 也會跟著吃到
# GPU 版，那是好事 —— 它本來就在同一個 process 裡搶 CPU。
#
# **版本被兩件事夾住：GPU 架構與基底的 CUDA 12.8。**
# 以 compute capability 12.0（sm_120）的 GPU 實測：
#
#     1.22.0   CUDA provider 起得來，但**沒有 sm_120 的 kernel**
#              -> CUDA 退去 JIT 編譯 PTX，實測 59,767 ms／幀、GPU-Util 0%
#     1.28.0   要 CUDA 13（libcublasLt.so.13），而 cu13 的 wheel 在
#              PyPI 與 pypi.nvidia.com 都建不起來 -> 退回 CPU 139 ms／幀
#     1.26.0   **CUDA 生效，24~32 ms／幀**  <- 用這個
#
# 挑錯版本**不會讓服務起不來**：onnxruntime 是靜靜退回 CPU，或是接受了
# CUDA provider 卻在背後 JIT。前者症狀是「幀率掉一個數量級」，後者更慘 ——
# 一分鐘才跑一幀而 GPU 使用率是 0%。兩者都不會有錯誤訊息。
# 因此 perceive/ppyoloe.py 會檢查生效的 provider 並在掉回 CPU 時記 ERROR，
# 而 60 秒管線那行 log 是判斷「有沒有在 JIT」的唯一依據。
#
# **模型要用 opset 17 匯出。** paddle2onnx 預設的 opset 12 在 1.22／1.26
# 都載不起來（Gather 的 ShapeInferenceError: data tensor must have rank >= 1），
# 只有 1.28 載得動 —— 換版本時這兩件事會一起咬人，兩邊都要對。
# **scipy 釘 1.18.1**（2026-09-14）：基底映像帶的 1.18.0 每次 `splprep` 洩漏約 6.9 KB，
# supervision 的 TraceAnnotator(smooth=True) 每幀每台車呼叫一次，長時間執行
# 會耗盡記憶體（smooth 已改 False，但那只是繞過呼叫）。
# 上游：1.18.0 把 FITPACK 從 Fortran 移植到 C 時引進，scipy/scipy#25435
# （fitpack_parcur 的 ap_t 參考計數錯誤）由 PR #25507 在 1.18.1（2026-08-21）修掉；
# 1.18.1 同一段程式實測 +0。只差一個修正版，其他相依看到的 API 不變。
# `tests/test_scipy_leak.py` 守著；升基底映像時若這條紅，
# 就是新版 scipy 又帶回洩漏。
RUN pip install --no-cache-dir \
        scipy==1.18.1 \
        onnxruntime-gpu==1.26.0 \
        grpcio==1.83.0 \
        supervision==0.30.0 \
        lap==0.5.13 \
        boxmot==22.0.0 \
        PyJWT==2.10.1 \
        cryptography==46.0.3

# **讓 onnxruntime 找得到 pip 裝的 CUDA 函式庫。**
#
# torch 會在 import 時自己 dlopen `nvidia-*` 套件裡的 .so，onnxruntime 不會
# —— 它靠系統的動態連結器，而那些路徑不在預設搜尋範圍。少了這一步的症狀是
# 「libcublasLt.so.12: cannot open shared object file」然後**靜靜退回 CPU**。
#
# 用 ldconfig 註冊而不是設 LD_LIBRARY_PATH：環境變數會被 exec 的子行程繼承
# 與覆寫，而且 ENV 不支援萬用字元展開，得把十幾條路徑寫死在 Dockerfile 裡。
RUN ls -d /usr/local/lib/python3.12/dist-packages/nvidia/*/lib \
        > /etc/ld.so.conf.d/nvidia-pip.conf \
 && ldconfig

# **不放模型權重。** 車牌模型、OCR 模型與字集在執行時掛入：
# 權重有數百 MB 而更新頻率遠低於程式碼，塞進映像等於每次建置與每次拉取都
# 多搬一次。另外 build 環境不一定連得到 GitHub releases，
# build 階段抓權重本來就不可靠——見 perception/requirements.txt 的說明。
COPY perception/ /app/perception/

# ultralytics 會把自動下載的權重寫進 CWD，所以執行目錄必須可寫
# （例如掛一個暫存目錄到 /workspace）。main.py 把
# sys.path[0] 設成腳本所在目錄而非 CWD，因此 import 不受影響。
WORKDIR /workspace

ENTRYPOINT ["python", "/app/perception/main.py"]
