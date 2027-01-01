"""PP-YOLOE+ 車輛偵測（Paddle Inference），取代 ultralytics YOLO。

## 為什麼換

同一批實際畫面、兩邊都用 conf 0.25 比較，PP-YOLOE+_l 抓到的車明顯多於 yolo26m，
且幾乎涵蓋後者抓到的全部。目視確認多抓的是真車，集中在遠場小目標。

## 為什麼是 ONNX 而不是 Paddle Inference

**因為 paddlepaddle-gpu 與 torch 不能共存在同一個映像。** 兩邊都用 `==`
釘死同一組 CUDA 套件的不同版本：

    paddlepaddle-gpu 3.3.1  要求  nccl==2.25.1  cusparselt==0.6.3
    torch 2.11.0+cu128      要求  nccl==2.28.9  cusparselt==0.7.1
                                  cudnn==9.19.0.56

實際踩過：paddle 把 nccl 降到 2.25.1，torch 的 libtorch_cuda.so 就少了
`ncclCommShrink` 符號，而**車牌模型仍需要 ultralytics → torch**，於是
`load_models()` 一 import 就 ImportError，服務起不來。
那不是版本挑選問題，是無解的相依衝突（2026-08-19）。

onnxruntime-gpu 不釘死那些 pip 套件（它動態載入 CUDA 庫），與 torch 共存
沒問題 —— `alpr/ocr.py` 早就這樣跑了。

**而且轉出來的 ONNX 更快、結果完全一致。** 同一批 70 張畫面：

    Paddle Inference   共 509（汽車 366／機車 50／巴士 3／貨車 90）  259 ms/張
    ONNX Runtime       共 509（完全相同）                             76 ms/張

轉檔在 Linux 容器裡做（`paddle2onnx==1.2.3` 配 `paddlepaddle==2.6.2`；
開發機 Windows 上 paddle2onnx 的 DLL 載不起來，而 paddle 3.x 的 PIR parser
讀不了 2.6 匯出的模型）。轉檔時 `multiclass_nms3` 會讓 ONNX **只支援
batch_size == 1** —— 我們一次一幀，沒有影響。

**匯出要指定 `--opset_version 17`。** paddle2onnx 預設的 opset 12 在
onnxruntime 1.22 上載不起來（`p2o.Gather.8` 的 ShapeInferenceError:
data tensor must have rank >= 1），而 1.28 載得動 —— 於是「換 onnxruntime
版本」與「模型 opset」會一起咬人，兩邊都要對。

## 跑在 GPU 上需要的三件事

1. **`onnxruntime-gpu` 的版本要同時滿足 GPU 架構與映像的 CUDA。**
   以 sm_120 的 GPU＋基底 cu128 實測：
   1.22 的 CUDA provider 起得來但沒有 sm_120 kernel，CUDA 改去 JIT 編譯
   PTX，**59,767 ms／幀而 GPU-Util 0%**；1.28 要 CUDA 13、cu13 的 wheel
   裝不起來而退回 CPU（139 ms／幀）；**1.26.0 才對，24~32 ms／幀**。
2. 模型 opset >= 16（見上）
3. pip 裝的 CUDA 函式庫要讓動態連結器找得到（Dockerfile 用 ldconfig 註冊
   `nvidia/*/lib`）—— torch 會自己 dlopen，onnxruntime 不會

**三件事有任何一件沒做到都不會報錯**：要嘛靜靜退回 CPU，要嘛接受了 CUDA
provider 卻在背後 JIT。所以建構時會檢查生效的 provider、掉回 CPU 記一行
ERROR；而「有沒有在 JIT」只能從 60 秒管線那行 log 的幀率看出來。

## 模型從哪來

PaddleDetection 的 COCO 預訓練權重，用 `tools/export_model.py` 匯出成
inference model（`model.pdmodel` + `model.pdiparams`）。

**不可以用 AIC21 那個車輛專用版**（`picodet_l_640_aic21mtmct_vehicle`）：
它的 `label_list` 只有 `car` 一類，機車、巴士、貨車全都沒有，而機車是必要的一類；它的輸出還是未經 NMS 的 8 個多尺度張量，後處理得自己寫。
COCO 版有 80 類含 `motorcycle`，與既有的 `VEHICLE_CLASSES` 直接相容。

**匯出要用 paddlepaddle 2.6.x。** paddle 3.x 改用 PIR，與 PaddleDetection
2.9 的靜態圖 API 不相容，匯出會在 `sigmoid()` 上拋
「argument must be Value, but got Variable」。執行期用 3.x 沒問題，
不相容的只有匯出那一步。
"""

import logging
import time

import numpy as np

log = logging.getLogger("perceive.ppyoloe")

# 匯出時固定的輸入邊長。`infer_cfg.yml` 的 use_dynamic_shape 是 false，
# 所以這個值由模型決定，不是可調參數 —— 見 __init__ 對 imgsz 的處理。
INPUT_SIZE = 640


class PPYoloeDetector:
    """一支攝影機一個實例。**只偵測，不追蹤**（追蹤是 boxmot 的事）。"""

    def __init__(self, model_path, conf=0.30, classes=None, device="gpu",
                 imgsz=None):
        """`model_path` 是 `.onnx` 檔。

        **`imgsz` 傳進來會被拒絕，不是被忽略。** 模型匯出時就把輸入固定成
        640x640（use_dynamic_shape=false），給了別的值也不會生效。
        安靜吃掉參數的代價已經付過一次：包裝層收了 `frame_rate=15` 印進
        log，而 boxmot 實際用的是 30，`max_age` 因此差一倍，兩行 log 擺在
        一起才看得出來。所以這裡寧可讓它開機就失敗。
        """
        if imgsz is not None and int(imgsz) != INPUT_SIZE:
            raise ValueError(
                f"PP-YOLOE+ 的輸入在匯出時固定為 {INPUT_SIZE}x{INPUT_SIZE}"
                f"（infer_cfg.yml 的 use_dynamic_shape=false），"
                f"不能改成 {imgsz}。要換解析度必須重新匯出模型。")

        import onnxruntime as ort              # 延後匯入：載入很重

        if device == "gpu":
            # **CPU 一定要留在候選裡。** 只給 CUDA 的話，provider 起不來時
            # onnxruntime 是印一行 warning 然後靜靜退回 CPU，而不是報錯 ——
            # 症狀會是「幀率莫名其妙掉到剩幾 fps」，看不出是掉到 CPU 了。
            # 留著 CPU 當退路，但**啟動時把實際用到的 provider 印出來**，
            # 這樣掉回 CPU 這件事在 log 裡看得見。
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(model_path, providers=providers)
        self._conf = float(conf)
        self._classes = set(int(c) for c in classes) if classes else None
        active = self._session.get_providers()
        log.info("PP-YOLOE+ 載入 %s（providers=%s conf=%.2f classes=%s "
                 "輸入固定 %dx%d）", model_path, active, self._conf,
                 sorted(self._classes) if self._classes else "全部",
                 INPUT_SIZE, INPUT_SIZE)
        if device == "gpu" and "CUDAExecutionProvider" not in active:
            log.error("要求 GPU 但 CUDAExecutionProvider 沒起來，"
                      "現在跑在 CPU 上 —— 幀率會掉一個數量級。"
                      "檢查 onnxruntime-gpu 是否安裝、CUDA 版本是否相符。")

    def detect(self, image):
        """回傳 `(xyxy, confidence, class_id, elapsed_ms)`，都是 numpy 陣列。

        座標已還原到 `image` 的原始尺度。
        """
        import cv2

        started = time.monotonic_ns()
        height, width = image.shape[:2]

        # **/255 不能省。** infer_cfg 的 NormalizeImage 沒寫 is_scale，而
        # PaddleDetection 那個 operator 的預設就是 True —— norm_type=none
        # 只代表不減 mean 不除 std。漏掉的症狀是幾乎什麼都偵測不到
        # （實測 140 張只抓到 27 個，且與另一個偵測器的結果零重疊），
        # 而那看起來像「模型不適用」，不像前處理錯。
        resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE),
                             interpolation=cv2.INTER_LINEAR)
        blob = (resized[:, :, ::-1].astype("float32").transpose(2, 0, 1)[None]
                / 255.0)
        # scale_factor 是 (縮放後/原始)，模型靠它把座標還原回原圖。
        # 順序是 (y, x)，與 PaddleDetection 的 preprocess 一致。
        scale = np.array([[INPUT_SIZE / height, INPUT_SIZE / width]],
                         dtype="float32")

        # 匯出時已含 NMS，第一個輸出是 (N, 6)：cls, score, x1, y1, x2, y2。
        # 第二個是 box_num，這裡用不到（batch 固定 1）。
        raw = self._session.run(
            None, {"image": np.ascontiguousarray(blob),
                   "scale_factor": scale})[0]
        elapsed_ms = (time.monotonic_ns() - started) / 1_000_000.0

        if raw is None or len(raw) == 0:
            return (np.empty((0, 4), dtype=float), np.empty(0, dtype=float),
                    np.empty(0, dtype=int), elapsed_ms)

        cls = raw[:, 0].astype(int)
        score = raw[:, 1].astype(float)
        keep = score >= self._conf
        if self._classes is not None:
            keep &= np.isin(cls, list(self._classes))
        # NMS 沒填滿時會補 -1 的列，過濾掉
        keep &= cls >= 0
        return (raw[keep, 2:6].astype(float), score[keep], cls[keep],
                elapsed_ms)
