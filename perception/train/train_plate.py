"""訓練車牌框偵測模型（單一類別 plate）。

兩個必須處理的問題：

1. **Roboflow 匯出的 data.yaml 路徑是錯的**。它寫 `train: ../train/images`，
   但 train/ 與 data.yaml 同層，從資料集根目錄解析會指向上一層而找不到。
   本腳本產生一份路徑修正過的副本再訓練，不改動原始資料集。

2. **CC BY 4.0 的署名義務延續到訓練出的權重**。每次訓練都會寫一份
   MODEL_CARD.md 記錄資料來源、授權與訓練參數 —— 散布權重時須一併附上。
   權重同時受 Ultralytics AGPL-3.0 約束（訓練用的是 ultralytics）。

本機是 CPU only，完整訓練（18816 張）在 CPU 上約 30–50 小時，不切實際。
用 --fraction 先在小樣本跑通流程驗證腳本，完整訓練請指定 --device 0 上 GPU。

用法：
    # 本機跑通流程（約 10–20 分鐘）
    python train_plate.py --fraction 0.01 --epochs 10 --device cpu

    # GPU 完整訓練
    python train_plate.py --epochs 100 --device 0
"""

import argparse
import logging
import os
import sys
from datetime import datetime, timezone

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("train-plate")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA = os.path.join(REPO_ROOT, "datasets", "tlprr_v7", "data.yaml")
DEFAULT_MODEL = os.path.join(REPO_ROOT, "weights", "yolo26n.pt")

# 資料集來源。寫進 MODEL_CARD 以滿足 CC BY 4.0 的署名義務。
DATASET_CREDIT = {
    "name": "taiwan-license-plate-recognition-research-tlprr",
    "version": "v7 (extreme-detection-v1)",
    "author": "JackResearch0",
    "license": "CC BY 4.0",
    "url": ("https://universe.roboflow.com/jackresearch0/"
            "taiwan-license-plate-recognition-research-tlprr"),
}


def fix_data_yaml(src_path, out_path):
    """產生路徑修正過的 data.yaml 副本，回傳其路徑。

    改用絕對路徑，避免 ultralytics 依 CWD 或 settings 猜測而找錯目錄。
    """
    with open(src_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    root = os.path.dirname(os.path.abspath(src_path))
    fixed = dict(cfg)
    fixed["path"] = root
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        candidate = os.path.join(root, folder, "images")
        if os.path.isdir(candidate):
            fixed[split] = candidate
        elif split in fixed:
            log.warning("找不到 %s，沿用原設定 %s", candidate, fixed[split])

    with open(out_path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(fixed, fp, allow_unicode=True, sort_keys=False)

    log.info("data.yaml 已修正：nc=%s names=%s", fixed.get("nc"), fixed.get("names"))
    for split in ("train", "val", "test"):
        p = fixed.get(split)
        if p and os.path.isdir(p):
            log.info("  %-5s %s（%d 張）", split, p, len(os.listdir(p)))
    return out_path


def write_model_card(out_dir, args, metrics, weights_path):
    """寫出模型卡。授權義務要求，不是選配。"""
    card = os.path.join(out_dir, "MODEL_CARD.md")
    m = metrics or {}
    with open(card, "w", encoding="utf-8") as fp:
        fp.write(f"""# 車牌框偵測模型

訓練時間：{datetime.now(timezone.utc).isoformat()}
權重檔案：`{os.path.basename(weights_path)}`

## 授權（散布權重時必須一併附上）

**訓練資料** — {DATASET_CREDIT['license']}，要求標示原作者：

- 資料集：{DATASET_CREDIT['name']} {DATASET_CREDIT['version']}
- 作者：{DATASET_CREDIT['author']}
- 來源：{DATASET_CREDIT['url']}

**訓練框架** — Ultralytics YOLO，**AGPL-3.0**。依 Ultralytics 的授權說明，
以其程式碼訓練出的權重同樣受 AGPL-3.0 約束。若要用於閉源產品需取得
Enterprise License。

## 訓練參數

| 參數 | 值 |
|---|---|
| 基礎模型 | {os.path.basename(args.model)} |
| epochs | {args.epochs} |
| imgsz | {args.imgsz} |
| batch | {args.batch} |
| device | {args.device} |
| 資料集比例 | {args.fraction} |
| patience | {args.patience} |

## 指標

| 指標 | 值 |
|---|---|
| mAP@50 | {m.get('metrics/mAP50(B)', 'n/a')} |
| mAP@50-95 | {m.get('metrics/mAP50-95(B)', 'n/a')} |
| precision | {m.get('metrics/precision(B)', 'n/a')} |
| recall | {m.get('metrics/recall(B)', 'n/a')} |

原資料集作者回報 mAP@50 99.05%。若本次訓練用了 `--fraction < 1.0`，
指標不具可比性 —— 那只是流程驗證，不是可用的模型。

## 已知限制

訓練資料為行車紀錄器與近距離拍攝、裁切成 416×416 的影像。固定監視器的
斜角遠距離場景與此有明顯 domain gap，實測需先偵測車輛、裁切後再送入本模型，
直接送全景畫面偵測率為零。
""")
    log.info("模型卡：%s", card)


def main():
    """修正資料集設定、訓練、輸出模型卡。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=416,
                        help="資料集已預處理成 416x416，預設與其一致")
    parser.add_argument("--batch", type=int, default=8,
                        help="CPU 訓練用小 batch 避免記憶體不足；GPU 可設 -1 自動")
    parser.add_argument("--device", default="cpu", help="cpu 或 GPU 編號如 0")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="使用資料集的比例，用於小樣本跑通流程")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2,
                        help="Windows 上 DataLoader workers 過多會搶 CPU")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        raise SystemExit(f"找不到資料集設定：{args.data}")
    if not os.path.isfile(args.model):
        raise SystemExit(f"找不到基礎模型：{args.model}")

    run_name = args.name or f"plate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    project = os.path.join(REPO_ROOT, "runs", "plate")
    os.makedirs(project, exist_ok=True)

    fixed_yaml = os.path.join(os.path.dirname(os.path.abspath(args.data)),
                              "data.fixed.yaml")
    fix_data_yaml(args.data, fixed_yaml)

    from ultralytics import YOLO

    log.info("載入基礎模型 %s", args.model)
    model = YOLO(args.model)

    if args.fraction < 1.0:
        log.warning("只使用 %.1f%% 資料 —— 這是流程驗證，產出的模型不可用於評估",
                    args.fraction * 100)
    if args.device == "cpu":
        log.warning("CPU 訓練：完整資料集約需 30–50 小時，正式訓練請用 GPU")

    results = model.train(
        data=fixed_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        patience=args.patience,
        workers=args.workers,
        project=project,
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    out_dir = os.path.join(project, run_name)
    best = os.path.join(out_dir, "weights", "best.pt")
    metrics = getattr(results, "results_dict", None) or {}

    write_model_card(out_dir, args, metrics, best)

    log.info("訓練完成，輸出目錄 %s", out_dir)
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)",
              "metrics/precision(B)", "metrics/recall(B)"):
        if k in metrics:
            log.info("  %-22s %.4f", k, metrics[k])
    sys.stdout.flush()


if __name__ == "__main__":
    main()
