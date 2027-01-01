"""用標記資料微調 OCR，並把結果轉回 ONNX。

    python tools/ocr_finetune.py --dataset <資料集目錄> \
        --model <ocr-recognition.onnx> --charset <ppocr_keys_v1.txt> \
        --out <微調後的 onnx>

資料集包含 <正解車牌>_<序號>.jpg 和 manifest.csv。影像與權重不可提交。

三個會擋住重做的坑：

1. 依車牌切分訓練集與驗證集，避免同一車牌跨集合造成分數偏高。
2. **Paddle 匯出的 ONNX 把權重放在 Constant 節點**（`initializer` 是 0 個），
   而 onnx2torch 只認 initializer，要先摺疊。
3. **onnx2torch 在 Windows 上撞 NamedTemporaryFile 鎖定**（寫完不 close
   就再開），要自己先做 shape inference 再餵 ModelProto 進去。

需要 onnx2torch、onnx、torch、onnxscript（匯出用），CPU 就夠
（1.65M 參數，20 秒／epoch）。
"""

import argparse
import csv
import hashlib
import os
import random
import sys
import time

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alpr.base import PLATE_CHARSET, normalize_plate  # noqa: E402
from alpr.ocr import CtcDecoder, load_charset, preprocess_plate  # noqa: E402

HOLDOUT_PCT = 30
SEED = 20260820


def plate_split(plate):
    """依**車牌**雜湊切分：同一台車的所有照片必落同一邊，且重跑結果相同。"""
    digest = hashlib.sha256(plate.encode()).hexdigest()[:8]
    return "holdout" if int(digest, 16) % 100 < HOLDOUT_PCT else "train"


def fold_constants(src, dst):
    """把 Constant 節點搬進 initializer —— Paddle 匯出的模型 onnx2torch 讀不動。"""
    model = onnx.load(src)
    graph = model.graph
    keep, moved = [], 0
    for node in graph.node:
        value = next((a.t for a in node.attribute if a.name == "value"), None)
        if node.op_type == "Constant" and len(node.output) == 1 and value is not None:
            tensor = onnx.TensorProto()
            tensor.CopyFrom(value)
            tensor.name = node.output[0]
            graph.initializer.append(tensor)
            moved += 1
            continue
        keep.append(node)
    del graph.node[:]
    graph.node.extend(keep)
    onnx.save(model, dst)
    return moved


def build_model(inferred_path):
    """從 ONNX 建 PyTorch 模型。起點就是線上那份權重，不是別的預訓練模型。"""
    import onnx2torch.converter as converter
    import onnx2torch.utils.safe_shape_inference as ssi

    # 繞過 safe_shape_inference（見檔頭第 3 點）
    ssi.safe_shape_inference = (
        lambda m, **_: onnx.load(inferred_path) if isinstance(m, str) else m)
    converter.safe_shape_inference = ssi.safe_shape_inference
    from onnx2torch import convert

    return convert(onnx.load(inferred_path))


def load_dataset(dataset_dir, index_of):
    """讀 manifest，回傳 (train, holdout)，各為 [(張量, 目標索引, 正解)]。"""
    manifest = os.path.join(dataset_dir, "manifest.csv")
    train, holdout = [], []
    with open(manifest, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            # 正解要收斂到 OCR 字元空間（I→1、O→0）：舊式車牌牌面真的有
            # I/O，業務層匯出時忠實保留（跟牌面一致），
            # 但字元集只有 34 類、解碼永遠壓掉 I/O —— 不收斂的話 CTC 目標
            # 是一個永遠輸出不了的類，holdout 評分也把「必然的 1」算成錯。
            # alpr_bench 的 truth_from_name 同樣過 normalize_plate，兩邊一致。
            truth = normalize_plate((row["truth"] or "").upper())
            path = os.path.join(dataset_dir, row["exported_file"])
            if not truth or not os.path.exists(path):
                continue
            if any(ch not in index_of for ch in truth):
                continue
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            tensor = preprocess_plate(image)
            if tensor is None:
                continue
            item = (tensor[0], [index_of[ch] for ch in truth], truth)
            (holdout if plate_split(truth) == "holdout" else train).append(item)
    return train, holdout


def accuracy(model, decoder, data):
    """整牌正確率。用與線上相同的解碼器，避免量到一個部署不出來的數字。"""
    model.eval()
    hits = 0
    with torch.no_grad():
        for tensor, _target, truth in data:
            probs = model(torch.from_numpy(tensor[None]))[0].numpy()
            hits += decoder.decode(probs)[0] == truth
    return hits / max(len(data), 1)


def train_epoch(model, optimiser, ctc, data, batch_size):
    """跑一個 epoch，回傳平均 loss。"""
    model.train()
    random.shuffle(data)
    total, steps = 0.0, 0
    for start in range(0, len(data), batch_size):
        chunk = data[start:start + batch_size]
        inputs = torch.from_numpy(np.stack([c[0] for c in chunk]))
        targets = torch.tensor([i for c in chunk for i in c[1]], dtype=torch.long)
        target_lengths = torch.tensor([len(c[1]) for c in chunk], dtype=torch.long)
        outputs = model(inputs)
        # 模型輸出已過 softmax（ONNX 輸出節點是 softmax_11.tmp_0），
        # CTCLoss 要的是 log 機率，所以取 log 而不是再做一次 log_softmax
        log_probs = torch.log(outputs.clamp_min(1e-8)).permute(1, 0, 2)
        input_lengths = torch.full((len(chunk),), outputs.shape[1], dtype=torch.long)
        loss = ctc(log_probs, targets, input_lengths, target_lengths)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        total += loss.detach().item()
        steps += 1
    return total / max(steps, 1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="exportocr 的輸出目錄")
    parser.add_argument("--model", required=True, help="現行的 ocr-recognition.onnx")
    parser.add_argument("--charset", required=True, help="ppocr_keys_v1.txt")
    parser.add_argument("--out", required=True, help="微調後的 onnx 輸出路徑")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--work", default=None, help="中間檔目錄（預設放 --out 旁邊）")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    work = args.work or os.path.dirname(os.path.abspath(args.out))
    os.makedirs(work, exist_ok=True)
    folded = os.path.join(work, "_folded.onnx")
    inferred = os.path.join(work, "_folded_inferred.onnx")

    moved = fold_constants(args.model, folded)
    onnx.shape_inference.infer_shapes_path(folded, inferred)
    print(f"Constant -> initializer 搬了 {moved} 個")

    charset = load_charset(args.charset)
    index_of = {ch: i for i, ch in enumerate(charset)}
    decoder = CtcDecoder(charset, allowed=PLATE_CHARSET)

    train, holdout = load_dataset(args.dataset, index_of)
    train_plates = {t for _x, _i, t in train}
    holdout_plates = {t for _x, _i, t in holdout}
    overlap = train_plates & holdout_plates
    print(f"train {len(train)} 張／{len(train_plates)} 個車牌　"
          f"holdout {len(holdout)} 張／{len(holdout_plates)} 個車牌")
    if overlap:
        raise SystemExit(f"車牌重疊 {len(overlap)} 個 —— 切分有誤，分數會虛高")

    model = build_model(inferred)
    baseline = accuracy(model, decoder, holdout)
    print(f"微調前 holdout {baseline * 100:.1f}%")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, best_epoch = baseline, None, 0

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        loss = train_epoch(model, optimiser, ctc, train, args.batch)
        current = accuracy(model, decoder, holdout)
        mark = ""
        if current > best:
            best, best_epoch = current, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            mark = "  <- 最佳"
        print(f"epoch {epoch}  loss {loss:.4f}  holdout {current * 100:.1f}%  "
              f"{time.time() - started:.0f}s{mark}")

    if best_state is None:
        raise SystemExit(f"沒有任何 epoch 勝過微調前的 {baseline * 100:.1f}%，不輸出")

    model.load_state_dict(best_state)
    model.eval()
    torch.onnx.export(
        model, torch.randn(1, 3, 48, 144), args.out,
        input_names=["x"], output_names=["softmax_11.tmp_0"],
        dynamic_axes={"x": {0: "b", 3: "w"}, "softmax_11.tmp_0": {0: "b", 1: "t"}},
        opset_version=17, dynamo=False)

    # 轉回 ONNX 之後要重驗一次：trace 有可能把形狀寫死，而那不會有錯誤訊息
    import onnxruntime as ort
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    hits = 0
    for tensor, _target, truth in holdout:
        probs = np.asarray(session.run(None, {name: tensor[None]})[0])
        hits += decoder.decode(probs)[0] == truth
    onnx_accuracy = hits / max(len(holdout), 1)

    print(f"\n微調前 {baseline * 100:.1f}% -> 最佳 {best * 100:.1f}%（epoch {best_epoch}）")
    print(f"轉回 ONNX 後 {onnx_accuracy * 100:.1f}%　{args.out}")
    if abs(onnx_accuracy - best) > 0.005:
        print("**ONNX 與 torch 差距超過 0.5 個百分點，匯出可能有問題，不要部署**")


if __name__ == "__main__":
    main()
