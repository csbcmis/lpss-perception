"""單機處理流程：偵測 → 閘門 → 車牌 → 過濾 → OCR → 投票 → 地面座標。

worker 刻意不直接依賴 ultralytics —— 偵測器以函式注入。這讓整條決策鏈
可以用假偵測器完整驗證，不必載入模型也不必連攝影機。真正需要實跑的
只有模型本身的準確率，那是另一回事。

這裡要釘住的是「什麼情況下不該往下走」：閘門擋下就不該花錢做車牌偵測，
幾何過濾沒過就不該送進 OCR。這些短路條件錯了不會有錯誤訊息，
只會安靜地浪費算力或產生垃圾結果。
"""

import numpy as np
import pytest

from edge.worker import CameraWorker, DEPART_GRACE_MS, VehicleObservation

FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)

def vehicle(track_id=1, box=(800, 400, 1000, 700), cls=2, conf=0.9):
    """通過閘門的車輛：高 300 px，佔 1080 的 27.8%，落在 9%~45% 之間。"""
    return {"track_id": track_id, "box": box, "class_id": cls, "confidence": conf}


def plate(box=(60, 220, 152, 262), conf=0.9):
    """車輛裁切內的合理車牌：長寬比 2.19、位於下半部。"""
    return {"box": box, "confidence": conf}


class FakeOcr:
    """可編排的字元辨識。texts 用完後一律回空字串。"""

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def read_text(self, image):
        self.calls += 1
        if not self.texts:
            return "", 0.0
        item = self.texts.pop(0)
        return item if isinstance(item, tuple) else (item, 0.9)


def build(vehicles=None, plates=None, ocr_texts=None):
    """組一個 worker。vehicles/plates 為每次呼叫的回傳序列。"""
    v_seq = list(vehicles or [])
    p_seq = list(plates or [])
    calls = {"vehicle": 0, "plate": 0}

    def detect_vehicles(frame):
        calls["vehicle"] += 1
        return v_seq.pop(0) if v_seq else []

    def detect_plates(crop):
        calls["plate"] += 1
        return p_seq.pop(0) if p_seq else []

    ocr = FakeOcr(ocr_texts or [])
    worker = CameraWorker(
        camera_id="A1",
        detect_vehicles=detect_vehicles,
        detect_plates=detect_plates,
        ocr=ocr,
    )
    return worker, ocr, calls


class TestVehicleStage:
    """車輛偵測與閘門。"""

    def test_no_vehicle_gives_no_observation(self):
        worker, _, _ = build(vehicles=[[]])
        assert worker.process(FRAME, timestamp_ms=1000) == []

    def test_vehicle_produces_observation(self):
        worker, _, _ = build(vehicles=[[vehicle()]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert len(obs) == 1
        assert isinstance(obs[0], VehicleObservation)
        assert obs[0].camera_id == "A1"
        assert obs[0].local_track_id == 1

    def test_gated_out_vehicle_skips_plate_detection(self):
        """閘門擋下就不該花錢做車牌偵測 —— 那是整條鏈最貴的一步。"""
        tiny = vehicle(box=(800, 400, 830, 450))       # 高 50 px，低於下限
        worker, ocr, calls = build(vehicles=[[tiny]], plates=[[plate()]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert calls["plate"] == 0
        assert ocr.calls == 0
        assert obs[0].gated is True
        assert obs[0].plate == ""

    def test_oversized_vehicle_gated_out(self):
        """過近的車輛應由尺寸門檻排除。"""
        huge = vehicle(box=(600, 100, 1200, 900))      # 高 800 px
        worker, _, calls = build(vehicles=[[huge]], plates=[[plate()]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].gated is True
        assert calls["plate"] == 0

    def test_multiple_vehicles(self):
        worker, _, _ = build(vehicles=[[vehicle(1), vehicle(2, box=(200, 300, 380, 600))]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert {o.local_track_id for o in obs} == {1, 2}


class TestPlateStage:
    """車牌偵測與幾何過濾。"""

    def test_plate_detected_and_recognised(self):
        worker, ocr, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                               ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate == "ABC1234"
        assert ocr.calls == 1

    def test_implausible_plate_not_sent_to_ocr(self):
        """直排文字及面積過大的候選框不應送入 OCR。"""
        upright = plate(box=(60, 200, 133, 304))       # 長寬比 0.70
        worker, ocr, _ = build(vehicles=[[vehicle()]], plates=[[upright]],
                               ocr_texts=["WRONG"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert ocr.calls == 0
        assert obs[0].plate == ""

    def test_no_plate_found(self):
        worker, ocr, _ = build(vehicles=[[vehicle()]], plates=[[]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate == ""
        assert ocr.calls == 0

    def test_char_height_reported(self):
        """字元高度是判斷「讀不到牌」是畫質還是引擎問題的依據。"""
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].char_height_px == pytest.approx((262 - 220) * 0.6)

    def test_best_plate_chosen_when_multiple(self):
        """多個候選時取信心值最高者。"""
        worker, ocr, _ = build(
            vehicles=[[vehicle()]],
            plates=[[plate(conf=0.5), plate(box=(70, 230, 158, 270), conf=0.95)]],
            ocr_texts=["ABC-1234"])
        worker.process(FRAME, timestamp_ms=1000)
        assert ocr.calls == 1      # 只對最佳候選做 OCR，不浪費


class TestVoting:
    """多幀投票。單幀 OCR 會跳動，投票後才穩定。"""

    def test_result_stabilises_across_frames(self):
        worker, _, _ = build(
            vehicles=[[vehicle()], [vehicle()], [vehicle()]],
            plates=[[plate()], [plate()], [plate()]],
            ocr_texts=["ABC-1234", "A8C-1234", "ABC-1234"])
        for i in range(3):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)
        assert obs[0].plate == "ABC1234"
        assert obs[0].sample_count == 3

    def test_frame_plate_separate_from_voted(self):
        """單幀原始輸出與投票結果必須分開回報。

        單幀會逐幀跳動、不是系統採用的答案；監看時需要同時看到兩者，
        才知道投票修掉了什麼、以及送出去的到底是哪一筆。
        """
        worker, _, _ = build(
            vehicles=[[vehicle()]] * 3, plates=[[plate()]] * 3,
            ocr_texts=["ABC-1234", "ABC-1234", "A8C-1234"])
        for i in range(3):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)
        assert obs[0].frame_plate == "A8C1234"      # 這一幀讀錯了
        assert obs[0].plate == "ABC1234"            # 投票後修正
        assert obs[0].frame_confidence > 0

    def test_raw_text_preserved(self):
        """OCR 原始輸出要原樣保留 —— 事後分析誤判來源時，只看正規化後的
        結果無法分辨是 OCR 讀錯字還是正規化規則有問題。"""
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["abc-1o34"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].frame_raw_text == "abc-1o34"
        assert obs[0].plate == "ABC1034"        # 正規化：大寫、去分隔、O→0

    def test_format_ok_reflects_taiwan_format(self):
        """format_ok 必須真的驗格式，不能只判斷「有值」。"""
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].format_ok is True

    def test_format_ok_false_for_unknown_format(self):
        """不符格式仍要回報結果，只是標 format_ok=False —— 格式表永遠可能
        不全（外交、軍用、新制），硬過濾會把真車牌丟掉。"""
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["AB12CD"])      # 通得過可用性、不合格式
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate == "AB12CD"
        assert obs[0].format_ok is False

    def test_plate_crop_kept_for_evidence(self):
        """警衛要核對，必須留下車牌裁切圖。

        存 copy 不存 view —— view 會讓整張 1080p 畫面無法回收，
        而觀測會在融合佇列裡停留到下一輪。
        """
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        crop = obs[0].plate_crop
        assert crop is not None
        assert crop.shape[:2] == (262 - 220, 152 - 60)
        assert crop.base is None                # 是 copy，不是 view

    def test_送出的裁切圖與字元高度來自同一幀(self):
        """**這是整個讀牌鏈最容易安靜壞掉的一條不變式。**

        字元高度與裁切圖必須來自同一幀，才能依圖片核對品質指標。

        錯了不會有任何錯誤訊息，只會讓數字與證據講不同的故事。
        """
        small = plate(box=(60, 235, 106, 256))      # 高 21 -> 字元 12.6
        large = plate(box=(60, 220, 152, 262))      # 高 42 -> 字元 25.2
        worker, _, _ = build(vehicles=[[vehicle()]] * 3,
                             plates=[[small], [large], [small]],
                             ocr_texts=["ABC-1234"] * 3)
        for i in range(3):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)

        o = obs[0]
        # 最後一幀是小的，但送出去的必須是最清楚那一幀 —— 圖與數字都是
        assert o.char_height_px == pytest.approx(42 * 0.6)
        assert o.plate_crop.shape[0] == 42, "裁切圖不是最佳幀（舊 bug 會是 21）"

    def test_這一幀沒偵測到牌但投票有結果時仍附得上圖(self):
        """投票結果會照樣發布，先前那些筆送出去是空圖 —— 候選顯示「無照片」，
        而標記者對無照片的反應就是按「看不清」，污染統計。"""
        worker, _, _ = build(vehicles=[[vehicle()]] * 2,
                             plates=[[plate()], []],      # 第二幀沒偵測到車牌
                             ocr_texts=["ABC-1234"])
        for i in range(2):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)

        assert obs[0].plate == "ABC1234"
        assert obs[0].plate_crop is not None, "有投票結果就必須附得上圖"
        assert obs[0].plate_crop.shape[0] == 42

    def test_沒進投票的幀不替閘門背書(self):
        """OCR 讀不出字的那一幀不進投票，它的字元高度就不該灌進判定值。

        閘門問的是「投票採用的那些幀夠不夠清楚」；讓一個沒有貢獻任何票的
        大幀去撐過門檻，等於用看得到卻讀不出來的畫面替讀值背書。
        """
        big = plate(box=(50, 210, 170, 265))        # 高 55，但這一幀 OCR 空手
        worker, _, _ = build(vehicles=[[vehicle()]] * 2,
                             plates=[[plate()], [big]],
                             ocr_texts=["ABC-1234", ""])
        for i in range(2):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)

        assert obs[0].char_height_px == pytest.approx(42 * 0.6)

    def test_車牌貼到裁切邊界的幀不投票(self):
        """截斷閘門：常見的截斷型態是切掉第一個字元，
        截剩的字串常剛好符合另一種合法格式（?AB1234 -> AB1234 像舊制
        AA9999），格式檢查攔不到，一致率反而很高。貼邊的幀不送 OCR、
        不投票，但框與裁切圖照常保留供顯示。
        """
        edge = plate(box=(0, 220, 92, 262))     # px1=0 貼左緣，長寬比 2.19
        worker, ocr, _ = build(vehicles=[[vehicle()]], plates=[[edge]],
                               ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)

        o = obs[0]
        assert o.plate == "", "貼邊的幀不該產生投票結果"
        assert ocr.calls == 0, "貼邊的幀不該花 OCR"
        assert o.plate_box is not None, "框照常保留供顯示"
        assert o.plate_crop is not None, "裁切圖照常保留供顯示"
        assert worker.stats["truncated"] == 1

    def test_沒貼邊的幀照常投票(self):
        """對照組：與截斷測試同一個車輛框，車牌離邊界有距離就照常走完整條鏈。"""
        worker, ocr, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                               ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate == "ABC1234"
        assert ocr.calls == 1
        assert worker.stats["truncated"] == 0

    def test_車輛裁切與車牌裁切來自同一筆樣本(self):
        """ReID 資料收集的同源不變式：vehicle_crop 必須與 plate_crop、
        char_height_px 取自投票的同一筆 best。分開取的話，車牌標籤
        與車輛圖對不上，收集到的訓練資料整批是錯的 —— 而且錯了
        不會有任何錯誤訊息。
        """
        small = plate(box=(60, 235, 106, 256))      # 高 21 -> 字元 12.6
        large = plate(box=(60, 220, 152, 262))      # 高 42 -> 字元 25.2
        # 兩幀的車輛框刻意不同大小，取錯幀時裁切尺寸會露餡
        worker, _, _ = build(
            vehicles=[[vehicle(box=(800, 400, 1000, 700))],
                      [vehicle(box=(800, 400, 960, 640))]],
            plates=[[large], [small]],
            ocr_texts=["ABC-1234"] * 2)
        for i in range(2):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)

        o = obs[0]
        assert o.char_height_px == pytest.approx(42 * 0.6)
        assert o.vehicle_crop is not None
        # 第一幀車輛框高 300、pad 5% 上下各 15 -> 裁切高 330
        assert o.vehicle_crop.shape[0] == 330, "車輛裁切不是最佳幀那一幀"
        assert o.vehicle_crop.base is None      # copy 不是 view

    def test_佐證幀與框來自同一筆最佳樣本(self):
        """佐證圖的同源不變式延伸：全景幀、車輛框、車牌框也要跟著 best 走。

        先前全景取「發布當下」那一幀 —— 警衛看到清單小圖（最佳幀，車近）
        與大圖（當下幀，車已走遠）是同一台車的不同時刻，對不上。
        兩幀用不同像素值，取錯幀時內容會露餡。
        """
        frame_a = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame_b = np.full((1080, 1920, 3), 7, dtype=np.uint8)
        small = plate(box=(60, 235, 106, 256))      # 高 21 -> 字元 12.6
        large = plate(box=(60, 220, 152, 262))      # 高 42 -> 字元 25.2
        worker, _, _ = build(
            vehicles=[[vehicle(box=(800, 400, 1000, 700))],
                      [vehicle(box=(790, 390, 990, 690))]],
            plates=[[large], [small]],
            ocr_texts=["ABC-1234"] * 2)
        worker.process(frame_a, timestamp_ms=1000)      # 最佳幀（字元大）
        obs = worker.process(frame_b, timestamp_ms=1100)

        o = obs[0]
        assert o.evidence_frame is not None
        assert o.evidence_frame[0, 0, 0] == 0, "佐證幀不是最佳樣本那一幀"
        assert o.evidence_timestamp_ms == 1000
        assert o.evidence_vehicle_box == (800, 400, 1000, 700)
        # 車牌框是最佳幀的原始影像座標（裁切原點 785, 385 加回去）
        assert o.evidence_plate_box == (785 + 60, 385 + 220,
                                        785 + 152, 385 + 262)
        # box 仍是當下幀的（監看疊圖用），不可被 evidence 蓋掉
        assert o.box == (790, 390, 990, 690)

    def test_plate_box_is_in_frame_coordinates(self):
        """車牌框要換算回**原始影像**座標，不是車輛裁切內的座標。

        業務層拿它在全景圖上框出牌面。漏加裁切原點的話框會全部擠到畫面
        左上角 —— 座標仍然是合法的整數，程式不會出錯、log 一行都不會多，
        只有人看到那張佐證圖才會發現框在天上。這條就是為了擋那個。
        """
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["ABC-1234"])
        obs = worker.process(FRAME, timestamp_ms=1000)

        # 車輛 (800,400,1000,700)、pad=int(300*0.05)=15 -> 原點 (785,385)
        # 車牌裁切內 (60,220,152,262) -> 原始影像 (845,605,937,647)
        assert obs[0].plate_box == (845, 605, 937, 647)

        # 真正要守的性質：牌面必須落在車身之內
        px1, py1, px2, py2 = obs[0].plate_box
        vx1, vy1, vx2, vy2 = obs[0].box
        assert vx1 <= px1 < px2 <= vx2
        assert vy1 <= py1 < py2 <= vy2

    def test_plate_box_none_when_no_plate(self):
        """沒偵測到車牌就是 None，不是 (0,0,0,0)。

        「沒有牌面座標」與「牌面在左上角」是兩件事，混在一起會讓業務層
        在畫面角落畫出一個沒有意義的框。轉成 0 是 proto 那一層的事。
        """
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate_box is None

    def test_no_plate_crop_when_gated(self):
        tiny = vehicle(box=(800, 400, 830, 450))
        worker, _, _ = build(vehicles=[[tiny]], plates=[[plate()]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate_crop is None

    def test_frame_plate_empty_when_no_ocr(self):
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]])
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].frame_plate == ""

    def test_agreement_reported(self):
        worker, _, _ = build(
            vehicles=[[vehicle()]] * 3,
            plates=[[plate()]] * 3,
            ocr_texts=["ABC-1234", "ABC-1234", "ABC-1284"])
        for i in range(3):
            obs = worker.process(FRAME, timestamp_ms=1000 + i * 100)
        assert obs[0].agreement == pytest.approx(2 / 3)

    def test_departed_vehicle_is_released_after_grace(self):
        """車輛離場超過寬限期要釋放累積樣本，長時間執行不可無限成長。"""
        worker, _, _ = build(vehicles=[[vehicle()], [], []],
                             plates=[[plate()]], ocr_texts=["ABC-1234"])
        worker.process(FRAME, timestamp_ms=1000)
        assert worker.active_track_count == 1
        worker.process(FRAME, timestamp_ms=1100)
        # 寬限期內不丟 —— 這一幀沒看到不等於離場
        assert worker.active_track_count == 1
        worker.process(FRAME, timestamp_ms=1000 + DEPART_GRACE_MS + 200)
        assert worker.active_track_count == 0

    def test_grace_covers_tracker_max_age_at_lowest_fps(self):
        """寬限必須大於 tracker 壽命的最壞情況（外部審查複查 P1）。

        boxmot max_age=30 幀在最低實際幀率（約 7.6 fps）下約 3.9 秒
        仍可能用同一 ID 接回；寬限比它短時，3~3.9 秒的漏檢會先清票再接回，
        票數歸零的原 bug 重演。3900ms 的漏檢後票必須還在。
        """
        assert DEPART_GRACE_MS > 3900, (
            "DEPART_GRACE_MS 必須大於 max_age(30 幀) ÷ 最低實際幀率(7.6 fps)"
            " ≈ 3900ms，否則 tracker 接回時票已被清掉")
        worker, _, _ = build(
            vehicles=[[vehicle()], [], [vehicle()]],
            plates=[[plate()], [plate()]],
            ocr_texts=["ABC-1234", "ABC-1234"])
        worker.process(FRAME, timestamp_ms=1000)
        worker.process(FRAME, timestamp_ms=1000 + 3500)   # 3.5 秒沒看到
        obs = worker.process(FRAME, timestamp_ms=1000 + 3900)  # 同 ID 接回
        assert obs[0].sample_count == 2   # 第一幀的票還在

    def test_single_missed_frame_keeps_votes(self):
        """單幀漏檢不可丟投票（外部審查 #4）——

        boxmot 的 max_age 會讓同一 ID 在漏檢後接回；立刻丟棄會讓票數
        反覆從 1 重新累積，永遠到不了業務層的最低樣本門檻。
        """
        worker, _, _ = build(
            vehicles=[[vehicle()], [], [vehicle()]],
            plates=[[plate()], [plate()]],
            ocr_texts=["ABC-1234", "ABC-1234"])
        worker.process(FRAME, timestamp_ms=1000)
        worker.process(FRAME, timestamp_ms=1100)   # 漏檢一幀
        obs = worker.process(FRAME, timestamp_ms=1200)
        assert obs[0].sample_count == 2   # 第一幀的票還在


class TestRobustness:
    """單一環節失敗不該讓 worker 掉線。"""

    def test_plate_detector_exception_does_not_propagate(self):
        def boom(crop):
            raise RuntimeError("模型爆炸")

        worker, _, _ = build(vehicles=[[vehicle()]])
        worker._detect_plates = boom
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert len(obs) == 1
        assert obs[0].plate == ""

    def test_ocr_exception_does_not_propagate(self):
        class BoomOcr:
            def read_text(self, image):
                raise RuntimeError("OCR 爆炸")

        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]])
        worker._ocr = BoomOcr()
        obs = worker.process(FRAME, timestamp_ms=1000)
        assert obs[0].plate == ""

    def test_vehicle_detector_exception_returns_empty(self):
        def boom(frame):
            raise RuntimeError("偵測爆炸")

        worker, _, _ = build()
        worker._detect_vehicles = boom
        assert worker.process(FRAME, timestamp_ms=1000) == []

    def test_stats_tracked(self):
        worker, _, _ = build(vehicles=[[vehicle()]], plates=[[plate()]],
                             ocr_texts=["ABC-1234"])
        worker.process(FRAME, timestamp_ms=1000)
        s = worker.stats
        assert s["frames"] == 1
        assert s["vehicles"] == 1
        assert s["plates"] == 1
        assert s["ocr_reads"] == 1
