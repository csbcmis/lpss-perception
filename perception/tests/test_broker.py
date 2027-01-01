"""事件分發。

最關鍵的一條：**慢速訂閱者不能拖垮感知流程**。若 publish 會阻塞，
一個卡住的客戶端就能讓整條偵測管線停擺 —— 一個客戶端的問題擴散成全線故障。
"""

import threading

from rpc.broker import EventBroker


class TestPublishSubscribe:
    def test_subscriber_receives(self):
        b = EventBroker()
        with b.subscribe("tracks") as sub:
            b.publish("tracks", "A")
            assert next(sub) == "A"

    def test_multiple_subscribers_all_receive(self):
        b = EventBroker()
        with b.subscribe("tracks") as a, b.subscribe("tracks") as c:
            assert b.publish("tracks", "X") == 2
            assert next(a) == "X"
            assert next(c) == "X"

    def test_topics_are_isolated(self):
        b = EventBroker()
        with b.subscribe("tracks") as t, b.subscribe("plates") as p:
            b.publish("plates", "P")
            assert next(p) == "P"
            assert t.pending == 0

    def test_publish_with_no_subscribers(self):
        assert EventBroker().publish("tracks", "X") == 0

    def test_order_preserved(self):
        b = EventBroker()
        with b.subscribe("tracks") as sub:
            for i in range(5):
                b.publish("tracks", i)
            assert [next(sub) for _ in range(5)] == [0, 1, 2, 3, 4]


class TestSlowSubscriber:
    """有界佇列的行為 —— 這是整個設計的重點。"""

    def test_publish_never_blocks_when_queue_full(self):
        """佇列塞滿後 publish 仍須立即返回。

        用執行緒加逾時驗證：若 publish 會阻塞，這個測試會卡住而非失敗，
        因此必須明確判定「有沒有在時限內完成」。
        """
        b = EventBroker(max_queue=3)
        done = threading.Event()

        with b.subscribe("tracks"):
            def flood():
                for i in range(100):
                    b.publish("tracks", i)
                done.set()

            t = threading.Thread(target=flood, daemon=True)
            t.start()
            assert done.wait(timeout=5.0), "publish 阻塞了 —— 慢訂閱者會拖垮管線"

    def test_oldest_dropped_not_newest(self):
        """丟舊不丟新：軌跡是「當下狀態」，最新一筆最有價值。
        保留過期資料而丟掉最新位置，會讓警衛看到落後的畫面。
        """
        b = EventBroker(max_queue=3)
        with b.subscribe("tracks") as sub:
            for i in range(6):
                b.publish("tracks", i)
            got = [next(sub) for _ in range(3)]
        assert got == [3, 4, 5]

    def test_dropped_count_reported(self):
        """丟棄要可觀測，否則資料默默消失無從察覺。"""
        b = EventBroker(max_queue=2)
        with b.subscribe("tracks") as sub:
            for i in range(10):
                b.publish("tracks", i)
            assert sub.dropped == 8

    def test_slow_subscriber_does_not_affect_others(self):
        """一個訂閱者塞滿，不該影響其他訂閱者收到的內容。"""
        b = EventBroker(max_queue=2)
        with b.subscribe("tracks") as slow, b.subscribe("tracks") as fast:
            b.publish("tracks", 1)
            assert next(fast) == 1        # fast 立即取走
            for i in range(2, 6):
                b.publish("tracks", i)
                next(fast)
            assert slow.dropped > 0
            assert fast.dropped == 0


class TestLifecycle:
    def test_close_removes_subscriber(self):
        b = EventBroker()
        sub = b.subscribe("tracks")
        assert b.subscriber_count("tracks") == 1
        sub.close()
        assert b.subscriber_count("tracks") == 0

    def test_close_is_idempotent(self):
        b = EventBroker()
        sub = b.subscribe("tracks")
        sub.close()
        sub.close()
        assert b.subscriber_count() == 0

    def test_iteration_stops_after_close(self):
        b = EventBroker()
        sub = b.subscribe("tracks")
        b.publish("tracks", "A")
        sub.close()
        assert list(sub) == ["A"]

    def test_close_wakes_blocked_iterator(self):
        """迭代器阻塞在空佇列時，close() 必須喚醒它 ——
        否則 gRPC 的 handler 執行緒會永遠卡住，連線關不掉。
        """
        b = EventBroker()
        sub = b.subscribe("tracks")
        finished = threading.Event()

        def consume():
            for _ in sub:
                pass
            finished.set()

        threading.Thread(target=consume, daemon=True).start()
        threading.Event().wait(0.1)
        sub.close()
        assert finished.wait(timeout=5.0), "close() 未能喚醒阻塞中的迭代"

    def test_close_with_full_queue_terminates_iterator(self):
        """**佇列滿時** close，迭代仍必須在時限內結束（外部審查 #14）。

        上一條測的是空佇列；滿佇列時 sentinel 曾被 put_nowait 的
        queue.Full 安靜丟棄 —— 迭代端排空積壓後永久卡在 get()。
        客戶端斷線由 gRPC add_callback 觸發 close，而慢到斷線的客戶端
        正是佇列滿的那種：每次發生漏掉一個同步 worker，重複發生
        可耗盡全部 32 個。
        """
        b = EventBroker(max_queue=4)
        sub = b.subscribe("tracks")
        for i in range(4):
            b.publish("tracks", i)   # 填滿佇列
        finished = threading.Event()

        def consume():
            for _ in sub:
                pass
            finished.set()

        threading.Thread(target=consume, daemon=True).start()
        sub.close()
        assert finished.wait(timeout=5.0), "滿佇列 close 後迭代未終止 —— sentinel 丟失"

    def test_context_manager_closes(self):
        b = EventBroker()
        with b.subscribe("tracks"):
            pass
        assert b.subscriber_count() == 0

    def test_close_all(self):
        b = EventBroker()
        b.subscribe("tracks")
        b.subscribe("plates")
        b.close_all()
        assert b.subscriber_count() == 0

    def test_publish_after_close_reaches_nobody(self):
        b = EventBroker()
        sub = b.subscribe("tracks")
        sub.close()
        assert b.publish("tracks", "X") == 0
