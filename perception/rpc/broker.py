"""事件分發：把感知結果廣播給所有 gRPC 訂閱者。

核心要求：**一個慢速訂閱者不能拖垮感知流程**。

如果直接把事件塞進阻塞式佇列，一個卡住的客戶端（網路不良、程式當掉但
連線未斷）就會讓 publish 阻塞，進而拖慢整條偵測管線 —— 一個客戶端的問題
擴散成全線停擺。因此每個訂閱者有自己的有界佇列，滿了就丟棄**最舊**的事件
並計數。

丟舊不丟新：軌跡與警報是「當下狀態」，最新的一筆最有價值；保留過期資料
而丟棄最新狀態，會讓警衛看到落後的位置。
"""

import logging
import queue
import threading

log = logging.getLogger(__name__)

# 每個訂閱者的佇列上限。目前唯一的主題是讀牌事件（一台車最多 8 筆），
# 128 足以吸收數秒的網路抖動，又不至於在客戶端卡死時累積過多過期資料。
DEFAULT_MAX_QUEUE = 128

# 用來喚醒等待中的訂閱者，代表「串流結束」
_SENTINEL = object()


class Subscription:
    """單一訂閱者。可當 context manager 與 iterator 使用。"""

    def __init__(self, broker, topic, max_queue):
        self._broker = broker
        self._topic = topic
        self._queue = queue.Queue(maxsize=max_queue)
        self._closed = False
        self.dropped = 0

    def offer(self, item):
        """由 broker 呼叫。佇列滿時丟棄最舊的，絕不阻塞。"""
        try:
            self._queue.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()      # 丟掉最舊的一筆
            self.dropped += 1
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def close(self):
        """結束訂閱並喚醒等待中的迭代。可重複呼叫。

        sentinel **必須**進得了佇列：滿了就丟最舊的重試。先前滿佇列時
        sentinel 被安靜丟棄，迭代端排空積壓後永久卡在 get() ——
        客戶端斷線由 gRPC 的 add_callback 觸發 close，而慢到斷線的
        客戶端正是佇列滿的那種，每次發生漏掉一個同步 worker，
        重複發生可耗盡 32 個（外部審查 #14）。
        _remove 已先執行，之後的 publish 不會再投遞，只剩在途的
        offer 可能競爭，迴圈必然在有限步內成功。
        """
        if self._closed:
            return
        self._closed = True
        self._broker._remove(self._topic, self)
        while True:
            try:
                self._queue.put_nowait(_SENTINEL)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()      # 丟最舊的，讓 sentinel 進去
                except queue.Empty:
                    pass

    @property
    def pending(self):
        """尚未取走的事件數。"""
        return self._queue.qsize()

    def __iter__(self):
        return self

    def __next__(self):
        # get 帶 timeout 而不是永久阻塞：sentinel 有極小機率被在途的
        # offer() 的「丟最舊」擠掉（close 的 _remove 與 publish 的快照
        # 之間的競爭），逾時後檢查 _closed 是最後一道保險 ——
        # 沒有它，那個 race 會讓 gRPC worker 永久卡在這裡。
        while True:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                if self._closed:
                    raise StopIteration
                continue
            if item is _SENTINEL:
                raise StopIteration
            return item

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


class EventBroker:
    """依 topic 廣播事件給訂閱者。"""

    def __init__(self, max_queue=DEFAULT_MAX_QUEUE):
        self._max_queue = max_queue
        self._topics = {}
        self._lock = threading.Lock()

    def subscribe(self, topic):
        """建立訂閱。用完務必 close()，否則 broker 會持續對死掉的訂閱者投遞。"""
        sub = Subscription(self, topic, self._max_queue)
        with self._lock:
            self._topics.setdefault(topic, []).append(sub)
        log.debug("新訂閱 %s（目前 %d 個）", topic, self.subscriber_count(topic))
        return sub

    def publish(self, topic, item):
        """廣播事件。回傳收到的訂閱者數。永不阻塞。"""
        with self._lock:
            subs = list(self._topics.get(topic, []))
        for sub in subs:
            sub.offer(item)
        return len(subs)

    def subscriber_count(self, topic=None):
        """訂閱者數量。不給 topic 則回傳全部。"""
        with self._lock:
            if topic is not None:
                return len(self._topics.get(topic, []))
            return sum(len(v) for v in self._topics.values())

    def close_all(self):
        """關閉所有訂閱，用於服務停止時。"""
        with self._lock:
            subs = [s for v in self._topics.values() for s in v]
        for sub in subs:
            sub.close()

    def _remove(self, topic, sub):
        with self._lock:
            holders = self._topics.get(topic)
            if holders and sub in holders:
                holders.remove(sub)
                if not holders:
                    del self._topics[topic]
