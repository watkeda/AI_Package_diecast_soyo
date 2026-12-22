import threading
import queue
import time
from kvhostlink import KvHostLinkTcp, set_word_byte_bit


class PlcCommWorker:
    def __init__(self, host: str, port: int = 8501, reconnect_wait: float = 1.0):
        self.host = host
        self.port = port
        self.reconnect_wait = reconnect_wait

        self.kv = None
        self.req_q = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return

        self.stop_event.clear()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.req_q.put(None)

        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _connect(self):
        if self.kv is not None:
            try:
                self.kv.close()
            except Exception:
                pass

        self.kv = KvHostLinkTcp(self.host, self.port)
        self.kv.connect()

    def _safe_reconnect(self):
        while not self.stop_event.is_set():
            try:
                print("PLC再接続中...")
                self._connect()
                print("PLC再接続OK")
                return
            except Exception as e:
                print(f"PLC再接続失敗: {e}")
                time.sleep(self.reconnect_wait)

    def _worker(self):
        self._safe_reconnect()

        try:
            while not self.stop_event.is_set():
                item = self.req_q.get()
                if item is None:
                    continue

                cmd = item["cmd"]
                res_q = item["res_q"]

                try:
                    if cmd == "read_word":
                        word_no = item["word_no"]
                        value = self.kv.read_word(word_no)
                        res_q.put(("ok", value))

                    elif cmd == "write_word":
                        word_no = item["word_no"]
                        value = item["value"]
                        resp = self.kv.write_word(word_no, value)
                        res_q.put(("ok", resp))

                    elif cmd == "write_word_bit":
                        word_no = item["word_no"]
                        byte_index = item["byte_index"]
                        bit_index = item["bit_index"]
                        bit_value = item["bit_value"]

                        current = self.kv.read_word(word_no)
                        updated = set_word_byte_bit(
                            current, byte_index, bit_index, bit_value
                        )
                        resp = self.kv.write_word(word_no, updated)
                        res_q.put(("ok", {
                            "before": current,
                            "after": updated,
                            "response": resp
                        }))

                    else:
                        res_q.put(("err", f"unknown cmd: {cmd}"))

                except Exception as e:
                    print(f"PLC通信異常: {e}")
                    self._safe_reconnect()
                    res_q.put(("err", e))

        finally:
            if self.kv is not None:
                self.kv.close()

    def _request(self, payload: dict, timeout: float = 2.0):
        res_q = queue.Queue()
        payload["res_q"] = res_q
        self.req_q.put(payload)

        status, data = res_q.get(timeout=timeout)
        if status == "ok":
            return data
        raise data

    def read_word(self, word_no: int, timeout: float = 2.0):
        return self._request(
            {"cmd": "read_word", "word_no": word_no},
            timeout=timeout,
        )

    def write_word(self, word_no: int, value: int, timeout: float = 2.0):
        # self.write_count += 1
        # print(self.write_count)
        
        return self._request(
            {"cmd": "write_word", "word_no": word_no, "value": value},
            timeout=timeout,
        )

    def write_word_bit(
        self,
        word_no: int,
        byte_index: int,
        bit_index: int,
        bit_value: int,
        timeout: float = 2.0,
    ):
        return self._request(
            {
                "cmd": "write_word_bit",
                "word_no": word_no,
                "byte_index": byte_index,
                "bit_index": bit_index,
                "bit_value": bit_value,
            },
            timeout=timeout,
        )