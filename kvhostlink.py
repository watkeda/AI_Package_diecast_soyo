import socket
from typing import List


class KvHostLinkTcp:
    def __init__(self, host: str, port: int = 8501, timeout_sec: float = 5.0):
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec
        self.sock = None

    def connect(self):
        if self.sock is not None:
            return

        
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout_sec)
        self.sock.connect((self.host, self.port))

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _send_receive(self, command: str) -> str:
        if self.sock is None:
            raise RuntimeError("Not connected. Call connect() first.")

        send_data = (command + "\r").encode("ascii")
        self.sock.sendall(send_data)

        recv_data = self.sock.recv(4096)
        if not recv_data:
            raise RuntimeError("No response from PLC")

        return recv_data.decode("ascii", errors="ignore").strip()

    def read_word(self, word_no: int) -> int:
        cmd = f"RD W{word_no}.U"
        res = self._send_receive(cmd)
        # print(f"read_word response = [{res}]")
        try:
            return self._parse_single_value_response(res)
        except ValueError:
            print(f"PLC読込異常: W{word_no} response=[{res}]")
            return None

    def read_words(self, start_word_no: int, count: int) -> List[int]:
        cmd = f"RDS W{start_word_no}.U {count}"
        res = self._send_receive(cmd)
        
        return self._parse_multi_value_response(res)

    def write_word(self, word_no: int, value: int) -> str:
        cmd = f"WR W{word_no}.U {value}"
        return self._send_receive(cmd)

    def write_words(self, start_word_no: int, values: List[int]) -> str:
        count = len(values)
        data_str = " ".join(str(v) for v in values)
        cmd = f"WRS W{start_word_no}.U {count} {data_str}"
        return self._send_receive(cmd)

    @staticmethod
    def _parse_single_value_response(response: str) -> int:
        return int(response)

    @staticmethod
    def _parse_multi_value_response(response: str) -> List[int]:
        return [int(x) for x in response.split()]


def get_word_byte_bit(word_value: int, byte_index: int, bit_index: int) -> int:
    if byte_index not in (0, 1):
        raise ValueError("byte_index must be 0 or 1")
    if not (0 <= bit_index <= 7):
        raise ValueError("bit_index must be 0..7")

    shift = byte_index * 8 + bit_index
    return (word_value >> shift) & 1


def set_word_byte_bit(word_value: int, byte_index: int, bit_index: int, bit_value: int) -> int:
    if byte_index not in (0, 1):
        raise ValueError("byte_index must be 0 or 1")
    if not (0 <= bit_index <= 7):
        raise ValueError("bit_index must be 0..7")
    if bit_value not in (0, 1):
        raise ValueError("bit_value must be 0 or 1")

    shift = byte_index * 8 + bit_index

    if bit_value == 1:
        word_value |= (1 << shift)
    else:
        word_value &= ~(1 << shift)

    return word_value