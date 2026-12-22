
from eeip import EEIPClient, RealTimeFormat, ConnectionType


class EthernetIPClient:
    def __init__(
        self,
        plc_ip: str,
        rpi_us: int,
        o_t_instance_id: int,
        o_t_length: int,
        t_o_instance_id: int,
        t_o_length: int,
    ):
        self.plc_ip = plc_ip
        self.rpi_us = rpi_us

        self.o_t_instance_id = o_t_instance_id
        self.o_t_length = o_t_length

        self.t_o_instance_id = t_o_instance_id
        self.t_o_length = t_o_length

        self.client = EEIPClient()
        self.session_opened = False
        self.forward_opened = False

    def connect(self):
        self.client.register_session(self.plc_ip)
        self.session_opened = True

        # PC -> PLC
        self.client.o_t_instance_id = self.o_t_instance_id
        self.client.o_t_length = self.o_t_length
        self.client.o_t_requested_packet_rate = self.rpi_us
        self.client.o_t_realtime_format = RealTimeFormat.HEADER32BIT
        self.client.o_t_connection_type = ConnectionType.POINT_TO_POINT
        self.client.o_t_variable_length = False
        self.client.o_t_owner_redundant = False

        # PLC -> PC
        self.client.t_o_instance_id = self.t_o_instance_id
        self.client.t_o_length = self.t_o_length
        self.client.t_o_requested_packet_rate = self.rpi_us
        self.client.t_o_realtime_format = RealTimeFormat.MODELESS
        self.client.t_o_connection_type = ConnectionType.MULTICAST
        self.client.t_o_variable_length = False
        self.client.t_o_owner_redundant = False

        self.client.forward_open()
        self.forward_opened = True

    def close(self):
        if self.forward_opened:
            try:
                self.client.forward_close()
            except Exception:
                pass
            self.forward_opened = False

        if self.session_opened:
            try:
                self.client.unregister_session()
            except Exception:
                pass
            self.session_opened = False

    def read_input_bytes(self) -> bytes:
        """PLC -> PC の最新受信データ"""
        return bytes(self.client.t_o_iodata)

    def write_output_bytes(self, data: bytes):
        """PC -> PLC の送信データを書き込む"""
        if len(data) != self.o_t_length:
            raise ValueError(
                f"output length mismatch: expected {self.o_t_length}, got {len(data)}"
            )

        for i, b in enumerate(data):
            self.client.o_t_iodata[i] = b