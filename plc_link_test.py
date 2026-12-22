import time
from kvhostlink import KvHostLinkTcp, get_word_byte_bit, set_word_byte_bit


PLC_IP = "192.168.1.1"
PLC_PORT = 8501

# 先方指定
# PC -> PLC : W0
# PLC -> PC : W1
WRITE_WORD_NO = 0
READ_WORD_NO = 1


def format_word_bits(word_value: int) -> str:
    byte0 = [(word_value >> i) & 1 for i in range(8)]
    byte1 = [(word_value >> (8 + i)) & 1 for i in range(8)]
    return (
        f"value={word_value}\n"
        f"  byte0(bit0->7): {byte0}\n"
        f"  byte1(bit0->7): {byte1}"
    )


def read_w1(kv: KvHostLinkTcp):
    w1 = kv.read_word(READ_WORD_NO)
    print("[READ] W1")
    print(format_word_bits(w1))


def read_w0(kv: KvHostLinkTcp):
    w0 = kv.read_word(WRITE_WORD_NO)
    print("[READ] W0")
    print(format_word_bits(w0))


def write_w0_bit(kv: KvHostLinkTcp, byte_index: int, bit_index: int, bit_value: int):
    current = kv.read_word(WRITE_WORD_NO)
    updated = set_word_byte_bit(current, byte_index, bit_index, bit_value)
    res = kv.write_word(WRITE_WORD_NO, updated)

    print("[WRITE] W0")
    print(f"  before : {current}")
    print(f"  after  : {updated}")
    print(f"  response: {res}")


def monitor_w1_bit(kv: KvHostLinkTcp, byte_index: int, bit_index: int, interval_sec: float = 0.2):
    print(f"[MONITOR] W1 byte{byte_index} bit{bit_index} を監視します。Ctrl+Cで終了")
    prev = None
    try:
        while True:
            w1 = kv.read_word(READ_WORD_NO)
            bit_val = get_word_byte_bit(w1, byte_index, bit_index)
            if bit_val != prev:
                print(f"W1 byte{byte_index} bit{bit_index} = {bit_val}   (raw={w1})")
                prev = bit_val
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("監視終了")


def main():
    kv = KvHostLinkTcp(PLC_IP, port=PLC_PORT)

    try:
        print("PLC接続中...")
        kv.connect()
        print("接続OK")

        while True:
            print("\n=== PLC LINK TEST ===")
            print("1: W1 を読む")
            print("2: W0 を読む")
            print("3: W0 の任意1bitを 1 にする")
            print("4: W0 の任意bitを 0 にする")
            print("5: W1 の任意bitを監視する")
            print("0: 終了")
            cmd = input("選択: ").strip()

            if cmd == "1":
                print("11")
                read_w1(kv)

            elif cmd == "2":
                read_w0(kv)

            elif cmd == "3":
                byte_index = int(input("byte_index (0 or 1): ").strip())
                bit_index = int(input("bit_index (0-7): ").strip())
                write_w0_bit(kv, byte_index, bit_index, 1)

            elif cmd == "4":
                byte_index = int(input("byte_index (0 or 1): ").strip())
                bit_index = int(input("bit_index (0-7): ").strip())
                write_w0_bit(kv, byte_index, bit_index, 0)

            elif cmd == "5":
                byte_index = int(input("byte_index (0 or 1): ").strip())
                bit_index = int(input("bit_index (0-7): ").strip())
                monitor_w1_bit(kv, byte_index, bit_index)

            elif cmd == "0":
                break

            else:
                print("無効な入力です")

    except Exception as e:
        print(f"エラー: {e}")

    finally:
        kv.close()
        print("切断しました")


if __name__ == "__main__":
    main()