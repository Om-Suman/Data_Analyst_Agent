"""Stream uploads to a local ClamAV sidecar before parsing any file."""
import os
import socket
import struct
import time


class ScannerUnavailable(Exception):
    pass


def scan_upload(content: bytes) -> None:
    # Never send private uploads to a remote scanning service. In Azure the
    # containers in a replica share localhost. Local development is opt-in.
    if os.getenv("REQUIRE_AZURE_AUTH") != "1" and os.getenv("SCAN_UPLOADS") != "1":
        return
    deadline = time.monotonic() + 60
    try:
        with socket.create_connection(("127.0.0.1", 3310), timeout=3) as client:
            client.sendall(b"zINSTREAM\0")
            data = memoryview(content)
            for offset in range(0, len(data), 65536):
                chunk = data[offset:offset + 65536]
                client.settimeout(max(0.001, deadline - time.monotonic()))
                client.sendall(struct.pack("!I", len(chunk)))
                client.sendall(chunk)
            client.sendall(b"\0" * 4)
            reply = bytearray()
            while len(reply) < 4096 and not reply.endswith(b"\0"):
                client.settimeout(max(0.001, deadline - time.monotonic()))
                part = client.recv(4096 - len(reply))
                if not part:
                    break
                reply.extend(part)
    except OSError:
        raise ScannerUnavailable from None
    if reply.endswith(b" FOUND\0"):
        raise ValueError("Malware detected. Upload rejected.")
    if reply != b"stream: OK\0":
        raise ScannerUnavailable
