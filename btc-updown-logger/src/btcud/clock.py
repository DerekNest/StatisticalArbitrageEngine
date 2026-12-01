"""Minimal SNTP client (stdlib only) to record the local clock offset against NTP."""

from __future__ import annotations

import socket
import statistics
import struct
import time
from dataclasses import asdict, dataclass

NTP_EPOCH_OFFSET_S = 2_208_988_800  # seconds from 1900-01-01 to 1970-01-01


@dataclass(frozen=True)
class ClockSample:
    server: str
    offset_ns: int  # true time minus local time; positive means the local clock is behind
    rtt_ns: int


def ntp_timestamp_to_ns(raw: bytes) -> int:
    """Convert an 8-byte NTP 32.32 fixed-point timestamp to unix nanoseconds."""
    seconds: int
    fraction: int
    seconds, fraction = struct.unpack("!II", raw)
    return (seconds - NTP_EPOCH_OFFSET_S) * 1_000_000_000 + ((fraction * 1_000_000_000) >> 32)


def compute_offset(t0: int, t1: int, t2: int, t3: int) -> tuple[int, int]:
    """Classic NTP offset and round trip: t0/t3 are local send/receive, t1/t2 server receive/send.

    offset = ((t1 - t0) + (t2 - t3)) / 2 assumes symmetric network delay; the error is bounded
    by half the round trip, so the lowest-RTT sample is the most trustworthy.
    """
    offset = ((t1 - t0) + (t2 - t3)) // 2
    rtt = (t3 - t0) - (t2 - t1)
    return offset, rtt


def query_server(server: str, timeout: float = 2.0) -> ClockSample:
    packet = b"\x1b" + 47 * b"\0"  # LI=0, VN=3, mode=3 (client)
    addr = socket.getaddrinfo(server, 123, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        t0 = time.time_ns()
        sock.sendto(packet, addr)
        data, _ = sock.recvfrom(512)
        t3 = time.time_ns()
    t1 = ntp_timestamp_to_ns(data[32:40])
    t2 = ntp_timestamp_to_ns(data[40:48])
    offset, rtt = compute_offset(t0, t1, t2, t3)
    return ClockSample(server, offset, rtt)


def measure_clock(servers: tuple[str, ...], samples: int = 4) -> dict[str, object]:
    """Query each server a few times, keep each server's min-RTT sample, report the median.

    Blocking; call from an executor. Returns a JSON-ready dict (offset in milliseconds).
    """
    best: list[ClockSample] = []
    errors: dict[str, str] = {}
    for server in servers:
        got: list[ClockSample] = []
        for _ in range(samples):
            try:
                got.append(query_server(server))
            except OSError as exc:
                errors[server] = repr(exc)
                break
            time.sleep(0.2)
        if got:
            best.append(min(got, key=lambda s: s.rtt_ns))
    if not best:
        return {"ok": False, "errors": errors}
    offsets = [s.offset_ns for s in best]
    return {
        "ok": True,
        "offset_ms": statistics.median(offsets) / 1e6,
        "spread_ms": (max(offsets) - min(offsets)) / 1e6,
        "samples": [asdict(s) for s in best],
        "errors": errors,
    }
