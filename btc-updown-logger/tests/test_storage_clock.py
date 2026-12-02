import gzip
import json
from pathlib import Path

from btcud.clock import compute_offset, ntp_timestamp_to_ns
from btcud.storage import NS_PER_DAY, JsonlStore, day_string, iter_stream, list_days

DAY0 = 20_000 * NS_PER_DAY  # an arbitrary UTC midnight


def test_rotation_and_compression(tmp_path: Path) -> None:
    store = JsonlStore(tmp_path)
    store.write_obj("px", DAY0 + 5, {"rx": DAY0 + 5, "a": 1})
    store.write_obj("px", DAY0 + NS_PER_DAY + 5, {"rx": DAY0 + NS_PER_DAY + 5, "a": 2})
    store.close()
    assert len(list_days(tmp_path, "px")) == 2
    done = store.compress_finished_days(20_001)
    assert [p.name.endswith(".jsonl.gz") for p in done] == [True]
    with gzip.open(done[0], "rt") as fh:
        assert json.loads(fh.readline())["a"] == 1
    assert [r["a"] for r in iter_stream(tmp_path, "px")] == [1, 2]


def test_partial_last_line_does_not_corrupt_next_record(tmp_path: Path) -> None:
    folder = tmp_path / "px"
    folder.mkdir()
    ts = 19_999 * NS_PER_DAY
    day = day_string(19_999)
    (folder / f"{day}.jsonl").write_text('{"a": 1}\n{"a": 2')  # killed mid-write
    store = JsonlStore(tmp_path)
    store.write("px", ts, '{"a": 3}')
    store.close()
    assert [r["a"] for r in iter_stream(tmp_path, "px")] == [1, 3]


def test_ntp_offset_math() -> None:
    # Server clock is 100 ms ahead of local, with a symmetric 20 ms one-way delay.
    t0 = 1_000_000_000_000
    t1 = t0 + 20_000_000 + 100_000_000
    t2 = t1 + 1_000_000
    t3 = t0 + 41_000_000
    offset, rtt = compute_offset(t0, t1, t2, t3)
    assert offset == 100_000_000
    assert rtt == 40_000_000


def test_ntp_timestamp_conversion() -> None:
    # 1970-01-01T00:00:00.5Z in NTP format: 2208988800 s plus half a second.
    raw = (2_208_988_800).to_bytes(4, "big") + (1 << 31).to_bytes(4, "big")
    assert ntp_timestamp_to_ns(raw) == 500_000_000
