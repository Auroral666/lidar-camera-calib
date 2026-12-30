"""Read paired sensor streams in uncompressed ROS1 bags from the EM4 rig."""
from dataclasses import dataclass
from pathlib import Path
import struct

import cv2
import numpy as np

CAMERA = "/dfk38ux540/image_raw"
LIDAR = "/rslidar_points"
LARK2 = "/lightic_points"
POINT_STEP = {LIDAR: 16, LARK2: 48}
SCAN_SHAPE = (1200, 520)


@dataclass(frozen=True)
class Frame:
    number: int
    sequence: int
    stamp_ns: int
    offset: int
    size: int


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated ROS record")
    return data


def uint(stream):
    return struct.unpack("<I", read_exact(stream, 4))[0]


def string(stream):
    size = uint(stream)
    if size > 65536:
        raise ValueError("Invalid ROS name length")
    return read_exact(stream, size).decode()


def record(stream):
    size = uint(stream)
    if not 0 < size <= 1024 * 1024:
        raise ValueError("Invalid bag header size")
    header = read_exact(stream, size)
    fields = {}
    pos = 0
    while pos < size:
        length = struct.unpack_from("<I", header, pos)[0]
        pos += 4
        key, value = header[pos:pos + length].split(b"=", 1)
        fields[key] = value
        pos += length
    if pos != size:
        raise ValueError("Invalid bag field length")
    return fields, uint(stream)


def number(header, key):
    return int.from_bytes(header[key], "little")


def read_frame(stream, topic, frame_number, end, image_size):
    sequence, seconds, ns = struct.unpack("<III", read_exact(stream, 12))
    string(stream)  # frame_id
    height, width = uint(stream), uint(stream)
    if topic == CAMERA:
        encoding = string(stream)
        endian, stride = struct.unpack("<BI", read_exact(stream, 5))
        if (width, height) != tuple(image_size) or encoding != "bayer_rggb8" or stride != width:
            raise ValueError("Expected tightly packed bayer_rggb8 matching K_ROI")
        expected = width * height
    else:
        fields = {}
        for _ in range(uint(stream)):
            name = string(stream)
            fields[name] = struct.unpack("<IBI", read_exact(stream, 9))
        endian, step, stride = struct.unpack("<BII", read_exact(stream, 9))
        layout = {name: (4 * i, 7, 1) for i, name in enumerate(("x", "y", "z", "intensity"))}
        if topic == LARK2:
            # Only XYZ is required. LightIC stores a uint16 intensity at byte 32.
            layout.pop("intensity")
        if (any(fields.get(key) != value for key, value in layout.items())
                or step != POINT_STEP[topic] or stride != step * width):
            raise ValueError(f"Unexpected PointCloud2 layout on {topic}")
        expected = step * width * height
    size = uint(stream)
    if endian or size != expected or stream.tell() + size > end:
        raise ValueError("Sensor payload layout mismatch")
    return Frame(frame_number, sequence, seconds * 10**9 + ns, stream.tell(), size)


def index_bag(path: Path, image_size, *, secondary=CAMERA):
    if secondary not in (CAMERA, LARK2):
        raise ValueError(f"Unsupported secondary sensor: {secondary}")
    frames = {secondary: [], LIDAR: []}
    with path.open("rb") as stream:
        if stream.readline(32) != b"#ROSBAG V2.0\n":
            raise ValueError("Expected ROS1 bag version 2.0")
        header, _ = record(stream)
        stream.seek(number(header, b"index_pos"))
        connections = {}
        for _ in range(number(header, b"conn_count")):
            connection, size = record(stream)
            connections[number(connection, b"conn")] = connection[b"topic"].decode()
            stream.seek(size, 1)
        positions = []
        for _ in range(number(header, b"chunk_count")):
            chunk, size = record(stream)
            positions.append(number(chunk, b"chunk_pos"))
            stream.seek(size, 1)
        for position in positions:
            stream.seek(position)
            chunk, size = record(stream)
            if chunk[b"compression"] != b"none":
                raise ValueError("This reader supports uncompressed ROS1 chunks only")
            end = stream.tell() + size
            while stream.tell() < end:
                message, size = record(stream)
                next_pos = stream.tell() + size
                if next_pos > end:
                    raise ValueError("Message extends past chunk")
                if message[b"op"] == b"\x02":
                    topic = connections[number(message, b"conn")]
                    if topic in frames:
                        sequence = frames[topic]
                        sequence.append(read_frame(stream, topic, len(sequence) + 1, next_pos, image_size))
                stream.seek(next_pos)
    if not all(frames.values()):
        raise ValueError(f"Required bag topics: {LIDAR}, {secondary}")
    return frames


def match(frames, limit_ms=10, *, secondary=CAMERA):
    """Pair each EM4 scan with its nearest message, resolving duplicate matches."""
    closest = {}
    for lidar in frames[LIDAR]:
        other = min(frames[secondary], key=lambda item: abs(item.stamp_ns - lidar.stamp_ns))
        delta = abs(other.stamp_ns - lidar.stamp_ns)
        if delta <= limit_ms * 1e6 and (other not in closest or delta < closest[other][0]):
            closest[other] = (delta, lidar)
    return sorted(((lidar, other) for other, (_, lidar) in closest.items()),
                  key=lambda pair: pair[0].stamp_ns)


def read_pair(stream, pair, image_size):
    lidar, image = pair
    stream.seek(lidar.offset)
    values = np.frombuffer(read_exact(stream, lidar.size), dtype="<f4")
    scan = values.reshape(*SCAN_SHAPE, 4).transpose(1, 0, 2)[::-1]
    # This driver stores columns from left to right and samples bottom to top.
    sample = scan[:, 100::200]
    angles = np.degrees(np.arctan2(sample[..., 1], sample[..., 0]))
    if not np.allclose(np.nanmedian(angles, axis=0), np.arange(49.9, -60, -20), atol=0.08):
        raise ValueError("Unexpected EM4 scan direction or azimuth grid")
    stream.seek(image.offset)
    raw = np.frombuffer(read_exact(stream, image.size), np.uint8).reshape(image_size[::-1])
    color = cv2.cvtColor(raw, cv2.COLOR_BayerRGGB2BGR)
    return scan, cv2.resize(color, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
