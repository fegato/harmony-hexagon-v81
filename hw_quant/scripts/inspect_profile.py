# SPDX-License-Identifier: Apache-2.0
import struct, sys

p = r"<STRATA_ROOT>/models\Qwen4-35B-A3B\expert-profile-40x256.bin"
with open(p, "rb") as f:
    data = f.read()
print(f"expert-profile-40x256.bin: {len(data)} bytes")
print("First 64 bytes hex:", data[:64].hex())
print("First 8 u32:", struct.unpack("<8I", data[:32]))
print("First 4 u64:", struct.unpack("<4Q", data[:32]))
# 40 * 256 = 10240. 81944 - 81920 = 24 bytes header!
hdr = struct.unpack("<6I", data[:24])
print("Header 6x u32:", hdr, "magic ascii:", data[:8])
body_u64 = struct.unpack("<10240Q", data[24:])
body_f64 = struct.unpack("<10240d", data[24:])
body_u32_pairs = struct.unpack("<20480I", data[24:])
print("body first 8 u64:", body_u64[:8])
print("body first 8 f64:", body_f64[:8])
print("body first 16 u32:", body_u32_pairs[:16])
print("body u64 min/max/unique:", min(body_u64), max(body_u64), len(set(body_u64)))
body_f32_pairs = struct.unpack("<20480f", data[24:])
print("body first 12 (u32,f32):", [(body_u32_pairs[i], round(body_f32_pairs[i+1], 6)) for i in range(0, 24, 2)])
print("layer 0 u16? first 16:", struct.unpack("<16H", data[24:56]))
print("body last 8 u32:", body_u32_pairs[-8:])
