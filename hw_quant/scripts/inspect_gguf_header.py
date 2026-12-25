# SPDX-License-Identifier: Apache-2.0
import struct, sys, os

GGUF_TYPES = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

# (block_size, type_size_bytes)
GGML_BLOCK_INFO = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
    20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
    29: (256, 56), 30: (1, 2),
}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def skip_val(f, t):
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_TYPES:
            sz = struct.calcsize("<" + GGUF_TYPES[et])
            f.seek(sz * cnt, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        f.seek(struct.calcsize("<" + GGUF_TYPES[t]), 1)

def read_val(f, t):
    if t == 8:
        return read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if cnt > 64:
            if et in GGUF_TYPES:
                f.seek(struct.calcsize("<" + GGUF_TYPES[et]) * cnt, 1)
            else:
                for _ in range(cnt):
                    skip_val(f, et)
            return f"<array[{cnt}] of type {et}>"
        return [read_val(f, et) for _ in range(cnt)]
    fmt = "<" + GGUF_TYPES[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

def inspect(path):
    print(f"=== GGUF: {path} ({os.path.getsize(path)/1e9:.3f} GB) ===")
    with open(path, "rb") as f:
        magic = f.read(4)
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"magic={magic} ver={ver} n_tensors={n_tensors} n_kv={n_kv}")
        kv = {}
        for _ in range(n_kv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k.startswith("tokenizer.ggml.") and any(x in k for x in ["tokens", "scores", "merges", "token_type"]):
                skip_val(f, t)
            else:
                kv[k] = read_val(f, t)
        for k, v in kv.items():
            if not k.startswith("tokenizer.chat_template"):
                print(f"  KV {k} = {v}")
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, gt, off))
        align = kv.get("general.alignment", 32)
        pos = f.tell()
        data_off = ((pos + align - 1) // align) * align
        print(f"header_end={pos} align={align} data_off={data_off}")

        # Show sample layers + global tensors
        by_type = {}
        total_params = 0
        for name, dims, gt, off in tensors:
            ne = 1
            for d in dims:
                ne *= d
            total_params += ne
            tn = GGML_TYPE_NAMES.get(gt, f"T{gt}")
            by_type[tn] = by_type.get(tn, 0) + ne
            if (not name.startswith("blk.")) or name.startswith("blk.0.") or name.startswith("blk.1.") or name.startswith("blk.3.") or name.startswith("blk.39.") or name.startswith("blk.40."):
                bs, ts = GGML_BLOCK_INFO.get(gt, (1, 1))
                nbytes = (ne // bs) * ts
                print(f"  {name:42s} dims={list(dims)!s:22s} type={tn:8s} MB={nbytes/1e6:8.3f}")
        print(f"Total tensors={len(tensors)}, total_params={total_params/1e9:.4f} B")
        print("Params by type:", {k: f"{v/1e9:.3f}B" for k, v in sorted(by_type.items(), key=lambda x: -x[1])})

if __name__ == "__main__":
    inspect(sys.argv[1])
