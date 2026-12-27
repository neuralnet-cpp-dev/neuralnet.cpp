"""Shared training tensor budget and single-sequence decode cache for text models."""

from functools import lru_cache
from pathlib import Path
import struct


def _field(header, start, key):
    """Read one KVRecord v2 directory without loading the corpus or vocabulary."""
    count, = struct.unpack_from("<I", header, start)
    offset = start + 4
    if not 1 < count <= 256 or header[offset + 4:offset + 17] != b"kvrec_version":
        return None
    offset += 30
    for _ in range(count - 1):
        size, = struct.unpack_from("<I", header, offset)
        if size > 256:
            return None
        offset += 4
        name = header[offset:offset + size]
        offset += size
        addr, = struct.unpack_from("<Q", header, offset + 1)
        if name == key:
            return addr + 8 if addr + 16 <= len(header) else None
        offset += 9
    return None


@lru_cache(maxsize=16)
def _vocab(path, modified, size):
    with path.open("rb") as stream:
        header = stream.read(65536)
    if header[:4] != b"NNDS":
        return None
    start = 8
    for key in (b"companion", b"vocab", b"vocab"):
        start = _field(header, start, key)
        if start is None:
            return None
    n, = struct.unpack_from("<Q", header, start)
    return n if 0 < n <= 2**24 else None


def dataset_vocab(filename):
    if not filename:
        return None
    try:
        path = Path(filename)
        if not path.is_file():
            return None
        stat = path.stat()
        return _vocab(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, struct.error):
        return None


def _number(value, fallback):
    text = str(value).strip()
    return int(text) if len(text) <= 12 and text.isdecimal() else fallback


def _layers(text, count, group):
    if not text:
        return [("share" if i % group else "own:0", (0, 0, 0)) for i in range(count)]
    layers = []
    for item in text.split(","):
        kind, _, suffix = item.partition("@")
        ctx = [_number(x, 0) for x in suffix.split(":")]
        layers.append((kind, tuple((ctx + [0, 0])[:3])))
    return layers


def _capacity(seq, context):
    window, prefix, stride = context
    if not window or window >= seq or stride == 1:
        return seq
    prefix = min(prefix, seq)
    anchors = ((seq - 1) // stride - (prefix - 1) // stride) if stride else 0
    return min(seq, window + prefix + anchors)


def _decode_bytes(layers, seq, dim, dk, compute):
    total = 0
    for i, (kind, context) in enumerate(layers):
        if kind == "share":
            continue
        capacity = _capacity(seq, context)
        if kind == "rla":
            w, p, s = context
            if not w or w >= seq or p >= seq or s == 1:
                total += 4 * dim * (dk + 1)
                continue
        else:
            for j in range(i + 1, len(layers)):
                if layers[j][0] != "share":
                    break
                if layers[j][1] != context:
                    capacity = seq
                    break
        # GQA expands K/V to query heads before writing the decode cache.
        total += 2 * dim * capacity * compute
    return total


def estimate(values):
    def num(key, default):
        return _number(values.get(key), default)

    d, h, f = num("d_model", 128), num("num_heads", 4), num("d_ff", 512)
    seq, n = num("seq_len", 256), num("num_layers", 4)
    batch, accum = num("batch_size", 32), num("accum_steps", 1)
    if not all((d, h, f, seq, n, batch, accum)) or d % h or batch % accum or n > 4096:
        return None
    layers = _layers(str(values.get("arch_layout") or ""), n, max(1, num("cla_group", 1)))
    if len(layers) != n:
        return None
    vocab = dataset_vocab(values.get("text_file"))
    v = vocab or 32768
    preset = str(values.get("precision_preset", "f32"))
    manual = values.get("precision_manual", False)
    ternary = "t1_58" in (str(values.get("precision_param")) if manual else preset)
    half = "f16" in preset or ternary
    def width(slot):
        if manual:
            return 2 if values.get("precision_" + slot) == "f16" else 4
        return 2 if half and slot in ("param", "compute") else 4

    param = 4 if ternary else width("param")
    compute, stable = width("compute"), width("stable")
    optimizer = str(values.get("optimizer", "adam")).lower()
    state = {"sgd": 0, "sgd_momentum": width("optimizer"), "muon": width("optimizer"),
             "adamwquant": 4, "adamwint8": 2}.get(optimizer, 2 * width("optimizer"))
    dk = d // h
    norm = d if "rms" in str(values.get("norm_type", "")).lower() else 2 * d
    hidden = f * (2 if str(values.get("activation", "")).lower() in ("swiglu", "relu2", "relu2glu") else 1)
    tokens = seq * (batch // accum)
    checkpoint = num("checkpoint_every", 0)
    offload = bool(values.get("activation_offload_var", values.get("activation_offload", False)))
    params = 2 * d * v + v + norm
    if values.get("positional_encoding", "learned") == "learned":
        params += d * seq
    projected = d * v
    retained = workspace = 0
    for i, (kind, ctx) in enumerate(layers):
        kv_heads = _number(kind.partition(":")[2], 0) or h
        kv = 0 if kind == "share" else dk * kv_heads
        projected += 2*d*d + 2*d*kv + d*(hidden + f)
        params += (d + 1)*(2*d + 2*kv + hidden) + (f + 1)*d + 2*norm
        # Inputs, normalized residuals, Q/K/V, attention output and FFN activations.
        saved = tokens * compute * (9*d + 2*kv + hidden + f)
        scratch = tokens * compute * (6*d + hidden + f)
        capacity = _capacity(seq, ctx)
        window, prefix, stride = ctx
        restricted = 0 < window < seq and prefix < seq and stride != 1
        if kind == "rla":
            saved += tokens * (2*d*compute + 2*h*4)
            if not restricted:
                scratch += 4 * tokens * d * (2*dk + 12)
        if (kind == "rla" and restricted) or (seq >= 64 and capacity <= seq // 2):
            tile = min(32, seq)
            width = min(seq, capacity + tile - 1)
            scratch += 4 * (tokens * 8*d + (batch // accum) * (6*h*tile*width + 4*d*width))
        if checkpoint and i % checkpoint == 0:
            retained += tokens * d * compute
            scratch += saved
        elif offload:
            scratch += saved
        else:
            retained += saved
        workspace = max(workspace, scratch)
    weights = params * param + (projected * 2 if ternary else 0)
    gradients = params * param
    opt = params * state
    logits = tokens * v * stable
    peak = weights + gradients + opt + retained + max(workspace, logits + tokens*d*compute)
    return dict(params=params, vocab=v, assumed=vocab is None, weights=weights, gradients=gradients,
                optimizer=opt, retained=retained, logits=logits, workspace=workspace, peak=peak,
                cache=_decode_bytes(layers, seq, d, dk, compute))


def memory_lines(values):
    budget = estimate(values)
    if not budget:
        return ["请检查层数、头数和批大小"]
    def size(key):
        mib = budget[key] / 2**20
        return f"{mib/1024:.2f} GiB" if mib >= 1024 else f"{mib:.1f} MiB" if mib >= 1 else f"{mib*1024:.1f} KiB"
    origin = "假设" if budget["assumed"] else "数据集"
    return [f"词表 {budget['vocab']:,}（{origin}） · 参数 {budget['params']/1e6:.2f} M",
            f"训练张量峰值约 {size('peak')}",
            f"权重 {size('weights')} · 梯度 {size('gradients')}",
            f"优化器 {size('optimizer')} · 激活 {size('retained')}",
            f"输出 {size('logits')} · 工作区 {size('workspace')}",
            f"单序列解码缓存 {size('cache')}",
            "未计驱动、JIT 和显存池预留"]
