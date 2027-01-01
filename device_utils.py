"""Device selection + DirectML compatibility shims for the RX 7900 XT.

torch-directml (PyTorch on DirectX 12) enables PyTorch on AMD GPUs under
Windows.  It pins torch==2.4.1, which requires transformers<5.  Install:

    pip install torch-directml
    pip install "transformers>=4.45,<5" protobuf

On this machine DirectML exposes two adapters:
    device 0 -> "AMD Radeon(TM) Graphics"   (integrated)
    device 1 -> "AMD Radeon RX 7900 XT"     (discrete, what we want)

get_device("auto") picks the discrete Radeon when torch-directml is present,
otherwise CPU.  Some ops (notably masked_fill / torch.where on 4-D float masks
in T5's causal-mask builder) raise "value cannot be converted to type uint8_t
without overflow" on DirectML; patch_transformers_for_dml() replaces that mask
builder with an arithmetic equivalent that DirectML supports.
"""
import torch


def dml_device_index():
    """Index of the discrete Radeon in DirectML's adapter list, or None."""
    try:
        import torch_directml
    except Exception:  # noqa: BLE001 - package not installed
        return None
    try:
        n = torch_directml.device_count()
    except Exception:  # noqa: BLE001
        return None
    for i in range(n):
        try:
            name = str(torch_directml.device_name(i)).lower()
        except Exception:  # noqa: BLE001
            continue
        if "rx" in name or "7900" in name:
            return i
    return 0 if n else None


def get_device(prefer="auto"):
    """Return a torch device: 'auto' -> DirectML discrete GPU if available, else CPU.

    prefer: "auto" | "dml" | "cpu"
    """
    if prefer in ("auto", "dml"):
        idx = dml_device_index()
        if idx is not None:
            import torch_directml
            return torch_directml.device(idx)
    return torch.device("cpu")


def device_label(dev):
    """Human-readable description of a torch device."""
    try:
        import torch_directml
        if getattr(dev, "type", "") == "privateuseone":
            return f"DirectML:{dev.index} ({torch_directml.device_name(dev.index)})"
    except Exception:  # noqa: BLE001
        pass
    return str(dev)


def patch_transformers_for_dml():
    """Make T5's causal-mask builder DirectML-safe (arithmetic masking).

    transformers 4.57 T5Attention._prepare_4d_causal_attention_mask_with_cache_position
    calls masked_fill(padding_mask, min_dtype) on a 4-D float tensor, which
    DirectML rejects.  This replacement computes the identical mask with
    multiply/add, which works on DirectML and CPU alike.
    """
    try:
        from transformers.models.t5 import modeling_t5
    except Exception:  # noqa: BLE001 - transformers not installed / refactored
        return False
    # In transformers 4.57 the causal-mask builder lives on T5Stack (the
    # encoder/decoder stack), not on T5Attention.
    cls = getattr(modeling_t5, "T5Stack", None) or getattr(modeling_t5, "T5Attention", None)
    if cls is None:
        return False
    if getattr(cls, "_dml_mask_patch", False):
        return True

    @staticmethod
    def _prepare_4d(attention_mask, sequence_length, target_length, dtype,
                    cache_position, batch_size, **kwargs):
        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask
        min_dtype = torch.finfo(dtype).min
        dev = cache_position.device
        base = torch.full((sequence_length, target_length), fill_value=min_dtype,
                          dtype=dtype, device=dev)
        if sequence_length != 1:
            base = torch.triu(base, diagonal=1)
        base = base * (torch.arange(target_length, device=dev) > cache_position.reshape(-1, 1))
        causal_mask = base[None, None, :, :].expand(batch_size, 1, -1, -1).clone()
        if attention_mask is not None:
            mask_length = attention_mask.shape[-1]
            keep = attention_mask[:, None, None, :mask_length].to(device=causal_mask.device)
            keep_f = keep.to(dtype)
            sl = causal_mask[:, :, :, :mask_length]
            # where keep == 0 (padding) -> min_dtype ; where keep == 1 -> causal value
            causal_mask[:, :, :, :mask_length] = sl * keep_f + min_dtype * (1.0 - keep_f)
        return causal_mask

    cls._prepare_4d_causal_attention_mask_with_cache_position = _prepare_4d
    cls._dml_mask_patch = True
    return True
