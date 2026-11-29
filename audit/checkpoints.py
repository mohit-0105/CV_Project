import json
import os
import struct
import sys


def load_checkpoint(model_id, revision, dtype, offline):
    from transformers import (
        AutoConfig, AutoModelForImageTextToText, GenerationConfig,
        BlipForQuestionAnswering, Idefics3ForConditionalGeneration, SmolVLMForConditionalGeneration,
    )

    options = dict(torch_dtype=dtype, attn_implementation="sdpa", local_files_only=offline, token=False)
    is_blip = model_id == "Salesforce/blip-vqa-base"
    if is_blip:
        options["attn_implementation"] = "eager"
    if sys.platform != "win32":
        cls = BlipForQuestionAnswering if is_blip else AutoModelForImageTextToText
        return cls.from_pretrained(
            model_id, revision=revision, trust_remote_code=False, **options
        )

    # The PyTorch-backed Safetensors mmap path can fault for these larger files on Windows.
    # Load the same tensors by offset and let Transformers handle key matching and tied weights.
    from huggingface_hub import hf_hub_download

    config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=offline, token=False)
    filename = hf_hub_download(model_id, "model.safetensors", revision=revision,
                               local_files_only=offline, token=False)
    weights = read_weights(filename, dtype)
    if is_blip:
        import torch
        # The release saved these positions as persistent buffers. Transformers 4.53
        # regenerates them on construction. Verify their values before omitting them.
        positions = torch.arange(config.text_config.max_position_embeddings).unsqueeze(0)
        for key in ("text_encoder.embeddings.position_ids", "text_decoder.bert.embeddings.position_ids"):
            if not torch.equal(weights.pop(key), positions):
                raise ValueError(f"Unexpected BLIP position buffer: {key}")
        weights["text_decoder.cls.predictions.decoder.bias"] = weights["text_decoder.cls.predictions.bias"]
    model_type = {"idefics3": Idefics3ForConditionalGeneration, "smolvlm": SmolVLMForConditionalGeneration,
                  "blip": BlipForQuestionAnswering}
    model, info = model_type[config.model_type].from_pretrained(
        None, config=config, state_dict=weights, output_loading_info=True, **options
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint did not load exactly: {info}")
    if not is_blip:
        model.generation_config = GenerationConfig.from_pretrained(
            model_id, revision=revision, local_files_only=offline, token=False
        )
    return model


def read_weights(filename, destination_dtype):
    import torch

    types = dict(BF16=torch.bfloat16, F16=torch.float16, F32=torch.float32,
                 I64=torch.int64, I32=torch.int32, BOOL=torch.bool)
    weights = {}
    with open(filename, "rb") as stream:
        header_len, = struct.unpack("<Q", stream.read(8))
        if not 0 < header_len <= 100_000_000:
            raise ValueError("Invalid Safetensors header length")
        header = json.loads(stream.read(header_len))
        start = stream.tell()
        length = os.fstat(stream.fileno()).st_size - start
        header.pop("__metadata__", None)
        for key, info in header.items():
            low, high = info["data_offsets"]
            if not 0 <= low < high <= length:
                raise ValueError(f"Invalid tensor offsets: {key}")
            data = bytearray(high - low)
            stream.seek(start + low)
            if stream.readinto(data) != len(data):
                raise ValueError(f"Incomplete tensor buffer: {key}")
            source = torch.frombuffer(data, dtype=types[info["dtype"]]).reshape(info["shape"])
            weights[key] = source.to(destination_dtype) if source.is_floating_point() else source
    return weights
