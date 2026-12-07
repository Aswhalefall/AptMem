import gc, json
from pathlib import Path
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open


def streaming_loader(
    model_cls, checkpoint_dir, subfolder, config, torch_dtype, extra=None
):
    from wan.image2video import _resolve_dit_dir, _dit_kwargs_from_config

    folder = Path(_resolve_dit_dir(checkpoint_dir, subfolder))
    index = json.loads(
        (folder / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )["weight_map"]
    with init_empty_weights():
        model = model_cls(**_dit_kwargs_from_config(config, extra))
    expected = model.state_dict()
    if set(expected) != set(index):
        raise RuntimeError(
            f"LOADER_KEYS missing={sorted(set(expected)-set(index))[:10]} unexpected={sorted(set(index)-set(expected))[:10]}"
        )
    for shard in sorted(set(index.values())):
        with safe_open(folder / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                value = f.get_tensor(key)
                if value.shape != expected[key].shape:
                    raise RuntimeError("LOADER_SHAPE " + key)
                set_module_tensor_to_device(
                    model, key, "cpu", value=value.to(torch_dtype), dtype=torch_dtype
                )
                del value
        gc.collect()
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Unloaded meta parameter")
    return model
