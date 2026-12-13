import yaml
from ultralytics import YOLO
from ultralytics.nn import tasks

from src.attention import CBAM, CoordAttention
from src.prepare import list_dir

# lets the model YAML files refer to these modules by name
tasks.CBAM, tasks.CoordAttention = CBAM, CoordAttention


def load_pretrained(model, weights):
    """Copy pretrained layers in order, skipping the layers our model adds.

    Ultralytics matches layers by index, and the attention and P2 layers shift those.
    """
    source = [layer.state_dict() for layer in YOLO(weights).model.model]
    source = [state for state in source if state]
    copied = 0
    for layer in model.model.model:
        state = layer.state_dict()
        shapes = {k: v.shape for k, v in state.items()}
        if state and source and shapes == {k: v.shape for k, v in source[0].items()}:
            layer.load_state_dict(source.pop(0))
            copied += 1
    model.ckpt = {"model": model.model}   # otherwise train() builds a new model without these weights
    print(f"Copied {copied} pretrained layers from {weights}")


def main(cfg):
    lists = list_dir(cfg)
    data = lists / "data.yaml"
    data.write_text(yaml.safe_dump({
        "path": str(cfg.ROOT), "train": str(lists / "train.txt"), "val": str(lists / "val.txt"),
        "names": dict(enumerate(cfg.CLASSES)),
    }))
    model = YOLO(str(cfg.MODEL))
    if cfg.PRETRAINED:
        load_pretrained(model, cfg.PRETRAINED)
    model.train(
        data=str(data), project=str(cfg.RUNS), name=cfg.NAME, device=cfg.DEVICE,
        epochs=cfg.EPOCHS, patience=cfg.PATIENCE, imgsz=cfg.IMGSZ, batch=cfg.BATCH, workers=cfg.WORKERS,
        optimizer="SGD", lr0=0.01, cos_lr=True, save_period=10, plots=False, **cfg.AUGMENT,
    )
