import argparse
import torch
from audio_emotion_lite.models import SmallCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    label_to_idx = ckpt.get("label_to_idx", {})
    num_classes = len(label_to_idx) or 8
    model = SmallCNN(num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 1, 64, 64)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch", 2: "freq", 3: "time"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported ONNX to {args.out}")


if __name__ == "__main__":
    main()
