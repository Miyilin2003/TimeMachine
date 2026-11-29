"""Prepare a portrait, its identity embedding, and an inpainting mask offline."""
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from .parsing import BiSeNet


class FaceEncoder:
    def __init__(self, model_root, det_size=640, det_thresh=0.1):
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        from insightface import model_zoo
        from insightface.utils import face_align

        folder = model_root / "external_models/insightface/models/antelopev2"
        detector = folder / "scrfd_10g_bnkps.onnx"
        recognizer = folder / "glintr100.onnx"
        for path in (detector, recognizer):
            if not path.is_file():
                raise FileNotFoundError(path)
        # Explicit ONNX paths avoid InsightFace's model download mechanism.
        self.detector = model_zoo.get_model(str(detector), providers=["CPUExecutionProvider"])
        self.recognizer = model_zoo.get_model(str(recognizer), providers=["CPUExecutionProvider"])
        self.detector.prepare(ctx_id=-1, input_size=(det_size, det_size), det_thresh=det_thresh)
        self.recognizer.prepare(ctx_id=-1)
        self.align = face_align.norm_crop

    def detect(self, image):
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        boxes, landmarks = self.detector.detect(bgr, max_num=0)
        if len(boxes) == 0:
            raise ValueError("No face detected. Use a closer portrait with a clearly visible face.")
        # If several faces are present, edit the largest one.
        index = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax()
        return bgr, boxes[index, :4], landmarks[index]

    def encode(self, bgr, landmarks):
        aligned = self.align(bgr, landmark=landmarks, image_size=self.recognizer.input_size[0])
        return self.recognizer.get_feat(aligned).reshape(1, 512).astype(np.float32)


def face_crop(image, box, padding):
    width, height = image.size
    x1, y1, x2, y2 = box
    size = int(min(max(x2 - x1, y2 - y1) + 2 * padding, width, height))
    left = max(0, min(int((x1 + x2 - size) / 2), width - size))
    top = max(0, min(int((y1 + y2 - size) / 2), height - size))
    return image.crop((left, top, left + size, top + size))


@torch.inference_mode()
def parsing_mask(image, args):
    network = BiSeNet(num_class=19)
    weights = args.model_root / "external_models/parsing_bisenet.pth"
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    network.eval().requires_grad_(False).to(args.device)
    tensor = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float()[None].to(args.device) / 255
    mean = torch.tensor([.485, .456, .406], device=args.device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=args.device)[None, :, None, None]
    labels = network((tensor - mean) / std)[0].argmax(dim=1)[0]
    protected = torch.zeros_like(labels, dtype=torch.bool)
    for label in args.background_labels:
        protected |= labels == label
    if args.protect_labels:
        extra = torch.zeros_like(protected)
        for label in args.protect_labels:
            extra |= labels == label
        radius = args.protect_dilation
        if radius:
            extra = F.max_pool2d(extra.float()[None, None], 2 * radius + 1, 1, radius)[0, 0].bool()
        protected |= extra
    border = args.mask_border
    if border:
        protected[:border] = True
        protected[-border:] = True
        protected[:, :border] = True
        protected[:, -border:] = True
    return Image.fromarray((~protected).cpu().numpy().astype("uint8") * 255)


def prepare(args):
    source = Image.open(args.input).convert("RGB")
    face = FaceEncoder(args.model_root)
    bgr, box, landmarks = face.detect(source)
    identity = face.encode(bgr, landmarks)
    image = source
    if args.crop_mode == "face":
        image = face_crop(image, box, args.padding)
    image = image.resize((512, 512), Image.Resampling.LANCZOS)

    if args.mask is not None:
        mask = Image.open(args.mask).convert("L").resize((512, 512), Image.Resampling.NEAREST)
    else:
        mask = parsing_mask(image, args)
    if args.mask_blur:
        mask = mask.filter(ImageFilter.GaussianBlur(args.mask_blur))
    return image, mask.convert("RGB"), torch.from_numpy(identity)
