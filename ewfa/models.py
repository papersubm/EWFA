"""COCO-initialized detector backends with stride-8 feature access."""

from copy import deepcopy

import torch
from torch import nn
from torchvision.ops import box_convert


class RTDETR(nn.Module):
    def __init__(self, classes, size, initialization, model_config):
        super().__init__()
        from transformers import RTDetrConfig, RTDetrForObjectDetection

        if model_config is not None:
            config = RTDetrConfig.from_dict(model_config)
        elif initialization:
            config = RTDetrConfig.from_pretrained(initialization)
        else:
            config = RTDetrConfig()
        config.num_labels = len(classes)
        config.id2label = dict(enumerate(classes))
        config.label2id = {name: index for index, name in enumerate(classes)}
        config.anchor_image_size = None
        config.eval_size = None
        config.disable_custom_kernels = True
        self.size = size
        if initialization:
            self.detector = RTDetrForObjectDetection.from_pretrained(
                initialization, config=config, ignore_mismatched_sizes=True
            )
        else:
            self.detector = RTDetrForObjectDetection(config)
        self.model_config = config.to_dict()

    def forward(self, images, targets=None, features=False):
        labels = None
        if targets is not None:
            labels = [{"class_labels": row["labels"],
                       "boxes": box_convert(row["boxes"], "xyxy", "cxcywh") / self.size} for row in targets]
        output = self.detector(pixel_values=images, labels=labels, return_dict=True)
        p3 = None
        if features:
            p3 = output.encoder_last_hidden_state[0]
            if p3.ndim != 4 or p3.shape[-2:] != (self.size // 8, self.size // 8):
                raise RuntimeError("The RT-DETR hybrid encoder must expose a stride-8 feature map.")
        if labels is not None:
            return output.loss, p3
        if features:
            return p3
        box = box_convert(output.pred_boxes.float(), "cxcywh", "xyxy") * self.size
        score = output.logits.float().sigmoid()
        return list(zip(box, score))


class FasterRCNN(nn.Module):
    def __init__(self, classes, size, initialization):
        super().__init__()
        from torchvision.models.detection import FasterRCNN as DetectionModel
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.ops.misc import FrozenBatchNorm2d

        if initialization and initialization != "coco":
            raise ValueError("Use 'coco' for the Faster R-CNN initialization, or set it to null.")
        self.num_classes = len(classes)
        settings = {"min_size": size, "max_size": size, "box_score_thresh": 0.0,
                    "box_detections_per_img": max(300, 100 * len(classes))}
        if initialization:
            self.detector = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                                                    trainable_backbone_layers=5, **settings)
            n = self.detector.roi_heads.box_predictor.cls_score.in_features
            self.detector.roi_heads.box_predictor = FastRCNNPredictor(n, len(classes) + 1)
        else:
            backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None,
                                           norm_layer=FrozenBatchNorm2d, trainable_layers=5)
            for module in backbone.modules():
                if isinstance(module, FrozenBatchNorm2d):
                    module.eps = 0.0
            self.detector = DetectionModel(backbone, num_classes=len(classes) + 1, **settings)

    def forward(self, images, targets=None, features=False):
        if targets is None and not features:
            detections = self.detector(list(images))
            result = []
            for row in detections:
                scores = row["scores"].new_full((len(row["scores"]), self.num_classes), -1)
                scores.scatter_(1, (row["labels"] - 1)[:, None], row["scores"][:, None])
                result.append((row["boxes"], scores))
            return result

        if targets is not None:
            targets = [{"boxes": row["boxes"], "labels": row["labels"] + 1} for row in targets]
        transformed, targets = self.detector.transform(list(images), targets)
        pyramid = self.detector.backbone(transformed.tensors)
        if targets is None:
            return pyramid["1"]
        proposals, rpn_loss = self.detector.rpn(transformed, pyramid, targets)
        _, roi_loss = self.detector.roi_heads(pyramid, proposals, transformed.image_sizes, targets)
        return sum(rpn_loss.values()) + sum(roi_loss.values()), pyramid["1"] if features else None


def build_detector(arch, classes, size, initialization=None, model_config=None):
    if arch == "rtdetr_r50":
        return RTDETR(classes, size, initialization, model_config)
    if arch == "fasterrcnn_r50_fpn":
        return FasterRCNN(classes, size, initialization)
    raise ValueError(f"Unknown detector: {arch}")


def make_teacher(student):
    return deepcopy(student).eval().requires_grad_(False)


@torch.no_grad()
def update_teacher(teacher, student, momentum):
    for ema, parameter in zip(teacher.parameters(), student.parameters()):
        ema.lerp_(parameter.detach(), 1 - momentum)
    for ema, buffer in zip(teacher.buffers(), student.buffers()):
        ema.copy_(buffer)

