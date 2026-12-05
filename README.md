# Exposure-Weighted Feature Alignment

**Exposure-Weighted Feature Alignment for Label-Efficient Industrial Object Detection**

Exposure-Weighted Feature Alignment (EWFA) trains an object detector for motion-blurred industrial video with limited box annotations. It pairs a midpoint composite with a composite integrated over the camera exposure. An exponential-moving-average (EMA) teacher encodes the sharp view. At each occupied stride-8 cell in the blurred view, EWFA weights the sharp teacher features by their foreground contributions over the exposure. Training uses boxes for the labeled real images and both synthetic views. The final student detects objects from one RGB frame.

## Repository layout

| Path | Contents |
| --- | --- |
| `configs/` | CoalPass and SteelDS training configurations for RT-DETR-R50 and Faster R-CNN with ResNet-50 FPN |
| `ewfa/motion.py` | Frozen TAPIR extraction and local image-velocity estimation |
| `ewfa/render.py` | Paired exposure rendering, box generation and stride-8 contributions |
| `ewfa/models.py`, `ewfa/losses.py` | Detector adapters, EMA teacher and alignment losses |
| `prepare_steelds.py`, `prepare_tracks.py`, `synthesize.py` | Dataset preparation, motion cache and offline synthesis |
| `train.py`, `test.py` | Training, single-frame inference, frame AP and CoalPass alert evaluation |

## Installation

Use Python 3.10–3.12 in a virtual environment. A CUDA GPU is recommended for training and TAPIR preprocessing.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. CPU inference uses `test.py --device cpu` and the corresponding PyTorch wheels.

The default detector configuration downloads the [RT-DETR-R50 COCO checkpoint](https://huggingface.co/PekingU/rtdetr_r50vd) on first use. The Faster R-CNN configuration uses the TorchVision COCO checkpoint. For offline RT-DETR initialization, set `initialization` to the directory containing the downloaded config and weights.

Set up the official PyTorch TAPIR implementation for offline track extraction.

```bash
git clone https://github.com/google-deepmind/tapnet.git third_party/tapnet
mkdir -p weights
curl -L https://storage.googleapis.com/dm-tapnet/tapir_checkpoint_panning.pt -o weights/tapir_checkpoint_panning.pt
```

## Datasets

### CoalPass

**Download** <!-- COALPASS_DOWNLOAD_URL --> [CoalPass dataset](<COALPASS_DOWNLOAD_URL>)

Extract the dataset under `data/coalpass/`. Use separate chronological acquisition blocks for training, normal threshold calibration and testing. Include only training blocks in the training manifest. Keep all frames of each passage together and retain a recurring physical specimen in its earliest split. For 5-, 10- or 20-passage runs, select up to three box-annotated frames from the early, middle and late portions of each passage and at most one verified sharp foreground mask per passage. Keep subsets nested across budgets for a given draw.

Prepare `train.json`, `test_frames.json` and `test_events.json` using the formats below. The synthesis backgrounds are verified frames from routine active transport in the training split. Annotate the monitored polygon and image centerline for each camera. Provide a static-background polygon when suitable static points are present.

### SteelDS

Download `a3.zip` from the [SteelDS release on Zenodo](https://zenodo.org/records/20271102) and extract it so `data/steelds/a3/train/` and `data/steelds/a3/test/` contain the released `images/`, `labels/` and `videos/` directories. Supply a camera geometry JSON file with an `a3` entry. The polygon and centerline use the native video resolution.

```bash
python prepare_steelds.py --dataset data/steelds/a3 --regions data/steelds/regions.json --budget 50 --seed 0 --output data/steelds/ewfa_50
```

The converter derives tight boxes from released polygons, selects training images across the training runs, verifies the video frames used for synthesis and builds the frame AP manifest from the full test split. It accepts 25, 50 or 100 training images. The development split stays held out. The selection remains nested when the seed is fixed across budgets.

Review the objects in `reference_candidates.json` for discernible boundaries and low blur. Save a JSON object mapping each approved frame ID to its zero-based candidate instance index, for example `{"a3_train1_00020": 0}`. Select at most 20 masks and at most one instance per selected training image. Pass that file to the converter to export the approved foreground masks.

```bash
python prepare_steelds.py --dataset data/steelds/a3 --regions data/steelds/regions.json --budget 50 --seed 0 --reference-list data/steelds/verified_refs.json --output data/steelds/ewfa_50
```

### Iron-ore transport recordings

Download the original MP4s from the [Mendeley Data release](https://data.mendeley.com/datasets/s25x2bnshz/1). The paper uses these videos for image-plane motion analysis. To extract nearby material tracks, mark the conveyor geometry, export the diagnostic frames at their native timestamps, and supply the source videos and frame links in the `backgrounds` entries for `prepare_tracks.py`.

### Manifest formats

Paths are relative to the manifest directory or to its optional `root` directory. Absolute paths are also supported. Geometry uses native continuous `(x, y)` coordinates with a corner origin and pixel centers at half-integers. Boxes use `[x_min, y_min, x_max, y_max]` with exclusive far edges. Labels are zero-based indices in `classes`.

**Training manifest** `train.json`

```json
{
  "classes": ["foreign_object"],
  "cameras": {
    "belt_01": {
      "polygon": [[80, 200], [1830, 220], [1810, 920], [90, 900]],
      "centerline": [[110, 550], [960, 560], [1800, 570]],
      "static_polygon": [[80, 40], [1830, 40], [1830, 120], [80, 120]]
    }
  },
  "real": [
    {"id": "p001_frame01", "image": "images/p001_frame01.png",
     "camera": "belt_01", "boxes": [[205, 510, 240, 536]], "labels": [0]}
  ],
  "references": [
    {"id": "p001", "image": "images/p001_frame01.png", "mask": "masks/p001.png",
     "camera": "belt_01", "center": [222.5, 523], "label": 0,
     "crop": [205, 510, 240, 536], "box": [205, 510, 240, 536]}
  ],
  "backgrounds": [
    {"id": "bg001", "image": "images/bg001.png", "camera": "belt_01",
     "video": "videos/routine_01.mp4", "timestamp": 6.4, "source_verified": true,
     "active": true, "exposure_s": 0.008333333333, "boxes": [], "labels": []}
  ]
}
```

A reference mask is an 8-bit grayscale PNG, with zero for background and 255 for full foreground opacity. `crop` accepts a full-image RGB frame with either a full-image or already cropped mask. For an RGB crop and crop-sized mask, omit `crop` and set `offset` to the crop's native top-left corner. A full-image reference can omit both. `center` always uses full-image coordinates. `box` supplies a native box prompt for optional SAM 2 mask generation. Keep all known boxes on each labeled background. Use timestamps in seconds relative to the start of the source video stream. Set `source_verified` after linking the extracted frame to its source timestamp. Set `exposure_s` from shutter metadata when available. The default for an unspecified exposure is 1/120 s.

**Frame evaluation manifest** `test_frames.json`

```json
{
  "classes": ["foreign_object"],
  "cameras": {"belt_01": {"polygon": [[80, 200], [1830, 220], [1810, 920], [90, 900]]}},
  "frames": [
    {"image": "test/passage_015.png", "camera": "belt_01",
     "boxes": [[520, 415, 578, 457]], "labels": [0]},
    {"image": "test/normal_110.png", "camera": "belt_01", "boxes": [], "labels": []}
  ]
}
```

For CoalPass AP, include the fully annotated frames from natural test passages and the reviewed normal test frames sampled at 1 Hz. Use the same monitored polygons for all comparison runs. SteelDS evaluates the full released test partition over both classes.

**CoalPass alert evaluation manifest** `test_events.json`

```json
{
  "cameras": {"belt_01": {"polygon": [[80, 200], [1830, 220], [1810, 920], [90, 900]]}},
  "calibration": [
    {"recording": "cal_01", "camera": "belt_01", "start": 0.0, "end": 0.4,
     "samples": [{"timestamp": 0.0, "image": "cal/000.png"}, {"timestamp": 0.2, "image": "cal/001.png"}]}
  ],
  "normal_test": [
    {"recording": "test_normal_01", "camera": "belt_01", "start": 0.0, "end": 0.4,
     "samples": [{"timestamp": 0.0, "image": "normal/000.png"}, {"timestamp": 0.2, "image": "normal/001.png"}]}
  ],
  "event_test": [
    {"recording": "test_01", "camera": "belt_01", "start": 3.0, "end": 3.4,
     "samples": [{"timestamp": 3.0, "image": "events/015.png"}, {"timestamp": 3.2, "image": "events/016.png"}]}
  ],
  "passages": [
    {"id": "p015", "recording": "test_01", "kind": "natural", "blur": "directional",
     "start": 3.0, "end": 3.35, "annotations": [[3.0, [[520, 415, 578, 457]]], [3.2, [[580, 418, 645, 460]]]]}
  ]
}
```

Use 5 Hz samples in each half-open interval `[start, end)`. Split intervals at recording boundaries and unreviewable gaps. Give each camera stream its own recording ID. Passage annotations use the same timestamp convention as the sample list and cover the visible portion of each passage. Set `kind` to `natural` or `controlled` and use `directional` or `low` for the optional blur stratum.

## Offline synthesis

Example for CoalPass.

```bash
python prepare_tracks.py --manifest data/coalpass/train.json --tapnet third_party/tapnet --checkpoint weights/tapir_checkpoint_panning.pt --output data/coalpass/tracks
python synthesize.py --manifest data/coalpass/train.json --tracks data/coalpass/tracks --requests-per-section 95 --seed 0 --output data/coalpass/synthesis
```

For SteelDS, pass `data/steelds/ewfa_50/train.json` and use `--requests-per-section 175`. Use `--requests` with a JSON list of `{"background_id": "bg001", "center": [420, 530]}` records to reuse fixed placements. Each record can also specify a `reference_id`.

The track extractor seeds TAPIR on a 24-pixel grid at working width 960 in a 1.2-second window around each background. It filters segments by visibility, forward–backward error and timestamp gap. The local motion estimate uses segments within 64 working pixels of the insertion center, takes a median within each track, and then takes the median across at least two tracks. The renderer works in native pixels and seconds, integrates premultiplied foreground in linear RGB and encloses pixels with mean opacity of at least 0.1.

Synthesis writes `pairs.json`, image pairs, contribution maps and a per-section report. The default manifest holds the intersection of placements valid for local blur, camera-median blur and static copy-paste, with a cap of 200 pairs per represented class. Use `--local-only` to generate the EWFA training set without the two rendering controls. Generated contribution maps include both training orientations and exclude letterbox padding.

To generate box-prompted reference masks for the mask-source comparison, install [SAM 2](https://github.com/facebookresearch/sam2) in the same environment and run the following command. Use the generated training manifest with the same placements and track cache.

```bash
python prepare_sam2_masks.py --manifest data/coalpass/train.json --output data/coalpass/sam2
```

## Training

```bash
python train.py --config configs/coalpass.json --manifest data/coalpass/train.json --pairs data/coalpass/synthesis/pairs.json --output runs/coalpass_ewfa
python train.py --config configs/steelds.json --manifest data/steelds/ewfa_50/train.json --pairs data/steelds/ewfa_50/synthesis/pairs.json --output runs/steelds_ewfa
```

The default schedule uses 20,000 updates, 960 × 960 letterboxed inputs, AdamW with learning rate and weight decay of 0.0001, and cosine decay. Paired updates use four labeled real images and two synthetic pairs. The two views share horizontal flips and photometric jitter. EWFA uses an alignment coefficient of 0.5 and an EMA momentum of 0.999. The final checkpoint is written to `final.pt`.

Use `--seed` for a matched draw, `--resume` with an intermediate checkpoint to continue the same run, or `--mode` to select a comparison.

| `--mode` | Training variant |
| --- | --- |
| `ewfa` | Exposure-weighted local mixtures |
| `region` | Occupancy-weighted shared foreground target |
| `same_coordinate` | Teacher feature at the blurred cell's coordinates |
| `dominant` | Teacher feature from the largest contributing source cell |
| `shuffled` | Fixed per-pair derangement of source features |
| `uniform` | Local targets with the mean pair occupancy as every loss weight |
| `detection_only` | Local-blur pairs with box supervision |
| `static` | Matched midpoint copy-paste |
| `camera_median` | Matched blur using one velocity per camera |
| `real` | Eight labeled real images per update |

Use `--eligible-only` for the matched feature-target ablation. It restricts every arm to pairs with at least two sharp source cells and two different normalized contribution vectors. Use `configs/coalpass_fasterrcnn.json` for the corresponding Faster R-CNN comparison.

## Evaluation

```bash
python test.py --checkpoint runs/coalpass_ewfa/final.pt --frames data/coalpass/test_frames.json --events data/coalpass/test_events.json --fp16 --output runs/coalpass_ewfa/metrics.json
python test.py --checkpoint runs/steelds_ewfa/final.pt --frames data/steelds/ewfa_50/test_frames.json --fp16 --output runs/steelds_ewfa/metrics.json
python test.py --checkpoint runs/coalpass_ewfa/final.pt --image data/coalpass/images/p001_frame01.png --score 0.25 --fp16
```

Frame-level evaluation reports COCO box AP on a 0–100 scale, including per-class AP. CoalPass alert evaluation calibrates the per-model score threshold on separate normal footage using the descending 1.01–0.00 grid and the one-false-alert-per-hour rule. It reports natural and controlled passage recall, natural recall by blur stratum, false alerts per hour and the percentage of reviewed normal time with an active alert. Passage matching uses IoU ≥ 0.5 at supporting opening samples, followed by one-to-one assignment.



