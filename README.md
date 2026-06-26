# Backbone Classification Project

Train M1 image classification with a shared training loop and switchable backbone.

```bash
cd /sdb1/liran/downsteam_code/classify/classify_backbone_project
python train.py --backbone usfm --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone fetalclip --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone dinov3 --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone openus --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone imagenet1k --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone echocare --echocare_weight /path/to/echocare.pth --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone ultrafedfm --ultrafedfm_weight /path/to/ultrafedfm.pth --epochs 50 --batch_size 8 --lr 1e-4
python train.py --backbone ultrasound_clip --ultrasound_clip_weight /path/to/ultrasound_clip.pth --epochs 50 --batch_size 8 --lr 1e-4
```

The dataset reader only requires `split` and `image_path`. Labels are inferred from the parent folder of `image_path`, for example `.../M1/0101/image.png -> 0101`.

Backbone code for USFM and FetalCLIP is vendored directly in `models/usfm.py` and `models/fetalclip.py`, so the classification project does not import implementation files from `compare_code/`. DINOv3 and OpenUS still use their local repo paths because the upstream model implementations are much larger.

To sample the training split by class ratio, keep M1/M2/M3/M4 as separate CSVs and group only by `class_id`:

```bash
python tools/sample_split_by_class_ratio.py \
  --csvs data/M1_split_drop_columns.csv data/M2_split_drop_columns.csv data/M3_split_drop_columns.csv data/M4_split_drop_columns.csv \
  --ratios 0.1 0.2 0.5 \
  --out_dir splits_ratio \
  --seed 42
```

The sampling script checks that `class_id` matches the parent folder in `image_path`, then keeps val/test rows unchanged.

Outputs are saved under `runs/<backbone>-EXP-*`: `log.txt`, `metrics.csv`, training curves, best confusion matrices, `checkpoint/best_model.pth`, and `checkpoint/last_model.pth`.
