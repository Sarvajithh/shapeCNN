# CNN Shape Classifier

Classifies images containing 4 objects (cube / cylinder / sphere) as positive or negative based on shape composition rules, using a CNN trained from scratch (no pretrained weights).

**Label = 1 if:**
- 1 cube + 2 cylinders + 1 sphere
- 3 cubes + 1 sphere
- 3 spheres + 1 cube

Otherwise label = 0.

## Approach

1. **Object detection**: multi-scale HSV masking + MSER + NMS to crop the 4 objects out of each image.
2. **CV auto-labelling**: circularity, ellipse fitting, and Hu moments assign a rough shape label to each crop, with low-confidence crops dropped.
3. **CNN training**: a residual CNN with Squeeze-Excite blocks is trained on the CV-labelled crops, using mixup and heavy augmentation.
4. **Fine-tuning**: a held-out slice of training images is re-labelled with the trained CNN and used for a short fine-tuning pass.
5. **Inference**: test-time augmentation (TTA) + soft rule voting across the 4 predicted shapes gives the final 0/1 label.

## Project structure

```
config.py     # paths, hyperparameters
model.py      # CNN architecture (ShapeCNN)
utils.py      # cropping, CV labeller, dataset, TTA, rule logic
train.py      # trains the model end-to-end, saves checkpoints
test.ipynb    # loads a trained checkpoint, runs inference, writes submission.csv
```

## Usage

Expected data layout:

```
data/
  train/
    0/
    1/
  test/
```

Set `TRAIN_DIR` / `TEST_DIR` in `config.py`, then:

```bash
pip install -r requirements.txt
python train.py
```

This saves `shape_cnn_best.pth` and `shape_cnn_finetuned.pth`.

Then open `test.ipynb` and run all cells to generate `submission.csv`.
