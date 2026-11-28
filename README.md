# Fish Identifier Model

A 2020 TensorFlow notebook that classifies photographs of fish into **12 species**. It is a learning / research snapshot, not a production model.

The working notebook is [`pAIrate_gpu_12.1.ipynb`](pAIrate_gpu_12.1.ipynb). A related write-up lives in [Matt Harmer's case studies](https://github.com/mattharmer/case-studies).

## What it does

Given a colour image, the model predicts one of twelve reef and pelagic species. The class folders in the dataset use taxonomic path names (`CLASS_ORDER_FAMILY_GENUS_SPECIES`):

- `ACTINOPTERYGII_BERYCIFORMES_HOLOCENTRIDAE_MYRIPRISTIS_KUNTEE`
- `ACTINOPTERYGII_BERYCIFORMES_HOLOCENTRIDAE_NEONIPHON_SAMMARA`
- `ACTINOPTERYGII_PERCIFORMES_CHAETODONTIDAE_CHAETODON_LUNULATUS`
- `ACTINOPTERYGII_PERCIFORMES_CORYPHAENIDAE_CORYPHAENA_HIPPURUS`
- `ACTINOPTERYGII_PERCIFORMES_LABRIDAE_HEMIGYMNUS_FASCIATUS`
- `ACTINOPTERYGII_PERCIFORMES_LUTJANIDAE_LUTJANUS_FULVUS`
- `ACTINOPTERYGII_PERCIFORMES_NEMIPTERIDAES_COLOPSIS_BILINEATA`
- `ACTINOPTERYGII_PERCIFORMES_POMACENTRIDAE_ABUDEFDUF_VAIGIENSIS`
- `ACTINOPTERYGII_PERCIFORMES_POMACENTRIDAE_AMPHIPRION_CLARKII`
- `ACTINOPTERYGII_PERCIFORMES_POMACENTRIDAE_CHROMIS_CHRYSURA`
- `ACTINOPTERYGII_PERCIFORMES_POMACENTRIDAE_DASCYLLUS_RETICULATUS`
- `ACTINOPTERYGII_PERCIFORMES_POMACENTRIDAE_PLECTROGLYPHIDODON_DICKII`

The folder name `NEMIPTERIDAES_COLOPSIS_BILINEATA` is kept as stored in the dataset (it is a typo for Nemipteridae / *Scolopsis bilineata*). Do not rename it; the notebook matches that string.

## Approach

Transfer learning with a **frozen Inception-ResNet-v2** feature extractor from TensorFlow Hub, at **299×299**:

[`https://tfhub.dev/google/imagenet/inception_resnet_v2/feature_vector/4`](https://tfhub.dev/google/imagenet/inception_resnet_v2/feature_vector/4)

On top of the extractor:

1. `Dense(512, activation='relu')`
2. `Dense(12)` (logits; no softmax on the head)

From `model.summary()` in the notebook:

| | |
| --- | ---: |
| Total params | 55,129,836 |
| Trainable params | 793,100 |
| Non-trainable params | 54,336,736 |

Training images are augmented with `ImageDataGenerator` (rescale, rotation, width/height shift, horizontal flip, zoom). Validation images are only rescaled.

## Dataset

**2,400** images collected by Matt Harmer: **1,920** train and **480** validation, **12** classes. The notebook splits each class 80/20 into `train/` and `val/`.

The notebook downloads:

`https://mattharmer.me/fish_filtered_12.1.zip`

That URL may no longer be publicly hosted. If the download fails, you will need a local copy of `fish_filtered_12.1` with the class folders above.

## Training

Recorded in the notebook:

- Optimizer: Adam
- Loss: `SparseCategoricalCrossentropy(from_logits=True)`
- Batch size: 24
- Epochs: 100
- Hardware: one GPU (`GPU is available`, `Num GPUs Available: 1`)
- TensorFlow 2.1.0, TensorFlow Hub 0.7.0, Python 3.7.7

## Results

The notebook did not save a final numeric accuracy. The training curves (extracted from the saved notebook output) show **training accuracy in the high 0.90s** and **validation accuracy in the low-to-mid 0.90s**. Do not treat a precise figure as recorded.

![Training and validation accuracy and loss](images/training_curves.png)

## How to run

This stack is from 2020. Use **Python 3.7** (TensorFlow 2.1.0 does not support Python 3.8+). A GPU is recommended; the original run used one.

```bash
python3.7 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook pAIrate_gpu_12.1.ipynb
```

Then run the cells in order. The first data cell tries to download the zip above; if that host is unavailable, point `base_dir` at a local extract of `fish_filtered_12.1`. The fitted model is written to `exp_saved_model/` (gitignored).

## Licence

MIT. See [LICENSE](LICENSE).
