# CNNs for Image Classification and Captioning

Three experiments from **Introduction to Computational Intelligence** at Amirkabir University of Technology. The team trained residual CNNs for CIFAR-10, studied invasive ductal carcinoma (IDC) patch classification, and explored image captioning with a pretrained visual encoder and a recurrent decoder.

**Team:** Mahsa Panjehbashi, Mahdi Safarzadeh, Melika Joharchi, and Kimia Rezaee  
**Instructor:** Professor Farzaneh Abdollahi  
**Completed and presented:** Monday, January 13, 2025

[Technical report](report/report.pdf) · [LaTeX source](report/report.tex) · [Prezi presentation](https://prezi.com/view/cHmArJie0Vp6zuwJ8TlK/?referral_token=qtYWxAlnB3FN)

## Results

| Experiment | Reported coursework result |
|---|---|
| CIFAR-10 | The baseline reached 82.11% accuracy and the residual CNN reached 90.47%. Both runs used the official test split for validation. |
| IDC histopathology | The patch classifier reached ROC AUC 0.9634 after patch-level splitting and class balancing. |
| Image captioning | Validation next-token accuracy reached approximately 40% after 22 epochs. Generated captions often identified scene cues but contained grammatical errors. |

![CIFAR-10 learning curves; validation uses the official test split](figures/original-cifar-training.png)

## Run the experiments

Use Python 3.11 or 3.12 in a virtual environment. A GPU is recommended for full training. The examples below assume a shell in the repository root.

The scripts use separate CIFAR-10 validation data, patient-disjoint histopathology splits, and image-disjoint Flickr8k splits. The table above reports coursework runs. Full training with these splits has yet to be verified.

### CIFAR-10

```sh
python -m pip install -r requirements-tensorflow.txt
python cifar.py
```

The script downloads CIFAR-10 via Keras and writes curves, metrics and two model checkpoints to `runs/cifar/`.

### IDC histopathology

Download and extract the [IDC patch dataset](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images).

```sh
python -m pip install -r requirements-pytorch.txt
python histopathology.py data/idc
```

Point the script to the folder containing the extracted patches. Outputs include per-class metrics, a confusion matrix, ROC and learning curves, and Grad-CAM examples for each predicted class where available. This is coursework on patch classification. Clinical use would require independent validation.

### Captioning

Download the [Flickr8k dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k) and extract `Images/` and `captions.txt`.

```sh
python -m pip install -r requirements-caption.txt
python caption.py data/flickr8k/Images data/flickr8k/captions.txt
```

The first run downloads ImageNet ResNet50 weights. Outputs include the image split, training vocabulary, best decoder checkpoint, held-out metrics and generated captions with references.

To rebuild the report, run `pdflatex report.tex` twice from inside `report/`. Generated outputs and datasets are excluded by `.gitignore`.
