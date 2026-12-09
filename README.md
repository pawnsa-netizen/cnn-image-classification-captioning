# CNNs for Image Classification and Captioning

Three experiments from **Introduction to Computational Intelligence** at Amirkabir University of Technology. The team trained residual CNNs for CIFAR-10, studied invasive ductal carcinoma (IDC) patch classification, and explored image captioning with a pretrained visual encoder and a recurrent decoder.

**Team:** Mahsa Panjehbashi, Mahdi Safarzadeh, Melika Joharchi, and Kimia Rezaee  
**Instructor:** Professor Farzaneh Abdollahi  
**Completed and presented:** Monday, January 13, 2025

[Technical report](report/report.pdf) · [LaTeX source](report/report.tex) · [Submission audit](report/submission-audit.md) · [Original Prezi presentation](https://prezi.com/view/cHmArJie0Vp6zuwJ8TlK/?referral_token=qtYWxAlnB3FN)

## Original results and the revised evaluation

| Experiment | Original submission | Revised workflow |
|---|---|---|
| CIFAR-10 | 82.11% baseline and 90.47% revised CNN. Both runs reused the official test set as validation. | A controlled residual-network comparison with a separate validation split and checkpoint selection by validation loss. |
| IDC histopathology | The report gives ROC AUC 0.9634 and reports F1 above 0.90 after a patch-level split and class balancing. | Split by patient, weight the training loss, preserve validation and test prevalence, and evaluate the selected model once on test. |
| Image captioning | The report shows examples with occasional relevant words but weak grammar. It reports about 48% training and 40% validation next-token accuracy after 22 epochs. | Rebuild an image-disjoint Flickr8k experiment from source data and evaluate greedy captions with corpus BLEU-4 and saved examples. |

The revised scripts passed Python compilation. Dataset-backed runs and model runtime checks are pending. The historical numbers describe the original submission and should be interpreted with the limitations above.

![Original CIFAR-10 learning curves using the official test set as validation](figures/original-cifar-training.png)

## Reproduce the workflows

Use Python 3.11 or 3.12 in a virtual environment. A GPU is recommended for full training. The examples below assume a shell in the repository root.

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

The first run downloads ImageNet ResNet50 weights. Outputs include the image split, training vocabulary, best decoder checkpoint, held-out metrics and generated captions with references. The original combined-data training run used artifacts absent from the submission archive.

To rebuild the report, run `pdflatex report.tex` twice from inside `report/`. Generated outputs and datasets are excluded by `.gitignore`.
