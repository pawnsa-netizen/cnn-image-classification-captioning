# Submission audit

The Fall 2024 handout specifies three phases. The submission records work across all three, with different levels of reproducibility.

| Original material | What it establishes |
|---|---|
| Assignment PDF | CIFAR-10 residual classifier, IDC patch classifier with metrics and heatmap bonus, and transfer-learning captioning with recurrent decoding. The assignment calls for model checkpoints and a written report. |
| Report PDF | Team, instructor, architectures, figures, original results and caption examples. Editable LaTeX was absent, so the public report was typeset from new editable source. |
| Initial and final CIFAR-10 notebooks | Original runs and test-set reuse. The final notebook also saves checkpoints, predicts sample images, and attempts filter analysis. The stored filter-norm diagnostic failed because it passed three axes to a norm routine that expects fewer. The published stem image is the original visualization. |
| CIFAR-10 Colab export | Both notebooks match the standalone copies byte for byte. Also contains best and full Keras models and separate weights. The Keras archives record version 3.5.0. Saved models refer to the original custom loss. |
| CIFAR-10 bonus archive | Layer visualizations and sample input. The public report uses one representative filter image plus the main learning curves. |
| IDC notebook | Kaggle loading, patch split, downsampling, normalization, loaders and CNN definition. This file ends at model summary. |
| IDC checkpoint pair | A full-model archive and a separate weight archive. The revised code trains fresh weights under patient-disjoint evaluation. |
| Caption training notebook and Python script | Two variants of a recurrent captioning workflow with externally prepared HDF5 data, vocabulary and weights. The training script includes a resume checkpoint absent from the archive. |
| Caption test notebook | Contains an unresolved model path and draft decoding and checkpoint-comparison cells. The revised script replaces this with a single reproducible train-and-evaluate entry point. |

The repository contains revised code, the English report, and selected original evidence. Obtain datasets from the links in the README. The team presentation is linked in Prezi.
