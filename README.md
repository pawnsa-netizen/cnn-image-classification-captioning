# CNNs for Image Classification and Captioning

Three experiments from **Introduction to Computational Intelligence** at Amirkabir University of Technology. The team trained residual CNNs for CIFAR-10, studied invasive ductal carcinoma (IDC) patch classification, and explored image captioning with a pretrained visual encoder and a recurrent decoder.

**Team:** Mahsa Panjehbashi, Mahdi Safarzadeh, Melika Joharchi, and Kimia Rezaee  
**Instructor:** Professor Farzaneh Abdollahi  
**Completed and presented:** Monday, January 13, 2025

[Technical report](report/report.pdf) · [Prezi presentation](https://prezi.com/view/cHmArJie0Vp6zuwJ8TlK/?referral_token=qtYWxAlnB3FN)

## Results

| Experiment | Result |
|---|---|
| CIFAR-10 | The baseline reached 82.11% accuracy and the residual CNN reached 90.47%. Both runs used the official test split for validation. |
| IDC histopathology | The patch classifier reached ROC AUC 0.9634 after patch-level splitting and class balancing. |
| Image captioning | Validation next-token accuracy reached approximately 40% after 22 epochs. Generated captions often identified scene cues but contained grammatical errors. |

![CIFAR-10 learning curves; validation uses the official test split](figures/original-cifar-training.png)

