# Cross-Subject Hand Gesture Recognition from EMG Signals 

**Task:** Hand gesture recognition from surface EMG signals. 

**Objective:** Muscle intent decoding; The classifier must recognize the pattern between brain signals reaching forearm muscles and the different movements/gestures they intend to cause. 

**Gap:** HGR papers usually evaluate models either subject-specifically or using shuffled leaked-subject splitting. In industry, models are subject-specific and have to be trained on the new user's data.

**Research Question:** Can there be a generalizable model that is trained on multiple subjects and deployed out of the box on unseen subjects? That is, is subject-invariant muscle intent decoding possible? 

**Dataset:** 17 gestures from 20 patients.

**Model:** Multi-channel 1D CNN to extract spatiotemporal features of muscle activity using multiple kernels. 

**Challenge:** Cross-subject LOSO validation drops shuffled accuracy from ~90% to ~20% due to electrophysiological differences between people. The model performs well on training data but cannot generalize to test data from unseen subjects.

**Methodology:** Tried multiple **domain adaptation techniques** to see if they can improve generalization.

- Formulating a **custom Class-Conditional Subject-Invariant loss** that penalizes the model when its feature representations for the same gesture differ too significantly across people. Conversely, the model is rewarded when same-gesture samples from different people produce similar feature maps.
- Implemented a **Domain Adversarial Neural Network** with the gesture classifier as the main head and a subject classifier as the discriminator head. The DANN's discriminator is tasked with learning subject identities and updating weights via gradient ascent so that the shared CNN feature extractor backbone learns a subject-invariant representation.
- Applied **data augmentation**, including noise, smoothing, warping, and learnable style mixing via Adaptive Instance Normalization.

**Findings:** Each adaptation only had marginal gains, and generalizability still remained poor. Diagnosing the root cause revealed the following: 
- The CCSI loss and the cross-entropy gesture loss compete with each other instead of being jointly optimized.
- The learnable style mixing augmentation gets suppressed so that the training loss can be minimized while the test loss still stays high.
- Even after DANN, t-SNE plots show that class gestures of similar gestures overlap, and that samples can be clustered by subject identity.

**Conclusion:** Learning subject-invariant representations for 17 different classes from only 20 subjects is not a feasible problem. Either the gesture set needs to be reduced by discarding fine-grained gestures that are highly similar, or more subjects are needed for training.

## Repository Layout

| File | Responsibility |
| --- | --- |
| `config.py` | Pipeline configuration, RNG seeding, and CUDA device check |
| `preprocessing.py` | Bandpass filtering, rectification, downsampling, windowing, and minimum-count balancing |
| `splits.py` | Cyclic LOSO (1 val + 1 test subject per fold) versus stratified random splits |
| `augmentation.py` | Augmentations on train set (noise infusion, time warping, magnitude warping, smoothing) |
| `dataset.py` | Post-augmentation standardization |
| `losses.py` | Focal loss and custom Class-Conditional Subject-Invariant (CCSI) loss |
| `model.py` | 1D CNN feature extractor, classifier/discriminator heads, GRL, and warm-up schedule |
| `evaluation.py` | Loader evaluation, loss trajectories, confusion matrices, and post-DANN t-SNE plots |
| `trainer.py` | Fold training, per-epoch checkpointing, early stopping, and summary export |
| `main.py` | Colab Drive mount hook and end-to-end execution entry point |

## Data Expectations

Place Ninapro DB2 E1 files under `CONFIG["data_dir"]` (the dataset names them as `S1_E1_A1.mat` through `S20_E1_A1.mat`).

## Running

### Google Colab

```python
!pip install -q -r requirements.txt
!python main.py
