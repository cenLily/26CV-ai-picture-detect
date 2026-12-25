# Full-data DenseNet control

The file student.pt contains the independently initialized DenseNet-121 NPR+SRM detector after 44 epochs on all 8,000 training indices. The filename preserves compatibility with the KD7 inference script. This run uses no classifier initialization checkpoint or teacher targets. It reuses the project's three AE reconstruction pools as training augmentation. Epoch 44 was fixed before training from five existing validation histories under the original 45-epoch learning-rate schedule.

In the project environment on a BF16-capable GPU, extract this archive, enter its directory, and run the following commands with the course data available.

```bash
sha256sum -c SHA256SUMS.txt
python -B predict.py --data /datadrive1/v-xyan/CV-final/data/raw --out check.csv
cmp check.csv full_scratch_e44.csv
```

The course test archive and sample_submission.csv are external. Inference uses the project's two-view logit averaging and historical batch threshold on exactly 1,000 images. The training log contains no validation scores.
