# WitnessMatch+ (CrossPrior Teaching)

Semi-supervised fine-grained classification with very few labels, extended version.

When the student and its teacher come from the same pre-training prior, they make the same mistakes, so the teacher
cannot correct the student. CrossPrior Teaching gives the teacher a **different prior**:

1. **Birth.** The teacher starts in CLIP language space, from class names.
2. **Growth.** It is then grown as DINOv2 visual prototypes from confident images.
3. **Calibration.** Its temperature is set so that its confidence matches the CLIP prior.
4. **Fusion.** Its prediction is fused with the student's and balanced across classes with Sinkhorn.

The repository also contains the same-prior variant (WitnessMatch) and every baseline used in the comparison.

- Base: [USB](https://github.com/microsoft/Semi-supervised-learning) (FreeMatch), ViT-B/16 student initialised from
  the [LAST-ViT](https://github.com/ChengShiest/LAST-ViT) CLIP weights; teacher features from
  [DINOv2](https://github.com/facebookresearch/dinov2) ViT-B/14.
- Code: `code/semilearn/algorithms/freematch/zs_match3.py`, with `zs_space: dino`.

See **[REPRODUCE.md](REPRODUCE.md)**.
