# A Smaller Transformer in Your Transformer

Code release for **Transformer-Within-Transformer (TWT)**, accompanying the BMVC 2026 paper *A Smaller Transformer in Your Transformer*.

TWT identifies contiguous computational phases in a Vision Transformer, selects a representative transformer layer for each phase, and distils the resulting depth-reduced student with boundary-level and final-feature supervision.


## Histopathology

See [`histopathology/README.md`](histopathology/README.md) for the histopathology pipeline.

## Natural Images

See [`natural_images/README.md`](natural_images/README.md) for the ImageNet pipeline.

## Citation

Please cite the accompanying BMVC 2026 paper. A machine-readable citation is provided in `CITATION.cff`.

```
@inproceedings{tomar2026smaller,
  title     = {A Smaller Transformer in Your Transformer},
  author    = {Tomar, Dhananjay and Aasan, Marius and Kleppe, Andreas and Ram{\'{i}}rez Rivera, Ad{\'{i}}n},
  booktitle = {British Machine Vision Conference},
  year      = {2026},
  url       = {https://arxiv.org/abs/2609.20100}
}
```
