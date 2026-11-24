# Natural images

**(🚧 WIP)** This code applies TWT to natural image models. 

- `backbones.py`: Loads a backbone for fitting.
- `evaluate.py`: Fits linear probes for final eval.
- `discovery.py`: Applies block discovery.

Helpers:

- `distributed.py`: DDP constructor and helper.
- `data.py`: General purpose data processing.
- `glzn_data.py`: Optional dataloader for `glzn` (WebDataset variant).

The code has an optional dependency in [`glzn`](https://github.com/dsb-ifi/glzn).
This is a WebDataset format loader with an optional binary format for tar indexing.
It is not necessary for running the code, you can use a standard data folder. 
However, we do not recommend these options on HPC servers, where IO becomes
more important for optimal runs.
