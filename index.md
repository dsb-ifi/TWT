---
layout: project_page
permalink: /

# You can declare accent colors here
# accent: '#D21111'
# accent: darkorange

title: A Smaller Transformer in Your Transformer
authors:
    - name: Dhananjay Tomar
      link: https://www.mn.uio.no/ifi/english/people/aca/dhananjt/
      affiliation: 1, 2
    - name: Marius Aasan
      link: https://www.mn.uio.no/ifi/english/people/aca/mariuaas/
      affiliation: 2, 3
    - name: Andreas Kleppe
      link: https://www.mn.uio.no/ifi/english/people/aca/andrekle/
      affiliation: 1, 2, 3
    - name: Adín Ramírez Rivera
      link: https://www.mn.uio.no/ifi/english/people/aca/adinr/
      affiliation: 2, 3
affiliations:
    - name: Institute for Cancer Genetics and Informatics, Oslo University Hospital
      link: https://icgi.net/
    - name: University of Oslo
      link: https://uio.no
    - name: SFI Visual Intelligence
      link: https://www.visual-intelligence.no/
paper: https://openreview.net/forum?id=GkVIVRiwkE
#video: https://www.youtube.com/@UniOslo
code: "{{ site.github.repository_url }}" # in case you want to use the same repo where the gh-pages is (the most common setup)
# code: https://github.com/dsb-ifi # in case you want to hard-code the repo
# data: https://huggingface.co/docs/

abstract: Recent findings indicate that Vision Transformers settle into locally similar computational phases, implying a level of depthwise computational redundancy. However, existing methods to exploit this redundancy either fail to reduce inference compute or severely degrade model expressivity. In this work, we formalise a unified view of block redundancy that decouples the geometry from specific surrogate interventions. We then introduce Transformer-Within-Transformer (TWT), a post-hoc method that fuses contiguous groups of redundant layers into a single learned surrogate layer. TWT reduces parameter count and inference compute while remaining competitive with original models using half the depth on natural images, and in several downstream histopathology settings, TWT matches or even improves on the original baseline.
---


## The problem
Vision Transformers (ViTs) often suffer from computational redundancy, meaning that consecutive layers in the network frequently settle into phases where they perform highly similar, repetitive tasks. While previous research has tried to address this inefficiency, existing methods generally fall short: they either fail to reduce the actual computational cost during inference (by using local recurrence) or rely on linear approximations that severely degrade the model's expressivity and performance.

## Objective
We aim to provide a unified theoretical view of block redundancy in ViTs and introduce a new compression method that better exploits this inefficiency. Our primary goal is to actively reduce both the number of model parameters and the computational load without losing the complex representational power of the original architecture.

<!-- You can place the images in the default folder (defined in the template at /assets/images/ in _config.yml) by appending the path to the image names (site.image_base_path), or you can place them in the same directory as index.md and simply name them. -->
![Optimization landscape]({{ site.image_base_path | append: "landscape.png" | absolute_url }}) 

{: .figure-caption}
<!-- you can use the figure-caption class to use the same css class as the template below.  Note the space above to trigger a new paragraph when compiled. -->
**Figure 1:** Schematic evolution of block approximations in representation space. Dashed and solid paths indicate two contiguous computational phases. (Left) A standard ViT follows jagged, uneven steps through the phases encoded by its successive blocks. (Middle) The block-recurrent approximation replaces each phase by repeated applications of a shared block, producing smoother, regular steps. (Right) Our TWT fuses each phase into a single learned surrogate transformation, bypassing the intermediate block trajectory while preserving its endpoint.

## Key Ideas and Takeaways

1. The paper introduces "Transformer-Within-Transformer" (TWT), a post-hoc method to streamline existing models.
2. TWT dynamically identifies redundant blocks of layers and fuses them into a single learned "surrogate" layer, bypassing unnecessary intermediate computational steps entirely.
3. Unlike simpler approximations, TWT retains a standard ViT layer structure for its surrogate, preserving the model's crucial ability to perform complex dynamic token-mixing.
4. By collapsing redundant phases into a single macro-step, TWT successfully halves the model's depth while remaining highly competitive on natural image classification tasks.
5. In specialized domains like histopathology, TWT not only matches the baseline model's performance but can actively improve upon it.






## Citation
{% raw %}
```
@inproceedings{Tomar2026,
  title     = {A Smaller Transformer in Your Transformer},
  author    = {Tomar, Dhananjay and Aasan, Marius and Kleppe, Andreas and Ramírez Rivera, Adín},
  booktitle = {Proceedings of the British Machine Vision Conference ({BMVC})},
  year      = {2026},
  publisher = {BMVA Press},
  doi       = {}
}
```
{% endraw %}
