---
layout: page
title: About me
---
![Personal Photo]({{ "/assets/photo.jpg" | absolute_url }})

## Interests
- Numerical Linear Algebra
- Numerical optimization algorithms for convex and nonconvex problems.
- On-line optimization
- Recommender systems with tabular data
- Software development: design principles, TDD and BDD, C++, C#, F#

## Projects
- [torchcurves](https://github.com/alexshtf/torchcurves) - Learnable parametric curves with PyTorch for continuous embeddings, shape-restricted models, or KANs. ([PyPi](https://pypi.org/project/torchcurves/), [Docs](https://torchcurves.readthedocs.io/en/stable/))
- [Proximal point with exponential losses](https://github.com/alexshtf/exp_prox_pt) - a tiny Python library containing an fast and numerically accurate PyTorch and NumPy implementations of the proximal operator of exponential loss functions (Poisson Regression, Tilted Loss, etc)
- [Incremental proximal point](https://github.com/alexshtf/inc_prox_pt) - a library of algorithms for building incremental proximal-point methods for machine learning.
- [TREM OPF Solver](https://github.com/alexshtf/trem_opf_solver) - A MATLAB solver for a class of optimal power flow problems using the Tree Reduction and Expansion Method. See paper below.
- [AutoDiff](https://github.com/alexshtf/autodiff) - a .NET library for automatically computing derivatives of mathematical functions.

## Publications
- **Alex Shtoff** TorchCurves: Differentiable Parametric Curves. _arXiv preprint arXiv:2611.14516 (2026)_ ([Preprint](https://arxiv.org/abs/2611.14516), [Code](https://github.com/alexshtf/torchcurves))
- **Alex Shtoff** The Spectral Neuron. _arXiv preprint arXiv:2608.08003 (2026)_ ([Preprint](https://arxiv.org/abs/2608.08003), [Code](https://github.com/alexshtf/spectral_neuron_paper))
- **Dan Greenstein, Elazar Gershuni, Ilan Ben-Bassat, Yaroslav Fyodorov, Ran Moshe, Fiana Raiber, Alex Shtoff, Oren Somekh, Nadav Hallak** A Stochastic Approach to the Subset Selection Problem via Mirror Descent. _The Thirteenth International Conference on Learning Representations (ICLR 2025)_ ([Paper](https://openreview.net/forum?id=5K0fmGnFqP))
- **Alex Shtoff, Elie Abboud, Rotem Stram, Oren Somekh** Function Basis Encoding of Numerical Features in Factorization Machines. _Transactions on Machine Learning Research (TMLR, 2024)_ ([Paper](https://openreview.net/pdf?id=M4222IBHsh), [Code](https://github.com/alexshtf/cont_features_paper))
- **Alex Shtoff, Michael Viderman, Naama Haramaty Krasne, Oren Somekh, Ariel Raviv, Tularam Ban** Low Rank Field-Weighted Factorization Machines for Low Latency Item Recommendation. _18th ACM Conference on Recommender Systems (RecSys 2024)_ ([Paper](https://github.com/michaelviderman/pytorch-fm/blob/dev/low_rank_fwfm___RecSys_2024__Camera_Ready_%20(1).pdf)), ([Code](https://github.com/michaelviderman/pytorch-fm/blob/dev/))
- **Rotem Stram, Rani Abboud, Alex Shtoff, Oren Somekh, Ariel Raviv, Yair Koren** [Mystique: A Budget Pacing System for Performance Optimization in Online Advertising](https://dl.acm.org/doi/10.1145/3589335.3648342). _Companion Proceedings of the ACM on Web Conference 2024 (WWW '24)_ ([Code](https://github.com/yahoo/BudgetPacingSimulation))
- **Alex Shtoff, Yohay Kaplan, Ariel Raviv** [Improving conversion rate prediction via self-supervised pre-training in online advertising](https://www.computer.org/csdl/proceedings-article/bigdata/2023/10386162/1TUOD56sBZ6). in 2023 IEEE International Conference on Big Data (BigData). doi: 10.1109/BigData59044.2023.10386162
- **Yohay Kaplan, Yair Koren, Alex Shtoff, Oren Somekh** Conversion-Based Dynamic-Creative-Optimization in Native Advertising. _2022 IEEE International Conference on Big Data (BigData)_ ([Preprint](https://arxiv.org/abs/2211.11524))
- **Alex Shtoff** [Efficient algorithms for implementing incremental proximal-point methods](https://link.springer.com/article/10.1007/s12532-024-00258-8). _Math. Prog. Comp. (2024)_ ([Preprint](https://arxiv.org/abs/2205.01457), [code](https://github.com/alexshtf/inc_prox_pt/tree/a826c7179a528757399e661c5619a68dad254711))
- **Alex Shtoff, Yair Koren** [Mitigating Divergence of Latent Factors via Dual Ascent for Low Latency Event Prediction Models](https://ieeexplore.ieee.org/document/9671859). _2021 IEEE International Conference on Big Data (Big Data), 2021, pp. 1940-1949_ ([Preprint](https://arxiv.org/abs/2111.07866))
- **Yohay Kaplan, Naama Krasne, Alex Shtoff, and Oren Somekh** [Unbiased Filtering of Accidental Clicks in Verizon Media Native Advertising](https://dl.acm.org/doi/10.1145/3459637.3481958). _Proceedings of the 30th ACM International Conference on Information & Knowledge Management, 3878–3887 (October 2021)_
- **Amir Beck, Yuval Beck, Yoash Levron, Alex Shtof, Luba Tetruashvili** [Globally solving a class of optimal power flow problems in radial networks by tree reduction](https://link.springer.com/article/10.1007/s10898-018-0652-z) _Journal of Global Optimization 72 (3), 373–402 (November 2018)_  
  ([paper]({{ "/assets/trem_jogo.pdf" | absolute_url }}), [software](https://github.com/alexshtf/trem_opf_solver))
- **Alex Shtof, Alexander Agathos, Yotam Gingold, Ariel Shamir, Daniel Cohen‐Or** [Geosemantic Snapping for Sketch‐Based Modeling](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.12044) _Computer Graphics Forum 32 (2pt2), 245-253 (May 2013)_  
  ([paper]({{ "/assets/geosemantic.pdf" | absolute_url }}), [paper supplemental]({{ "/assets/geosemantic_supplemental.pdf" | absolute_url }}), [video](https://www.youtube.com/watch?v=YsqdFFU6T2c))

## Academic service
- Reviewer, ICLR 2027
- Reviewer, NeurIPS 2026
- Reviewer, KDD 2025
- Area Chair, The Web Conference 2025
- Reviewer, ICLR 2025
- External Reviewer, RecSys 2024
- External Reviewer, SIGIR 2024
- External Reviewer, CIKM 2023

## Thesis
- [Optimal Power Flow in Networks with a Tree Topology]({{ "assets/thesis.pdf" | absolute_url }})

<iframe src="https://github.com/sponsors/alexshtf/card" title="Sponsor" height="225" width="600" style="border: 0;"></iframe>

## Links
- [StackOverflow profile](https://stackoverflow.com/users/532057/alex-shtof)
- [Math StackExchange profile](https://math.stackexchange.com/users/5073/alex-shtof)
