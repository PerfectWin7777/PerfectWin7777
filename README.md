# Tony Winter

**Geologist and machine learning developer in Douala, Cameroon.** I build models and software that turn maps, terrain and rocks into data a geologist can check.

I hold a Master's degree in petrology and structural geology from the University of Douala, where I studied the morphotectonics of the Bafia area. I am open to **PhD opportunities in AI for the geosciences**: tectonics, geomorphology and mineral resource exploration.

## Research

### [GeoRas2Vec](https://github.com/PerfectWin7777/georas2vec): scanned geological maps to GIS layers

![A scanned geological map, the official vector map, and the GeoRas2Vec output](assets/georas2vec-real-scan.png)

Give it a scan, get a GeoPackage with units, faults and unit names. On 78 USGS map tiles never seen in training, it recovers 93.4% of large units and 78.7% of small ones (IoU ≥ 0.5), with a fault F1 of 0.78. Detailed maps from other series are still harder, and the repository reports those results too.

[Code](https://github.com/PerfectWin7777/georas2vec) · [Model](https://huggingface.co/PerfectWin/georas2vec-model) · [Dataset, 6,600 tiles](https://huggingface.co/datasets/PerfectWin/georas2vec)

### PaleoTerrace: river terraces from a 30 m elevation model

Maps active floodplains and alluvial terraces. On the Moselle valley, never seen in training, floodplain IoU is 0.62, against 0.39 for a tuned threshold method. High, dissected terraces are still often missed.

[Results](https://huggingface.co/spaces/PerfectWin/paleoterrace) (in French) · [Model](https://huggingface.co/PerfectWin/paleoterrace-unet) · [Synthetic dataset](https://huggingface.co/datasets/PerfectWin/paleoterrace-synthetic-v0.2)

### [U-FNO reproduction](https://github.com/PerfectWin7777/ufno-co2-reproduction): CO₂ storage *(in progress)*

A tested PyTorch reimplementation of [Wen et al. (2022)](https://arxiv.org/abs/2109.03697), which predicts how a CO₂ plume and its pressure spread underground. The network matches the authors' code output for the same weights. My own training results are not published yet.

## Open-source tools

| Tool | What it does | Get it |
|---|---|---|
| [RockTranslate](https://github.com/PerfectWin7777/RockTranslate) | Translates scientific PDFs and keeps equations, columns, tables and figures in place | [PyPI](https://pypi.org/project/rocktranslate/) · [Website](https://perfectwin7777.github.io/RockTranslate/) |
| [RockCompass](https://github.com/PerfectWin7777/rockcompass) | Draws exact scientific figures from a short JSON description, with 38 tools from geology to circuits | [PyPI](https://pypi.org/project/rockcompass/) |
| [RockMorph](https://github.com/PerfectWin7777/RockMorph) | Geomorphology inside QGIS: terrain, rivers, 60 published morphometric indices, 3D (experimental) | [Source](https://github.com/PerfectWin7777/RockMorph) |

## Company

I founded [ArkheOx](https://arkheox.com), which makes software, AI models and a data catalogue for the Earth sciences. It is in public beta.

I have also taught mathematics, physics and civil engineering in Douala schools since 2021.

## Contact

[Hugging Face](https://huggingface.co/PerfectWin) · [arkheox.com](https://arkheox.com)
