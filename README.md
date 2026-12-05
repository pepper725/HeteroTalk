<div align="center">

**AAAI 2027**

<h1>HeteroTalk</h1>

**Heterogeneity-Matched Motion Representation with Prototype-Space Policy Refinement for Speech-Driven 3D Facial Animation**

**Jin‘ang Han\***, **Xiangyue Zhang\***, **Zhigang Tu†**  
Wuhan University

[**Project page**](https://pepper725.github.io/HeteroTalk/) · [**Demo**](https://pepper725.github.io/HeteroTalk/#demo) · [**Results**](https://pepper725.github.io/HeteroTalk/#results) · [**BibTeX**](https://pepper725.github.io/HeteroTalk/#citation)

</div>

<p align="center">
  <a href="https://pepper725.github.io/HeteroTalk/"><img src="heterotalk-overview.webp" width="48%" align="top" alt="HeteroTalk motion representation and policy refinement overview"></a>
  <a href="https://pepper725.github.io/HeteroTalk/biwi-motivation.1ab3d3017e59.png"><img src="https://pepper725.github.io/HeteroTalk/biwi-motivation.1ab3d3017e59.png" width="48%" align="top" alt="BIWI Test-A scatter plot comparing lip vertex error and facial dynamics deviation for 11 methods"></a>
</p>

HeteroTalk uses continuous representations for lip and jaw motion and discrete prototypes for the rest of the face. Training refines how these prototypes are selected while keeping generation deterministic at test time.

The paper PDF is forthcoming. The BIWI and VOCASET checkpoints are currently private on ModelScope.

## Quick start

The reference environment uses Python 3.8 and PyTorch 2.4.1 with CUDA. The first run downloads the XLSR audio configuration.

```bash
python3 -m pip install -r requirements.txt
```

Place the prepared dataset and checkpoint under the repository root. Each dataset directory should contain `templates.pkl` and a `wav/` directory with the original recording names. [Data access](#data-access) · [Checkpoint filenames and checksums](checkpoint_manifest.json)

| Dataset | Dataset directory | Checkpoint |
| --- | --- | --- |
| BIWI | `data/BIWI/` | `checkpoints/heterotalk-biwi.pt` |
| VOCASET | `data/vocaset/` | `checkpoints/heterotalk-vocaset.pt` |

Run the test split for your dataset.

```bash
python3 infer.py --dataset biwi
python3 infer.py --dataset vocaset
```

BIWI Test-A uses each speaker's own motion style for its 24 recordings (25 fps). VOCASET test-other uses eight training-speaker styles for each of its 40 recordings (30 fps). The script reports how many test recordings it found and saves each mesh sequence to `outputs/<dataset>/<clip>_condition_<style>.npy`.

## Evaluation

After generating the test predictions, run the evaluation for your dataset.

```bash
python3 eval.py --dataset biwi
python3 eval.py --dataset vocaset
```

Place the ground-truth mesh sequences in `vertices_npy/<clip>.npy` alongside each dataset's `templates.pkl`. BIWI uses the `regions/lve.txt` and `regions/fdd.txt` masks. VOCASET uses `FLAME_masks.pkl` (lips for LVE, forehead and eye region for FDD) or the corresponding region text files. The evaluator downsamples the original 60 fps VOCASET meshes to 30 fps. Pass `--gt-fps 30` for ground truth already at 30 fps. [BIWI evaluation masks](https://github.com/Doubiiu/CodeTalker/tree/1b7cb95a637bda670bd39369bae1bf10299b5339/BIWI/regions) · [FLAME vertex masks](https://flame.is.tue.mpg.de/download.php)

The evaluator reports LVE (maximum squared lip-vertex error per frame), MOD (opening-distance error over five lip pairs), and signed FDD (ground-truth minus predicted upper-face dynamics) on the scale used in Table 1. It scores the overlapping frames, averages styles within each recording, then averages recordings. [StreamingTalker evaluation protocol](https://github.com/zju3dv/StreamingTalker/blob/1f6452752dbd6c11f4bb1e94982e000e68d8f76d/algorithms/models/diff_ar.py#L166-L291)

## Data access

- **BIWI (B3D(AC)²).** Request research access from ETH Zürich by emailing the signed data agreement to `biwiadm@vision.ee.ethz.ch`. Use the registered neutral meshes in `rigid_scans/`. The reference preprocessing produces `BIWI/templates.pkl` and places extracted audio in `BIWI/wav/`. [ETH Zürich dataset](https://data.vision.ee.ethz.ch/cvl/datasets/b3dac2.en.html) · [Data agreement](https://data.vision.ee.ethz.ch/cvl/datasets/B3DAC2/CorpusEULA.pdf) · [BIWI preprocessing](https://github.com/Doubiiu/CodeTalker/tree/main/BIWI)
- **VOCASET.** Register with MPI-IS, accept the dataset license, and download VOCASET. Place `templates.pkl`, `data_verts.npy`, `raw_audio_fixed.pkl`, and `subj_seq_to_idx.pkl` together for the reference preprocessing. It extracts the recordings into `wav/`. [Official download](https://voca.is.tue.mpg.de/download.php) · [Dataset license](https://voca.is.tue.mpg.de/license.html) · [VOCASET preprocessing](https://github.com/Doubiiu/CodeTalker#vocaset)

## Acknowledgments

The code builds on CodeTalker, FaceFormer, MoMask, and Hugging Face Transformers. [Third-party licenses](THIRD_PARTY_LICENSE.txt)

\* Equal contribution. † Corresponding author.
