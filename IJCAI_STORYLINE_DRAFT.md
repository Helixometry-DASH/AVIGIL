# IJCAI Paper Storyline: ReBound (Zero-Shot Modality Interchangeability & Sub-Frame Localization)

---

## 1. Proposed Title Options
1. **ReBound: Real-Referenced Boundary Transfer for Sub-Frame Audio-Visual Deepfake Localization and Zero-Shot Modality Interchangeability** *(Recommended)*
2. **Breaking the Quantization Wall: Continuous Sub-Frame Regression and Cross-Modal Forgery Transfer in Audio-Visual Deepfakes**

---

## 2. Abstract (Mapped to Your Template `#1–#14`)

> *(Template #2, #10)* As multimodal generative systems become increasingly sophisticated—ranging from GAN-based face swapping to expressive neural voice conversion—temporal deepfake localization has emerged as an essential forensic tool for verifying the integrity of digital media. *(Template #4, #7)* Getting fine-grained, sub-frame temporal boundaries across audio-visual streams has non-trivial challenges: traditional localization is performed on coarse, discrete frame grids (e.g., 40ms at 25 fps or 250ms in MLLM-based decoders), lacking continuous temporal coherence and obscuring millisecond splice boundaries. *(Template #5, #8)* Furthermore, existing multimodal baselines rely on dense bidirectional cross-attention that entangles modality-specific generator artifacts, failing catastrophically under **Zero-Shot Modality Interchangeability (ZSMI)**—training exclusively on audio forgeries ($A \to A$) or visual forgeries ($V \to V$) and testing on the unseen modality ($A \to V$ or $V \to A$).
>
> *(Template #3, #11)* To address these problems, we propose **ReBound**, a continuous-time real-referenced framework that models genuine multivariate audio-visual speech dynamics rather than memorizing source forgery flaws. *(Template #1, #6)* Specifically, ReBound introduces: (i) a lightweight neural sub-frame offset regression head ($b_t = t + \Delta t \cdot a \tanh(u_t)$) that eliminates discrete quantization errors; (ii) a **Real-Referenced Canonical Correlation Analysis (CCA)** bottleneck paired with conditional normalizing flows and multi-scale directional Maximum Mean Discrepancy (MMD) kernels (80–320ms) to detect cross-modal desynchronization without target forgery labels; and (iii) a decoupled **Mixture-of-Experts (MoE) Router** with Extreme Value Theory (EVT) genuine-tail calibration and deduplicated proposal fusion (**ReBound-Fuse**).
>
> *(Template #12, #13, #14, #9)* We run a thorough and comprehensive set of experiments across **354,558 evaluated clips** spanning **LAV-DF**, **DDL-AV**, and **ArEnAV** (plus ongoing 1.14M-clip **AV-Deepfake1M**), and show that ReBound outperforms state-of-the-art baselines (**AVIGIL** and **AV-FABLE**) by up to **+69.26% AP@95** on seen visual localization (`88.66%` vs. `19.40%`), achieves **100.00% dual-forgery modality attribution** (eliminating `-21.9%` to `-44.4%` cross-talk collapse), and establishes **8–10$\times$ gains** on unseen $V \to A$ transfer (`31.56%` AP@50 on LAV-DF; `19.62%` on DDL-AV). Finally, our cross-lingual findings validate a fundamental physical asymmetry ($V \to A \gg A \to V$) and reveal how internal Arabic pharyngeal articulation bounds optical transfer precision.

---

## 3. Introduction (Mapped to Your Template `#1–#29` + Verified Citations)

### Paragraph 1: Motivation & Problem Emergence *(Templates #6, #11, #3, #7)*
*(Template #11)* The advent of multimodal generative AI has facilitated the production, editing, and sharing of hyper-realistic synthetic speech and facial video at an unprecedented level [Cai et al., 2023; Cai et al., 2024]. *(Template #6a)* In real-world misinformation, malicious actors rarely synthesize entire recordings from scratch; instead, they selectively splice brief fake audio or video segments into authentic footage, making it of utmost importance to localize exact tampered timestamps rather than merely issuing binary clip-level labels [Cai et al., 2022; Zhang et al., 2023]. *(Template #3, #7)* Accordingly, known forensic practice requires automated temporal deepfake localization (TFL) systems to pinpoint exact manipulation intervals and attribute which modality (audio, visual, or both) was corrupted so human analysts can audit evidentiary alerts [Zhang et al., 2023].

### Paragraph 2: The Three Structural Gaps *(Templates #4, #5, #14, #16, #22)*
*(Template #4, #5)* Currently, there are two schools of thought in audio-visual TFL—unimodal artifact detectors such as AASIST [Jung et al., 2022] and dense multimodal fusion transformers such as BA-TFD [Cai et al., 2023] and UMMAFormer [Zhang et al., 2023]—yet few tools fill the gap between continuous millisecond boundary precision and zero-shot cross-modal generalization. *(Template #18, #24)* We identify three fundamental limitations, the reasons for which are threefold:
1. **The Discrete Frame Quantization Wall:** Almost all visual and MLLM-based localizers quantize video timelines onto coarse discrete grids (e.g., 40ms at 25 fps in VideoMAEv2 [Wang et al., 2023] and AVIGIL, or 250ms in Qwen3-Omni-based AV-FABLE). Under strict forensic overlap ($\text{IoU} \ge 0.95$), a single 40ms boundary error on a 0.5s splice mathematically forces $\text{IoU} < 0.95$, collapsing AP@95 to `19.40%` (AVIGIL) and `0.08%` (AV-FABLE) on LAV-DF.
2. **Manipulation Manifold Entanglement:** *(Template #18)* In the context of our work, *manipulation manifold entanglement* characterizes how dense bidirectional cross-attention merges audio and visual streams into shared tensors. When both modalities are forged simultaneously, cross-talk interference degrades modality attribution accuracy by `21.90%` on LAV-DF and `44.40%` on DDL-AV.
3. **Failure Under Zero-Shot Modality Interchangeability (ZSMI):** *(Template #14)* Unavailability of target-modality forgery labels for emerging generators makes zero-shot transfer critical. *(Template #16, #22)* However, existing baselines memorize source generator flaws rather than modeling genuine speech-vision distributions; consequently, when trained solely on visual fakes ($V \to V$) and tested on unseen audio fakes ($V \to A$), prior methods suffer total collapse (`0.00%` on DDL-AV, `3.80%` on LAV-DF). Furthermore, major linguistic differences exist between English benchmarks (LAV-DF [Cai et al., 2022], DDL-AV, AV-Deepfake1M [Cai et al., 2024]) and multilingual code-switching datasets such as Arabic-English ArEnAV [Kuckreja et al., 2026], where deep pharyngeal phonemes occur without visible lip movement.

### Paragraph 3: The Real-Referenced Hypothesis *(Templates #8, #15, #23, #27, #29)*
*(Template #8, #15)* Paradoxically, even when confronted with an unseen synthesis algorithm, authentic human speech exhibits tight statistical coupling between acoustic formants and lip kinematics (e.g., AV-HuBERT [Shi et al., 2022]). We finesse the unavailability of target-modality forgery labels by treating unseen manipulations as **temporal departures from a genuine conditional manifold** ($\mathcal{M}_{\text{real}}$). *(Template #23, #27)* Based on this analysis, we propose **ReBound**, which orchestrates decoupled unimodal experts alongside a genuine-only Canonical Correlation Analysis (CCA) [Hotelling, 1936] and normalizing-flow reference bottleneck, feeding a 12-layer shared boundary transformer. *(Template #29)* Co-designed with this architecture, we derive a multi-scale directional Maximum Mean Discrepancy (MMD) [Gretton et al., 2012] criterion (80–320ms) and an Extreme Value Theory (EVT) genuine-tail calibration rule, alongside a deduplicated proposal fusion strategy (**ReBound-Fuse**) under Hard-NMS.

### Paragraph 4: Empirical Validation Across 4 Benchmarks *(Templates #21, #28)*
*(Template #28)* Extensive experiments across **LAV-DF** (`52,924` clips), **DDL-AV** (`224,498` clips), and **ArEnAV** (`77,136` clips)—plus large-scale evaluation on **AV-Deepfake1M** (`1,146,760` clips)—demonstrate that ReBound improves strict `V→V` AP@95 by **+69.26%** on LAV-DF (`88.66%` vs. `19.40%` AVIGIL and `0.08%` AV-FABLE) and **+34.14%** on DDL-AV (`42.85%` vs. `8.71%`). Under unseen $V \to A$ transfer, ReBound achieves **31.56% AP@50** on LAV-DF (`8x` over AVIGIL), **19.62% AP@50** on DDL-AV (`+3.46%` via deduplicated ReBound-Fuse), and **23.60% AP@50** on ArEnAV, while maintaining **100.00% dual-forgery modality accuracy**. *(Template #21)* From a practical perspective, the sub-frame offset head adds only `1,280` parameters (`<0.002M`), offering strong generality and efficiency.

### Paragraph 5: Contributions List *(Template #20)*
*(Template #20)* The contributions of this paper are highlighted as below:
1. **Zero-Shot Modality Interchangeability (ZSMI) Formulation:** We formalize cross-modal temporal forgery transfer ($V \to A$, $A \to V$) across three large-scale benchmarks and uncover a fundamental physical asymmetry ($V \to A \gg A \to V$) and linguistic pharyngeal bound.
2. **Sub-Frame Continuous Boundary Regression:** We resolve the 40ms/250ms discrete quantization wall via continuous offset regression ($b_t = t + \Delta t \cdot a \tanh u_t$), boosting `V→V` AP@95 by up to `+69.26%` (`+88.58%` over AV-FABLE).
3. **Real-Referenced CCA + Directional MMD + EVT Calibration:** We model genuine-only audio-visual predictability to achieve `8–10x` unseen cross-modal transfer without target forgery labels.
4. **Decoupled MoE Router & ReBound-Fuse:** We eliminate dual-forgery cross-talk (`100.00%` modality attribution) and resolve Hard-NMS slot dilution (`+2.81%` AP@95 on DDL-AV $V \to A$).

---

## 4. Verified BibTeX References

```bibtex
@inproceedings{cai2022you,
  title={Do You Really Mean That? Content Driven Audio-Visual Deepfake Dataset and Multimodal Method for Temporal Forgery Localization},
  author={Cai, Zhixi and Stefanov, Kalin and Dhall, Abhinav and Hayat, Munawar},
  booktitle={DICTA},
  year={2022}
}

@article{cai2023glitch,
  title={Glitch in the Matrix: A Large Scale Benchmark for Content Driven Audio-Visual Forgery Detection and Localization},
  author={Cai, Zhixi and Ghosh, Shreya and Dhall, Abhinav and Gedeon, Tom and Stefanov, Kalin and Hayat, Munawar},
  journal={CVIU},
  volume={235},
  pages={103780},
  year={2023}
}

@inproceedings{zhang2023ummaformer,
  title={UMMAFormer: A Universal Multimodal-adaptive Transformer Framework for Temporal Forgery Localization},
  author={Zhang, Rui and Wang, Hongxia and Du, Mingshan and Liu, Hanqing and Zhou, Yang},
  booktitle={ACM MM},
  year={2023}
}

@inproceedings{cai2024avdeepfake1m,
  title={AV-Deepfake1M: A Large-Scale LLM-Driven Audio-Visual Deepfake Dataset},
  author={Cai, Zhixi and Ghosh, Shreya and Adatia, Aman Pankaj and Hayat, Munawar and Dhall, Abhinav and Gedeon, Tom and Stefanov, Kalin},
  booktitle={ACM MM},
  year={2024}
}

@inproceedings{kuckreja2026tell,
  title={Tell me Habibi, is it Real or Fake?},
  author={Kuckreja, Kartik and Gupta, Parul and Hamed, Injy and Solorio, Thamar and Khan, Muhammad Haris and Dhall, Abhinav},
  booktitle={ICLR},
  year={2026}
}

@inproceedings{jung2022aasist,
  title={AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks},
  author={Jung, Jee-weon and Heo, Hee-Soo and Tak, Hemlata and Shim, Hye-jin and Chung, Joon Son and Lee, Bong-Jin and Yu, Ha-Jin and Evans, Nicholas},
  booktitle={ICASSP},
  year={2022}
}

@inproceedings{shi2022avhubert,
  title={Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction},
  author={Shi, Bowen and Hsu, Wei-Ning and Lakhotia, Kushal and Mohamed, Abdelrahman},
  booktitle={ICLR},
  year={2022}
}

@inproceedings{wang2023videomaev2,
  title={VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking},
  author={Wang, Limin and Huang, Bingkun and Zhao, Zhiyu and Tong, Zhan and He, Yinan and Wang, Yi and Wang, Yali and Qiao, Yu},
  booktitle={CVPR},
  year={2023}
}

@article{hotelling1936relations,
  title={Relations Between Two Sets of Variates},
  author={Hotelling, Harold},
  journal={Biometrika},
  volume={28},
  number={3/4},
  pages={321--377},
  year={1936}
}

@article{gretton2012kernel,
  title={A Kernel Two-Sample Test},
  author={Gretton, Arthur and Borgwardt, Karsten M. and Rasch, Malte J. and Sch{\"o}lkopf, Bernhard and Smola, Alexander},
  journal={JMLR},
  volume={13},
  pages={723--773},
  year={2012}
}
```
