# Data

`track-a.csv` is the English training set of **SemEval-2025 Task 11, Track A
(multi-label emotion detection)**, part of the BRIGHTER collection.

| | |
|---|---|
| Rows | 2,768 short English texts (first-person narrative sentences) |
| Columns | `id`, `text`, `anger`, `fear`, `joy`, `sadness`, `surprise` |
| Labels | binary (1 = the emotion is perceived in the text); several can be 1 at once |
| Source | [SemEval-2025 Task 11](https://github.com/emotion-analysis-project/SemEval2025-Task11) · [BRIGHTER on Hugging Face](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on the dataset card. The organisers ask that the data be used for research purposes. |

## Changes from the copy used in the course

The course copy of the file had been opened in a spreadsheet, and a few
analysis notes ended up in otherwise empty columns 8–16 of rows 3–5
(label totals and percentages). Those cells are not data. The file in this
folder keeps only the seven columns above; no text or label was changed.
`emotion_detection.data.load_dataset` also selects these columns explicitly,
so it works with the original file as well.

## Label statistics

| Emotion | Texts | Share |
|---|---:|---:|
| fear | 1,611 | 58.2 % |
| sadness | 878 | 31.7 % |
| surprise | 839 | 30.3 % |
| joy | 674 | 24.4 % |
| anger | 333 | 12.0 % |

* Average number of emotions per text (label cardinality): **1.57**
* 239 texts (8.6 %) have no emotion, 1,141 have one, 1,388 have two or more
* The task description mentions a sixth emotion, *disgust*, but the English Track A data has no such column

Run `python -m emotion_detection.eda` to regenerate the full statistics
(`results/dataset_stats.json`) and figures.

## Citation

```bibtex
@inproceedings{muhammad-etal-2025-semeval,
  title     = {{S}em{E}val-2025 Task 11: Bridging the Gap in Text-Based Emotion Detection},
  author    = {Muhammad, Shamsuddeen Hassan and Ousidhoum, Nedjma and Abdulmumin, Idris and
               Yimam, Seid Muhie and Wahle, Jan Philip and Ruas, Terry and others},
  booktitle = {Proceedings of the 19th International Workshop on Semantic Evaluation (SemEval-2025)},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.semeval-1.327/}
}
```
