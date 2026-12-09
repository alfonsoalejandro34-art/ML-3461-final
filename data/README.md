# Data

**Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

- File: `online_shoppers_intention.csv` (12,330 sessions × 18 columns, ~1 MB, no missing values)
- Target: `Revenue` (TRUE = session ended in a purchase, ~15.5%)
- License: CC BY 4.0. The file is included in this repo with attribution below.

If the CSV is missing, download the zip from the link above (or run the snippet below) and put
`online_shoppers_intention.csv` in this `data/` folder.

```python
# optional: pip install ucimlrepo
from ucimlrepo import fetch_ucirepo
ds = fetch_ucirepo(id=468)
df = ds.data.features.join(ds.data.targets)
df.to_csv("data/online_shoppers_intention.csv", index=False)
```

**Citation:** Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Original paper: Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of
online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.
*Neural Computing and Applications*, 31, 6893–6908.
