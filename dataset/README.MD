## 📁 Dataset Directory Description (English)

This directory contains **datasets used for experiments in our project**, including **model evaluation and result reproduction**.

### 📌 File Details

1. **Files prefixed with `gt_`**  
   - These are **preprocessed and formatted datasets**, which can be **directly used by the code**.  
   - Specifically:
     - `gt_LongMTplus.json` 👉 corresponds to the **LongMT++ dataset**
     - Other `gt_*.json` files 👉 correspond to **different splits of the Locomo dataset**

2. **Files without the `gt_` prefix**  
   - These follow the **original Locomo dataset format**  
   - They are mainly used for reference, preprocessing, or reproduction of the original pipeline 🔍

✨ Recommendation: For running experiments or reproducing results, please prioritize using datasets with the `gt_` prefix.
