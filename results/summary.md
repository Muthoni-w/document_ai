# Benchmark summary

Generated from `results/*.jsonl`. Hardware: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | 16 logical CPUs | 13.8 GB RAM | Windows-11-10.0.26200-SP0 | onnxruntime 1.32.0.

Images scored: 1950 (30 documents x up to 13 variants). Failed runs: 0.

CER/WER: edit distance over the whole page (lower is better). Word F1 ignores word order. Field accuracy: share of key values (amounts, IDs, dates, names, contacts) reproduced exactly. 95% confidence intervals bootstrap over documents.

## 1. Clean documents

|                       | CER              | WER   | Word F1   | Field acc.             | Median latency   | p95 latency   |
|:----------------------|:-----------------|:------|:----------|:-----------------------|:-----------------|:--------------|
| rapidocr              | 5.3% [2.6%-8.2%] | 13.9% | 89.8%     | 85.8% [79.2%-91.5%]    | 2.33s            | 4.05s         |
| rapidocr-en           | 4.8% [2.2%-7.8%] | 9.1%  | 93.0%     | 85.9% [79.1%-92.0%]    | 2.21s            | 4.21s         |
| rapidocr-v5           | 1.4% [0.3%-3.3%] | 2.8%  | 98.0%     | 94.8% [91.5%-97.6%]    | 1.95s            | 2.83s         |
| rapidocr-v5-nocls     | 0.2% [0.1%-0.3%] | 1.5%  | 98.8%     | 96.2% [93.1%-98.7%]    | 2.16s            | 2.94s         |
| gemini-3.1-flash-lite | 0.0% [0.0%-0.0%] | 0.0%  | 100.0%    | 100.0% [100.0%-100.0%] | 2.74s            | 4.34s         |

## 2. Clean documents by type

**CER**

| doc_type   | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| form       | 4.1%       | 4.0%          | 0.4%          | 0.4%                | 0.0%                    |
| invoice    | 2.4%       | 1.7%          | 1.5%          | 0.1%                | 0.0%                    |
| letter     | 9.5%       | 8.8%          | 2.2%          | 0.0%                | 0.0%                    |

**Field accuracy**

| doc_type   | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| form       | 67.7%      | 67.7%         | 89.2%         | 89.2%               | 100.0%                  |
| invoice    | 96.8%      | 98.5%         | 98.0%         | 99.3%               | 100.0%                  |
| letter     | 92.9%      | 91.4%         | 97.1%         | 100.0%              | 100.0%                  |

## 3. Field accuracy by field category (clean)

| category   | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| amount     | 100.0%     | 100.0%        | 100.0%        | 100.0%              | 100.0%                  |
| contact    | 76.0%      | 74.0%         | 86.0%         | 90.0%               | 100.0%                  |
| date       | 87.1%      | 88.6%         | 95.7%         | 98.6%               | 100.0%                  |
| id         | 84.0%      | 84.0%         | 90.0%         | 90.0%               | 100.0%                  |
| name/text  | 68.6%      | 70.0%         | 94.3%         | 94.3%               | 100.0%                  |

## 4. Robustness to degradation (all document types)

**CER**

|                        | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------------------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| clean                  | 5.3%       | 4.8%          | 1.4%          | 0.2%                | 0.0%                    |
| blur L1 (1 sigma px)   | 7.9%       | 4.8%          | 0.8%          | 0.2%                | 0.0%                    |
| blur L2 (1.8 sigma px) | 9.1%       | 3.2%          | 0.3%          | 0.2%                | 0.0%                    |
| blur L3 (2.6 sigma px) | 18.1%      | 14.3%         | 9.7%          | 4.6%                | 0.1%                    |
| lowres L1 (0.6 scale)  | 3.9%       | 2.2%          | 3.6%          | 0.5%                | 0.0%                    |
| lowres L2 (0.45 scale) | 5.2%       | 4.6%          | 1.8%          | 1.0%                | 0.0%                    |
| lowres L3 (0.3 scale)  | 9.5%       | 7.9%          | 7.4%          | 4.9%                | 0.0%                    |
| noise L1 (12 std)      | 4.9%       | 4.4%          | 1.9%          | 0.1%                | 0.0%                    |
| noise L2 (25 std)      | 5.2%       | 5.5%          | 3.9%          | 0.1%                | 0.0%                    |
| noise L3 (40 std)      | 4.2%       | 5.3%          | 4.5%          | 0.2%                | 0.0%                    |
| skew L1 (2 degrees)    | 13.1%      | 12.1%         | 14.5%         | 14.3%               | 0.0%                    |
| skew L2 (5 degrees)    | 36.3%      | 35.8%         | 36.6%         | 36.2%               | 2.1%                    |
| skew L3 (10 degrees)   | 44.7%      | 44.1%         | 42.4%         | 42.6%               | 6.7%                    |

**Field accuracy**

|                        | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------------------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| clean                  | 85.8%      | 85.9%         | 94.8%         | 96.2%               | 100.0%                  |
| blur L1 (1 sigma px)   | 74.2%      | 86.6%         | 97.0%         | 97.4%               | 100.0%                  |
| blur L2 (1.8 sigma px) | 63.0%      | 84.3%         | 97.9%         | 97.9%               | 99.7%                   |
| blur L3 (2.6 sigma px) | 50.4%      | 67.1%         | 82.5%         | 86.1%               | 98.7%                   |
| lowres L1 (0.6 scale)  | 83.5%      | 89.6%         | 94.1%         | 97.0%               | 100.0%                  |
| lowres L2 (0.45 scale) | 73.4%      | 84.3%         | 93.3%         | 94.0%               | 99.7%                   |
| lowres L3 (0.3 scale)  | 57.5%      | 62.6%         | 75.2%         | 77.4%               | 99.0%                   |
| noise L1 (12 std)      | 81.2%      | 85.5%         | 95.5%         | 97.7%               | 100.0%                  |
| noise L2 (25 std)      | 81.2%      | 81.8%         | 92.7%         | 97.4%               | 100.0%                  |
| noise L3 (40 std)      | 80.6%      | 80.1%         | 92.8%         | 97.4%               | 100.0%                  |
| skew L1 (2 degrees)    | 86.4%      | 87.1%         | 95.0%         | 95.7%               | 100.0%                  |
| skew L2 (5 degrees)    | 83.4%      | 86.1%         | 95.0%         | 95.9%               | 99.7%                   |
| skew L3 (10 degrees)   | 83.0%      | 87.6%         | 95.5%         | 96.0%               | 100.0%                  |

**Word F1 (order ignored)**

|                        | rapidocr   | rapidocr-en   | rapidocr-v5   | rapidocr-v5-nocls   | gemini-3.1-flash-lite   |
|:-----------------------|:-----------|:--------------|:--------------|:--------------------|:------------------------|
| clean                  | 89.8%      | 93.0%         | 98.0%         | 98.8%               | 100.0%                  |
| blur L1 (1 sigma px)   | 69.6%      | 94.0%         | 98.4%         | 98.8%               | 100.0%                  |
| blur L2 (1.8 sigma px) | 39.9%      | 82.3%         | 98.4%         | 98.4%               | 100.0%                  |
| blur L3 (2.6 sigma px) | 42.1%      | 69.5%         | 86.6%         | 91.9%               | 99.7%                   |
| lowres L1 (0.6 scale)  | 82.6%      | 95.3%         | 96.2%         | 98.1%               | 100.0%                  |
| lowres L2 (0.45 scale) | 85.2%      | 91.9%         | 96.7%         | 97.4%               | 100.0%                  |
| lowres L3 (0.3 scale)  | 73.1%      | 79.6%         | 81.9%         | 83.9%               | 99.7%                   |
| noise L1 (12 std)      | 83.6%      | 83.7%         | 97.9%         | 99.2%               | 100.0%                  |
| noise L2 (25 std)      | 83.2%      | 77.7%         | 96.9%         | 99.2%               | 100.0%                  |
| noise L3 (40 std)      | 85.4%      | 76.7%         | 96.3%         | 98.9%               | 100.0%                  |
| skew L1 (2 degrees)    | 87.9%      | 94.9%         | 98.2%         | 98.6%               | 100.0%                  |
| skew L2 (5 degrees)    | 87.8%      | 94.6%         | 98.2%         | 98.7%               | 100.0%                  |
| skew L3 (10 degrees)   | 86.9%      | 95.3%         | 98.2%         | 98.6%               | 100.0%                  |

## 5. Latency (seconds per page, after warm-up)

Median per degradation (low-res images are smaller, skewed images larger):

| degradation   |   rapidocr |   rapidocr-en |   rapidocr-v5 |   rapidocr-v5-nocls |   gemini-3.1-flash-lite |
|:--------------|-----------:|--------------:|--------------:|--------------------:|------------------------:|
| blur          |       2.2  |          2.19 |          1.83 |                2.03 |                    2.72 |
| clean         |       2.33 |          2.21 |          1.95 |                2.16 |                    2.74 |
| lowres        |       1.22 |          1.23 |          1.1  |                1.1  |                    2.33 |
| noise         |       2.23 |          2.26 |          1.89 |                2.08 |                    4.32 |
| skew          |       2.49 |          2.68 |          2.22 |                2.34 |                    2.86 |

Model load (cold start): rapidocr 0.40s, rapidocr-en 0.22s, rapidocr-v5 0.39s, rapidocr-v5-nocls 0.45s, gemini-3.1-flash-lite 1.70s

## 6. Cloud usage

|                                      | gemini-3.1-flash-lite   |
|:-------------------------------------|:------------------------|
| pages                                | 390                     |
| input tokens/page                    | 1157                    |
| output tokens/page                   | 252                     |
| thinking tokens (total)              | 0                       |
| total input tokens                   | 451380                  |
| total output tokens                  | 98137                   |
| upload KB/page                       | 1194                    |
| pages needing retry                  | 22                      |
| latency min / median / p95 / max (s) | 1.5 / 2.9 / 5.6 / 10.5  |
| cleanup changed output               | 0%                      |

Cost = input tokens x input price + output tokens x output price (take prices from Google's current Gemini API pricing page).

## Charts

![CER by degradation](fig_cer_by_degradation.png)

![Field accuracy by degradation](fig_fields_by_degradation.png)
