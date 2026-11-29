# Project · Group the TV Shows for a Streaming Catalogue

**Total marks:** 100 · **One deliverable:** a single completed Google Colab notebook (`.ipynb`)

---

## Scenario
You have joined the catalogue team of a streaming service in the style of Netflix. Its **TV shows** are still an unsorted list of about 2,400 titles, and nobody has tagged them by hand. The head of the catalogue has three open questions.

1. **Do the TV shows fall into a few natural groups?** The team wants groups built only from numbers about each show, with no labels and no genre tags.
2. **How many groups make sense, and what are they?** The number of groups is a judgement. You must choose it, defend it, and name every group from its numbers.
3. **Can two methods agree, and what should the team trust?** The team wants to know which groups are solid, which are fuzzy, and what the groups can and cannot be used for.

You answer all three in one connected notebook. The groups are built from five columns: seasons, release year, age level, number of genres and number of countries. **You choose the number of groups.** Each Task uses only numbers computed in an earlier Task or in its own cells.

> The data is a public snapshot of a streaming catalogue . It lists what was available, not what anyone watched, and it is not what Netflix uses inside. Netflix is only the setting for the decisions.

---

## Submission guidelines (read first)
* Submit exactly **one file**: your completed notebook, with every cell run top to bottom and **all outputs visible**.
* **Textual deliverables only.** Your results are numbers printed by your code and sentences written by you. The dendrogram you draw is part of your working; no screenshots, PDFs, slides, videos or audio are required or accepted.
* **No paid or account-gated service is needed.** Use Google Colab and the free libraries pandas, NumPy, scikit-learn, SciPy and Matplotlib. Reference numbers in this brief were verified on pandas 2.2.3 and 3.0.5 with scikit-learn 1.6.1 and 1.9.1; any recent version in that range is fine.
* Library documentation may be consulted. **The code, the numbers and the written answers must be your own.** Copied or near-identical written answers are reported to the programme.
* **Reproducibility is graded.** Your notebook must run top to bottom on a fresh Colab runtime using only `netflix_titles.csv`. Wherever this brief names a seed or a setting, use exactly that value (`random_state=42`, `n_init=10`).
* **You choose k** (the number of groups) from **3, 4, 5 or 6**, and use the **same k in Tasks 2, 3 and 4**. Your numbers are graded against the reference for **your** k.
* **Pass bands.** Numbers marked *exact* must match exactly. Numbers with a tolerance are results from the pinned configuration in this brief. Group numbers are fixed by the `by_size` helper (0 is the largest group). If a number is outside its band, check your code first.

### Notebook layout (use the starter notebook)
The starter notebook has, for each Task, instructions, an empty code cell, a **RESULTS cell** and the **Answer cells**. Keep this order. Do not rename the RESULTS keys. Fill the RESULTS values with numbers your own code computed; the printed output above the cell must show the same numbers.

---

## Provided data
| File | Rows | What it is |
|---|---|---|
| `netflix_titles.csv` | 7,787 | The catalogue, 2,410 of them TV shows. You use the TV shows only |

Columns used: `type` (`TV Show` or `Movie`), `title`, `release_year`, `rating` (age rating, 2 TV shows have none), `duration` (for TV shows, text such as `4 Seasons`), `listed_in` (comma-separated genre tags) and `country` (comma-separated countries, 277 TV shows have none).

**Pinned definitions** (use exactly these):
```python
SEED = 42
FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]
level = {"TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,        # 0 = kids
         "PG": 1, "TV-PG": 1,                                           # 1 = parental guidance
         "PG-13": 2, "TV-14": 2,                                        # 2 = teens
         "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3}              # 3 = adults (not rated counts as adult)

def by_size(labels):
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values
```
* Keep `type == "TV Show"` and reset the index.
* `seasons` = the number in `duration`, as a float. `maturity` = `rating` mapped with `level`; drop shows with no rating, then reset the index.
* `n_genres` = commas in `listed_in` plus one. `n_countries` = commas in `country` plus one; a show with no country counts as **1**.
* Genre **tags** are never used to build the groups. The `"Kids' TV"` tag is used only afterwards, to help name the groups.
* All K-Means runs use `KMeans(n_clusters=..., n_init=10, random_state=42)`. Hierarchical clustering uses `method="ward"` / `linkage="ward"`.

---

## Task 1 · Prepare the TV shows (25 marks)
Turns the catalogue into a trustworthy table of five columns and shows why scaling is needed. Tasks 2 to 4 use the scaled table `X` you build here.

1. Read `netflix_titles.csv`. Keep the TV shows. Build `seasons`, `maturity`, `n_genres` and `n_countries` as defined above, drop shows with no age rating, and reset the index.
2. Run K-Means with **4 groups on the unscaled** five columns. Print the group centres and sizes.
3. Scale the five columns with `StandardScaler` and keep the scaled array as `X`.
4. Fill `results_1`. Write **Answer 1.7 and 1.8** (two to three sentences): which column is deciding the unscaled groups and why that is a problem, and how scaling fixes it.

**Reference numbers**
| Key in `results_1` | Reference | Tolerance |
|---|---|---|
| tv_shows / shows_kept | 2,410 / 2,408 | exact |
| seasons_median / seasons_max | 1.0 / 16.0 | exact |
| unscaled_group_sizes (4 groups, largest first) | 1,785; 518; 95; 10 | exact |
| scaled_means_all_zero / scaled_spreads_all_one | True / True | |

## Task 2 · Group the shows with K-Means (25 marks)
Chooses the number of groups, builds the groups and names them from their numbers.

1. Compute the **elbow table**: the inertia of K-Means on `X` for k = 1 to 8, rounded to whole numbers.
2. **Choose your k** (3, 4, 5 or 6). Fit K-Means on `X`. Number the groups with `by_size`.
3. Build the **profile table**: the average of each of the five columns per group (1 decimal) and the number of shows.
4. Only now use a tag: for each group, the share (%) of shows whose `listed_in` contains `"Kids' TV"`, to 1 decimal.
5. Fill `results_2`. Write **Answer 2.2** (is there a sharp corner, which k did you choose and why), **Answer 2.6** (a plain-language name for every group, with the numbers that justify it) and **Answer 2.8** (in your own words, how K-Means builds its groups; use the words "centre" and "nearest").

**Reference numbers**
| Key in `results_2` | Reference | Tolerance |
|---|---|---|
| elbow_inertia_k1_to_k8 | 12,040; 9,427; 7,980; 6,553; 5,586; 4,679; 4,260; 3,936 | ±1 each |
| chosen_k | 3, 4, 5 or 6 | |
| kmeans_group_sizes | see the table by k below | exact |
| group_profiles, kids_tag_pct_by_group | graded against the instructor reference for your k | ±0.1 (release year ±0.2) |

## Task 3 · Grow the groups step by step with hierarchical clustering (25 marks)
Builds the same kind of groups a second way and compares the two honestly.

1. Take `sample = shows.sample(40, random_state=42)` and use its rows of `X` (`X[sample.index]`).
2. Build the tree with `linkage(..., method="ward")`, draw the dendrogram, and record the **height of the last join**.
3. Cut the sample tree into **your k** groups with `fcluster(links, k, "maxclust")` and record the sizes, largest first.
4. On **all** shows, run `AgglomerativeClustering(n_clusters=k, linkage="ward")` on `X`. Number its groups with `by_size`.
5. Cross-tabulate the K-Means groups (rows) against the hierarchical groups (columns).
6. Fill `results_3`. Write **Answer 3.2** (what the height of a join and the highest join mean), **Answer 3.6** (one group both methods agree on and one where they disagree, with numbers from your own table) and **Answer 3.7** (in your own words, how hierarchical clustering builds groups step by step).

**Reference numbers**
| Key in `results_3` | Reference | Tolerance |
|---|---|---|
| last_join_height | 9.38 | ±0.02 |
| sample_cut_sizes / ward_group_sizes | see the table by k below | exact |
| cross_table | graded against the instructor reference for your k | exact |

## Task 4 · Recommendation for the catalogue team (25 marks)
Turns the groups into a decision, and states what they cannot support.

1. Run K-Means again with your k on the **four old columns only** (without `n_countries`, scaled the same way) and record the sizes, largest first. Fill `results_4`.
2. Write **Answer 4**, about 120 words. It must: name **one use** tied to **one specific group**; name **one thing the groups cannot tell the team**; back a point with a **number from your own output**; say whether adding `n_countries` **changed the groups**, using the sizes from your own output; and say how **sharp or fuzzy** the groups are (the elbow, the disagreement between the methods, or both). Do not claim that Netflix uses these groups or that they are the true categories.

**Reference numbers**
| Key in `results_4` | Reference | Tolerance |
|---|---|---|
| kmeans_sizes_without_n_countries | see the table by k below | exact |

### Reference by k
| k | K-Means sizes | Sample cut (40 shows) | Ward sizes (all shows) | K-Means sizes without `n_countries` |
|---|---|---|---|---|
| 3 | 1,602; 643; 163 | 24; 11; 5 | 1,167; 1,009; 232 | 1,614; 629; 165 |
| 4 | 1,586; 596; 160; 66 | 19; 11; 5; 5 | 1,167; 1,009; 167; 65 | 1,594; 593; 162; 59 |
| 5 | 1,060; 603; 530; 149; 66 | 19; 10; 5; 5; 1 | 1,167; 585; 424; 167; 65 | 1,080; 602; 536; 133; 57 |
| 6 | 1,059; 592; 511; 137; 66; 43 | 19; 10; 5; 3; 2; 1 | 1,167; 585; 424; 140; 65; 27 | 602; 594; 536; 487; 133; 56 |

---

## Marks
| Task | Marks |
|---|---|
| 1 · Prepare the TV shows | 25 |
| 2 · Group the shows with K-Means | 25 |
| 3 · Grow the groups step by step with hierarchical clustering | 25 |
| 4 · Recommendation for the catalogue team | 25 |
| **Total** | **100** |

Each task is graded line by line on three things: numbers that match the reference and your own output; written answers that explain the idea correctly in your own words; and consistency between your code, your numbers and your written answers. A line is awarded in full or not at all.

## Submission
Submit one file: your completed notebook, run top to bottom, with all outputs visible and every RESULTS cell and Answer cell filled. It must contain: Task 1 to 4 code, the dendrogram, the four RESULTS cells, and the written answers 1.7 and 1.8, 2.2, 2.6, 2.8, 3.2, 3.6, 3.7 and 4.
