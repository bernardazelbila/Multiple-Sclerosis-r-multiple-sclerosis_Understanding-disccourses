# LDA Analysis of Multiple-Sclerosis Treatment Discourse

This repository contains the Python analysis script used to examine thematic
patterns in Reddit discussions of multiple-sclerosis treatments and associated
side effects.

## Analytical workflow

The script:

- preprocesses Reddit text using spaCy lemmatisation;
- creates a Gensim dictionary and bag-of-words corpus;
- evaluates LDA models with 2–15 topics using `c_v` coherence and log perplexity;
- trains the final LDA model using the selected value of K;
- extracts topic keywords, topic–word probabilities, and keyword weights;
- assigns a dominant topic to each post or comment;
- compares topic distributions across treatment categories;
- conducts chi-square, residual, pairwise, and topic-specific analyses; and
- extracts representative excerpts for qualitative interpretation.

## Input data

The script expects an Excel workbook containing, at minimum:

- `selftext`
- `Treatment category`

The current script retains the original absolute file paths used in the study.
Before running it on another computer, update the input and output paths to
match the local directory structure. Changing file paths does not alter the
analytical parameters.

The raw Reddit corpus is not included in this repository.

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Running the analysis

```bash
python lda_ms_treatment_analysis.py
```

NLTK English stop words are downloaded automatically when the script runs.

## Reproducibility settings

The LDA models use the following fixed settings:

- candidate topics: `K = 2–15`
- random seed: `42`
- candidate-model passes: `10`
- candidate-model iterations: `100`
- final-model passes: `20`
- final-model iterations: `200`
- `alpha="auto"`
- `eta="auto"`
- dictionary filtering: `no_below=5`, `no_above=0.5`

## Main outputs

The script produces:

- model-selection coherence and log-perplexity plots;
- top-keyword probability plots;
- topic-specific keyword-weight plots;
- topic frequency and percentage plots;
- topic-by-treatment contingency tables;
- expected counts and standardised residuals;
- chi-square and Cramér's V results;
- pairwise and topic-specific tests; and
- representative topic excerpts.

## Code-preservation note

The repository version preserves the analytical logic, parameter values,
variable names, calculations, and output procedures of the study script. Only
documentation and formatting were improved. One typographical syntax error was
corrected:

```python
youpairwise_df[...]  # malformed original line
pairwise_df[...]     # intended DataFrame created immediately above
```

This correction enables the intended Bonferroni-adjustment code to execute and
does not change the specified analysis.

## Data ethics

Before depositing data or excerpts publicly, ensure that the repository does
not contain usernames, identifying metadata, or text that could expose Reddit
users. Follow the data-sharing conditions and ethical safeguards described in
the associated manuscript.
