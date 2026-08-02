#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Latent Dirichlet Allocation analysis of multiple-sclerosis treatment discourse.

This script performs the complete analytical workflow used in the study,
including:

1. Loading Reddit posts and comments from an Excel workbook.
2. Preprocessing text with spaCy lemmatisation and custom stop words.
3. Creating the Gensim dictionary and bag-of-words corpus.
4. Evaluating candidate LDA models for K = 2–15 using c_v coherence
   and log perplexity.
5. Training the final LDA model using the selected number of topics.
6. Extracting and plotting topic–word probabilities and keyword weights.
7. Assigning a dominant topic to each document.
8. Comparing dominant-topic distributions across treatment categories.
9. Conducting chi-square, residual, pairwise, and topic-specific analyses.
10. Extracting representative excerpts for qualitative interpretation.

Analytical parameters, variable names, calculations, and output procedures have
been preserved from the study script. File paths remain unchanged and should be
updated locally only when the script is run on another computer.

Author: Bernard Ayine
Created: 4 May 2026
"""

# ================================
# 1. IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import gensim
from gensim import corpora
from gensim.models import CoherenceModel
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')

# ================================
# 2. LOAD DATA
# ================================
file_path = "/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/Real Data1.xlsx"

df = pd.read_excel(file_path)

# Keep only relevant column
texts = df['selftext'].dropna().astype(str)


# ================================
# 3. PREPROCESSING WITH SPACY LEMMATIZATION
# ================================
import spacy

# First install if needed:
# pip install spacy
# python -m spacy download en_core_web_sm

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

custom_stopwords = {
    "ms", "multiple", "sclerosis", "reddit", "subreddit",
    "post", "comment", "feel", "like", "get", "know",
    "would", "could", "also", "really"
}

stop_words = set(stopwords.words("english")).union(custom_stopwords)

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    doc = nlp(text)

    tokens = [
        token.lemma_
        for token in doc
        if token.lemma_ not in stop_words
        and not token.is_stop
        and not token.is_punct
        and not token.is_space
        and token.is_alpha
        and len(token.lemma_) > 2
    ]

    return tokens

processed_texts = [preprocess(text) for text in texts]

# ================================
# 4. CREATE DICTIONARY & CORPUS
# ================================
dictionary = corpora.Dictionary(processed_texts)

# Remove extremes
dictionary.filter_extremes(no_below=5, no_above=0.5)

corpus = [dictionary.doc2bow(text) for text in processed_texts]

# ================================
# 5. FIND OPTIMAL K USING COHERENCE AND PERPLEXITY
# ================================

coherence_scores = []
perplexity_scores = []
model_results = []

k_values = range(2, 16)

for k in k_values:
    lda_model_k = gensim.models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=42,
        passes=10,
        iterations=100,
        alpha="auto",
        eta="auto"
    )

    # Coherence score: higher values indicate more interpretable topics
    coherence_model = CoherenceModel(
        model=lda_model_k,
        texts=processed_texts,
        dictionary=dictionary,
        coherence="c_v"
    )

    coherence_score = coherence_model.get_coherence()

    # Log perplexity: higher/less negative values indicate better model fit
    log_perplexity = lda_model_k.log_perplexity(corpus)

    coherence_scores.append(coherence_score)
    perplexity_scores.append(log_perplexity)

    model_results.append({
        "K": k,
        "Coherence Score": coherence_score,
        "Log Perplexity": log_perplexity
    })

# Convert results to dataframe
model_selection_df = pd.DataFrame(model_results)

print("\nModel selection results:")
print(model_selection_df)


# ================================
# 6. PLOT COHERENCE SCORES
# ================================

plt.figure(figsize=(10, 6))
plt.plot(k_values, coherence_scores, marker="o")
plt.xlabel("Number of Topics (K)")
plt.ylabel("Coherence Score")
plt.title("Coherence Scores Across Different Numbers of Topics")
plt.xticks(k_values)
plt.tight_layout()
plt.show()


# ================================
# 7. PLOT LOG PERPLEXITY SCORES
# ================================

plt.figure(figsize=(10, 6))
plt.plot(k_values, perplexity_scores, marker="o")
plt.xlabel("Number of Topics (K)")
plt.ylabel("Log Perplexity")
plt.title("Log Perplexity Across Different Numbers of Topics")
plt.xticks(k_values)
plt.tight_layout()
plt.show()


# ================================
# 8. SELECT OPTIMAL K
# ================================

# Select K with the highest coherence score
best_coherence_index = np.argmax(coherence_scores)
optimal_k = list(k_values)[best_coherence_index]

best_coherence = coherence_scores[best_coherence_index]
best_perplexity = perplexity_scores[best_coherence_index]

print("\nOptimal model selection:")
print(f"Optimal number of topics based on highest coherence score: {optimal_k}")
print(f"Coherence score at optimal K: {best_coherence:.4f}")
print(f"Log perplexity at optimal K: {best_perplexity:.4f}")


# ================================
# 9. FINAL LDA MODEL
# ================================

lda_model = gensim.models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=optimal_k,
    random_state=42,
    passes=20,
    iterations=200,
    alpha="auto",
    eta="auto"
)

# ================================
# 10. TOP WORDS PER TOPIC
# ================================
topics = lda_model.show_topics(num_topics=optimal_k, num_words=5, formatted=False)

topic_keywords = []
for topic_num, words in topics:
    topic_keywords.append([word for word, prob in words])

topic_df = pd.DataFrame(topic_keywords, columns=[f"Word{i+1}" for i in range(5)])
topic_df.index = [f"Topic {i}" for i in range(optimal_k)]

print("\nTop 5 keywords per topic:")
print(topic_df)

# ================================
# 10B. FULL KEYWORDS WITH PROBABILITIES
# ================================

all_topics_data = []

for topic_id in range(optimal_k):
    words_probs = lda_model.show_topic(topic_id, topn=len(dictionary))

    for word, prob in words_probs:
        all_topics_data.append({
            "Topic": f"Topic {topic_id}",
            "Word": word,
            "Probability": prob
        })

all_topics_df = pd.DataFrame(all_topics_data)

print("\nFull topic-word distribution:")
print(all_topics_df.head())

# ============================================================
# 10C. KEYWORD DISTRIBUTION FOR TOPICS 0, 1, AND 2
# Layout: 2 rows × 3 columns
# ============================================================

# Number of keywords to display for each topic
top_n_words = 10

# Preserve Gensim's zero-based topic numbering
topic_titles = {
    0: "Topic 0: Treatment use, administration and Risks Considerations",
    1: "Topic 1: Illness Experiences, Treatment Evaluations, and Comparisons",
    2: "Topic 2: Symptom Burden and Clinical Monitoring"
}

# Different colour for each topic
topic_colours = {
    0: "#4C78A8",   # blue
    1: "#F58518",   # orange
    2: "#54A24B"    # green
}

topic_ids = [0, 1, 2]

# Confirm that the model contains at least three topics
if lda_model.num_topics < 3:
    raise ValueError(
        f"The LDA model contains only {lda_model.num_topics} topics. "
        "At least three topics are required."
    )

# Create a figure with three columns and two rows
fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(21, 13)
)

# Convert the axes array into a one-dimensional sequence
axes = axes.flatten()

# Store the plotted keyword information
keyword_plot_data = []

for plot_position, topic_id in enumerate(topic_ids):

    ax = axes[plot_position]

    # Extract the highest-probability words for the topic
    words_and_probabilities = lda_model.show_topic(
        topic_id,
        topn=top_n_words
    )

    # Reverse the order so that the highest-probability word
    # appears at the top of the horizontal bar chart
    words = [
        word for word, probability in words_and_probabilities
    ][::-1]

    probabilities = [
        probability for word, probability in words_and_probabilities
    ][::-1]

    # Create the horizontal bar chart
    bars = ax.barh(
        words,
        probabilities,
        color=topic_colours[topic_id],
        edgecolor="black",
        linewidth=0.5
    )

    ax.set_title(
        topic_titles[topic_id],
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel(
        "Topic–Word Probability",
        fontsize=11
    )

    ax.set_ylabel(
        "Keyword",
        fontsize=11
    )

    # Add vertical grid lines
    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.35
    )

    ax.set_axisbelow(True)

    # Add space for probability labels
    maximum_probability = max(probabilities)

    ax.set_xlim(
        0,
        maximum_probability * 1.25
    )

    # Add probability values to the bars
    for bar, probability in zip(bars, probabilities):
        ax.text(
            probability + maximum_probability * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{probability:.4f}",
            va="center",
            ha="left",
            fontsize=9
        )

    # Store the values used in the graph
    for rank, (word, probability) in enumerate(
        words_and_probabilities,
        start=1
    ):
        keyword_plot_data.append({
            "Topic_ID": topic_id,
            "Topic_Label": topic_titles[topic_id],
            "Keyword_Rank": rank,
            "Keyword": word,
            "Topic_Word_Probability": probability
        })

# Hide the three unused panels in the second row
for unused_ax in axes[len(topic_ids):]:
    unused_ax.set_visible(False)

# Add an overall figure title
fig.suptitle(
    "Top Keyword Distributions Across Topics 0, 1, and 2",
    fontsize=17,
    fontweight="bold",
    y=0.98
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95],
    h_pad=3,
    w_pad=3
)

# Save the graph in high resolution
keyword_figure_path = (
    "/Users/user/Desktop/Other Docs/Multiple Sclerosis/"
    "NEw/LDA_multiple Sclerosis/"
    "LDA_top_keyword_distributions.png"
)

plt.savefig(
    keyword_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    f"Keyword distribution graph saved to: "
    f"{keyword_figure_path}"
)


# ============================================================
# 10D. SAVE KEYWORDS AND TOPIC–WORD PROBABILITIES
# ============================================================

keyword_plot_df = pd.DataFrame(keyword_plot_data)

keyword_data_path = (
    "/Users/user/Desktop/Other Docs/Multiple Sclerosis/"
    "NEw/LDA_multiple Sclerosis/"
    "LDA_top_keyword_distributions.xlsx"
)

keyword_plot_df.to_excel(
    keyword_data_path,
    index=False
)

print(
    f"Keyword distribution data saved to: "
    f"{keyword_data_path}"
)


# ============================================================
# 10E. CALCULATE TOPIC-SPECIFIC KEYWORD WEIGHTS
# ============================================================

# This calculates the expected number of occurrences of each word
# attributable to each topic.
#
# It combines:
#   1. Document-topic probability: P(topic | document)
#   2. Topic-word probability: P(word | topic)
#
# The resulting weights are corpus-level expected token counts,
# not topic-word probabilities.

number_of_topics = lda_model.num_topics
vocabulary_size = len(dictionary)

# Topic-word probability matrix:
# rows = topics
# columns = words
topic_word_probabilities = lda_model.get_topics()

# Store the expected keyword weights
topic_keyword_weights = np.zeros(
    (number_of_topics, vocabulary_size),
    dtype=float
)

for document_bow in corpus:

    # Get the complete topic distribution for the document
    document_topic_distribution = np.zeros(
        number_of_topics,
        dtype=float
    )

    for topic_id, topic_probability in lda_model.get_document_topics(
        document_bow,
        minimum_probability=0
    ):
        document_topic_distribution[topic_id] = topic_probability

    # Estimate the topic assignment of each word in the document
    for word_id, word_count in document_bow:

        # Probability of this word being associated with each topic
        topic_assignment_scores = (
            document_topic_distribution
            * topic_word_probabilities[:, word_id]
        )

        score_total = topic_assignment_scores.sum()

        if score_total > 0:

            # Convert scores into probabilities across topics
            topic_assignment_probabilities = (
                topic_assignment_scores / score_total
            )

            # Add the expected number of tokens assigned to each topic
            topic_keyword_weights[:, word_id] += (
                word_count * topic_assignment_probabilities
            )


# ============================================================
# 10F. CONVERT ALL KEYWORD WEIGHTS TO A DATAFRAME
# ============================================================

all_keyword_weight_data = []

for topic_id in range(number_of_topics):

    for word_id in range(vocabulary_size):

        word = dictionary[word_id]
        keyword_weight = topic_keyword_weights[topic_id, word_id]
        topic_word_probability = topic_word_probabilities[
            topic_id,
            word_id
        ]

        all_keyword_weight_data.append({
            "Topic_ID": topic_id,
            "Topic_Label": topic_titles.get(
                topic_id,
                f"Topic {topic_id}"
            ),
            "Keyword": word,
            "Keyword_Weight": keyword_weight,
            "Topic_Word_Probability": topic_word_probability
        })

keyword_weights_df = pd.DataFrame(all_keyword_weight_data)

# Rank keywords within each topic
keyword_weights_df["Weight_Rank"] = (
    keyword_weights_df
    .groupby("Topic_ID")["Keyword_Weight"]
    .rank(
        method="first",
        ascending=False
    )
    .astype(int)
)

# Sort by topic and rank
keyword_weights_df = keyword_weights_df.sort_values(
    by=["Topic_ID", "Weight_Rank"]
).reset_index(drop=True)

print("\nTopic-specific keyword weights:")
print(keyword_weights_df.head(20))


# ============================================================
# 10G. EXTRACT THE TOP 10 KEYWORDS BY WEIGHT
# ============================================================

top_n_weights = 10

top_keyword_weights_df = (
    keyword_weights_df[
        keyword_weights_df["Topic_ID"].isin(topic_ids)
    ]
    .groupby(
        "Topic_ID",
        group_keys=False
    )
    .head(top_n_weights)
    .copy()
)

print("\nTop 10 keywords by topic-specific weight:")
print(top_keyword_weights_df)


# ============================================================
# 10H. PLOT TOP 10 KEYWORD WEIGHTS
# Layout: 2 rows × 3 columns
# ============================================================

fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(21, 13)
)

axes = axes.flatten()

for plot_position, topic_id in enumerate(topic_ids):

    ax = axes[plot_position]

    # Select the top 10 keywords for this topic
    topic_weight_data = top_keyword_weights_df[
        top_keyword_weights_df["Topic_ID"] == topic_id
    ].copy()

    # Sort in ascending order for horizontal plotting
    # so the largest value appears at the top
    topic_weight_data = topic_weight_data.sort_values(
        by="Keyword_Weight",
        ascending=True
    )

    words = topic_weight_data["Keyword"].tolist()
    weights = topic_weight_data["Keyword_Weight"].tolist()

    bars = ax.barh(
        words,
        weights,
        color=topic_colours[topic_id],
        edgecolor="black",
        linewidth=0.5
    )

    ax.set_title(
        topic_titles[topic_id],
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel(
        "Expected Topic-Specific Keyword Weight",
        fontsize=11
    )

    ax.set_ylabel(
        "Keyword",
        fontsize=11
    )

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.35
    )

    ax.set_axisbelow(True)

    maximum_weight = max(weights)

    # Leave space for value labels
    ax.set_xlim(
        0,
        maximum_weight * 1.25
    )

    # Add weight values to the end of each bar
    for bar, weight in zip(bars, weights):

        ax.text(
            weight + maximum_weight * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{weight:.2f}",
            va="center",
            ha="left",
            fontsize=9
        )

# Hide the three unused panels in the second row
for unused_ax in axes[len(topic_ids):]:
    unused_ax.set_visible(False)

fig.suptitle(
    "Top Keyword Weights Across Topics 0, 1, and 2",
    fontsize=17,
    fontweight="bold",
    y=0.98
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95],
    h_pad=3,
    w_pad=3
)


# ============================================================
# 10I. SAVE THE KEYWORD-WEIGHT GRAPH
# ============================================================

keyword_weight_figure_path = (
    "/Users/user/Desktop/Other Docs/Multiple Sclerosis/"
    "NEw/LDA_multiple Sclerosis/"
    "LDA_top_keyword_weights.png"
)

plt.savefig(
    keyword_weight_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    f"Keyword-weight graph saved to: "
    f"{keyword_weight_figure_path}"
)


# ============================================================
# 10J. SAVE ALL KEYWORD WEIGHTS TO EXCEL
# ============================================================

keyword_weight_data_path = (
    "/Users/user/Desktop/Other Docs/Multiple Sclerosis/"
    "NEw/LDA_multiple Sclerosis/"
    "LDA_keyword_weights.xlsx"
)

with pd.ExcelWriter(keyword_weight_data_path) as writer:

    keyword_weights_df.to_excel(
        writer,
        sheet_name="All_Keyword_Weights",
        index=False
    )

    top_keyword_weights_df.to_excel(
        writer,
        sheet_name="Top_10_Weights",
        index=False
    )

print(
    f"Keyword-weight data saved to: "
    f"{keyword_weight_data_path}"
)


# ================================
# 11. TOPIC DISTRIBUTION
# ================================
topic_counts = np.zeros(optimal_k)

for doc in corpus:
    topics_doc = lda_model.get_document_topics(doc)
    for topic_id, prob in topics_doc:
        topic_counts[topic_id] += prob

# Normalize to percentages
topic_percentages = (topic_counts / topic_counts.sum()) * 100

# ================================
# 12. PLOT TOPIC FREQUENCY
# ================================
plt.figure()
plt.bar(range(optimal_k), topic_counts)
plt.xlabel("Topic")
plt.ylabel("Frequency")
plt.title("Topic Frequency Distribution")
plt.show()

# ================================
# 13. PLOT TOPIC PERCENTAGE
# ================================
plt.figure()
plt.bar(range(optimal_k), topic_percentages)
plt.xlabel("Topic")
plt.ylabel("Percentage (%)")
plt.title("Topic Percentage Distribution")
plt.show()

# ================================
# 14. SAVE RESULTS
# ================================
output_path = "/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/LDA_results.xlsx"

with pd.ExcelWriter(output_path) as writer:
    topic_df.to_excel(writer, sheet_name="Top Words")
    pd.DataFrame({
        "Topic": [f"Topic {i}" for i in range(optimal_k)],
        "Frequency": topic_counts,
        "Percentage": topic_percentages
    }).to_excel(writer, sheet_name="Distribution")

print(f"\nResults saved to: {output_path}")


# ============================================================
# 15. ATTACH DOMINANT TOPIC TO EACH POST/COMMENT
# ============================================================

# Use the same rows used for LDA
df_lda = df.dropna(subset=["selftext"]).copy()

dominant_topics = []
topic_probs = []

for doc in corpus:
    topic_distribution = lda_model.get_document_topics(doc)
    dominant_topic, dominant_prob = max(topic_distribution, key=lambda x: x[1])

    dominant_topics.append(dominant_topic)
    topic_probs.append(dominant_prob)

df_lda["Dominant_Topic"] = dominant_topics
df_lda["Dominant_Topic_Label"] = df_lda["Dominant_Topic"].apply(lambda x: f"Topic {x}")
df_lda["Topic_Probability"] = topic_probs


# ============================================================
# 16. TOPIC DISTRIBUTION ACROSS TREATMENT CATEGORIES
# ============================================================

topic_category_counts = pd.crosstab(
    df_lda["Treatment category"],
    df_lda["Dominant_Topic_Label"]
)

topic_category_percentages = pd.crosstab(
    df_lda["Treatment category"],
    df_lda["Dominant_Topic_Label"],
    normalize="index"
) * 100


# ============================================================
# 17. BAR CHART: TOPICS ACROSS TREATMENT CATEGORIES
# ============================================================

topic_category_counts.plot(kind="bar", figsize=(12, 7))

plt.xlabel("Treatment Category")
plt.ylabel("Number of Posts/Comments")
plt.title("Distribution of LDA Topics Across Treatment Categories")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Topic")
plt.tight_layout()
plt.show()


# ============================================================
# 18. HEATMAP: PERCENTAGE DISTRIBUTION
# ============================================================

plt.figure(figsize=(12, 7))

plt.imshow(topic_category_percentages, aspect="auto")

plt.colorbar(label="Percentage (%)")
plt.xticks(
    ticks=np.arange(len(topic_category_percentages.columns)),
    labels=topic_category_percentages.columns,
    rotation=45,
    ha="right"
)
plt.yticks(
    ticks=np.arange(len(topic_category_percentages.index)),
    labels=topic_category_percentages.index
)

plt.xlabel("Topic")
plt.ylabel("Treatment Category")
plt.title("Heatmap of Topic Distribution Across Treatment Categories")

# Add percentage values inside cells
for i in range(topic_category_percentages.shape[0]):
    for j in range(topic_category_percentages.shape[1]):
        value = topic_category_percentages.iloc[i, j]
        plt.text(j, i, f"{value:.1f}", ha="center", va="center")

plt.tight_layout()
plt.show()


# ============================================================
# 19. SAVE OUTPUT FILE WITH TOPICS ATTACHED TO POSTS/COMMENTS
# ============================================================

output_path_topics = "/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/LDA_posts_with_topics.xlsx"

with pd.ExcelWriter(output_path_topics) as writer:
    df_lda.to_excel(writer, sheet_name="Posts_with_Topics", index=False)
    topic_df.to_excel(writer, sheet_name="Top_Keywords")
    topic_category_counts.to_excel(writer, sheet_name="Topic_Category_Counts")
    topic_category_percentages.to_excel(writer, sheet_name="Topic_Category_Percentages")

print(f"Output file saved to: {output_path_topics}")


# ============================================================
# 20. CHI-SQUARE TEST: TOPIC × TREATMENT CATEGORY
# ============================================================

from scipy.stats import chi2_contingency
import scipy.stats as stats

# Create contingency table
contingency_table = pd.crosstab(
    df_lda["Treatment category"],
    df_lda["Dominant_Topic_Label"]
)

# Run chi-square test
chi2, p, dof, expected = chi2_contingency(contingency_table)

print("Chi-square test: Topic × Treatment Category")
print(f"Chi-square = {chi2:.3f}")
print(f"df = {dof}")
print(f"p-value = {p:.5f}")

# Cramer's V effect size
n = contingency_table.sum().sum()
min_dim = min(contingency_table.shape) - 1
cramers_v = np.sqrt(chi2 / (n * min_dim))

print(f"Cramer's V = {cramers_v:.3f}")


# ============================================================
# 21. EXPECTED COUNTS TABLE
# ============================================================

expected_df = pd.DataFrame(
    expected,
    index=contingency_table.index,
    columns=contingency_table.columns
)


# ============================================================
# 22. STANDARDIZED RESIDUALS
# Shows which topic-category combinations differ most
# ============================================================

standardized_residuals = (
    contingency_table - expected_df
) / np.sqrt(expected_df)

print("\nStandardized residuals:")
print(standardized_residuals.round(2))


# ============================================================
# 23. IDENTIFY SIGNIFICANT TOPIC-CATEGORY DIFFERENCES
# Residuals above +1.96 = more frequent than expected
# Residuals below -1.96 = less frequent than expected
# ============================================================

residual_results = []

for treatment in standardized_residuals.index:
    for topic in standardized_residuals.columns:
        residual = standardized_residuals.loc[treatment, topic]
        observed = contingency_table.loc[treatment, topic]
        expected_value = expected_df.loc[treatment, topic]

        if residual >= 1.96:
            interpretation = "More frequent than expected"
        elif residual <= -1.96:
            interpretation = "Less frequent than expected"
        else:
            interpretation = "Not significantly different"

        residual_results.append({
            "Treatment category": treatment,
            "Topic": topic,
            "Observed count": observed,
            "Expected count": expected_value,
            "Standardized residual": residual,
            "Interpretation": interpretation
        })

residual_results_df = pd.DataFrame(residual_results)

significant_residuals_df = residual_results_df[
    residual_results_df["Interpretation"] != "Not significantly different"
].copy()

print("\nSignificant topic-category differences:")
print(significant_residuals_df)


# ============================================================
# 24. POST-HOC PAIRWISE CHI-SQUARE TESTS BETWEEN TREATMENT CATEGORIES
# Bonferroni correction applied
# ============================================================

from itertools import combinations

treatment_categories = contingency_table.index.tolist()
pairwise_results = []

for cat1, cat2 in combinations(treatment_categories, 2):

    pair_table = contingency_table.loc[[cat1, cat2]]

    chi2_pair, p_pair, dof_pair, expected_pair = chi2_contingency(pair_table)

    pairwise_results.append({
        "Treatment category 1": cat1,
        "Treatment category 2": cat2,
        "Chi-square": chi2_pair,
        "df": dof_pair,
        "p-value": p_pair
    })

pairwise_df = pd.DataFrame(pairwise_results)

# Bonferroni correction
pairwise_df["Bonferroni adjusted p-value"] = (
    pairwise_df["p-value"] * len(pairwise_df)
).clip(upper=1)

pairwise_df["Significant after correction"] = (
    pairwise_df["Bonferroni adjusted p-value"] < 0.05
)

print("\nPairwise treatment-category comparisons:")
print(pairwise_df)


# ============================================================
# 25. TOPIC-SPECIFIC CHI-SQUARE TESTS
# Which individual topics vary by treatment category?
# ============================================================

topic_specific_results = []

for topic in contingency_table.columns:

    topic_present = contingency_table[topic]
    topic_absent = contingency_table.sum(axis=1) - topic_present

    topic_table = pd.DataFrame({
        "Topic present": topic_present,
        "Topic absent": topic_absent
    })

    chi2_topic, p_topic, dof_topic, expected_topic = chi2_contingency(topic_table)

    topic_specific_results.append({
        "Topic": topic,
        "Chi-square": chi2_topic,
        "df": dof_topic,
        "p-value": p_topic
    })

topic_specific_df = pd.DataFrame(topic_specific_results)

# Bonferroni correction
topic_specific_df["Bonferroni adjusted p-value"] = (
    topic_specific_df["p-value"] * len(topic_specific_df)
).clip(upper=1)

topic_specific_df["Significant after correction"] = (
    topic_specific_df["Bonferroni adjusted p-value"] < 0.05
)

print("\nTopic-specific tests:")
print(topic_specific_df)


# ============================================================
# 26. SAVE STATISTICAL OUTPUT
# ============================================================

stats_output_path = "/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/LDA_topic_treatment_statistics.xlsx"

with pd.ExcelWriter(stats_output_path) as writer:
    contingency_table.to_excel(writer, sheet_name="Observed_Counts")
    expected_df.to_excel(writer, sheet_name="Expected_Counts")
    standardized_residuals.to_excel(writer, sheet_name="Standardized_Residuals")
    residual_results_df.to_excel(writer, sheet_name="All_Residual_Results", index=False)
    significant_residuals_df.to_excel(writer, sheet_name="Significant_Residuals", index=False)
    pairwise_df.to_excel(writer, sheet_name="Pairwise_Treatment_Tests", index=False)
    topic_specific_df.to_excel(writer, sheet_name="Topic_Specific_Tests", index=False)

    overall_results = pd.DataFrame({
        "Test": ["Chi-square test of independence"],
        "Chi-square": [chi2],
        "df": [dof],
        "p-value": [p],
        "Cramer's V": [cramers_v]
    })

    overall_results.to_excel(writer, sheet_name="Overall_Test", index=False)

print(f"\nStatistical output saved to: {stats_output_path}")


# ================================
# EXTRACT ILLUSTRATIVE EXCERPTS PER TOPIC
# ================================

import pandas as pd

# Load your file (if not already loaded)
df = pd.read_excel("/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/LDA_posts_with_topics.xlsx")

# Ensure no missing text
df = df.dropna(subset=["selftext"])

# Get 5 representative excerpts per topic
excerpts = {}

for topic in sorted(df["Dominant_Topic"].unique()):

    topic_df = df[df["Dominant_Topic"] == topic]

    # Sort by highest topic probability (most representative)
    topic_df = topic_df.sort_values(by="Topic_Probability", ascending=False)

    excerpts[f"Topic {topic}"] = topic_df["selftext"].head(5).tolist()

# Print excerpts
for topic, texts in excerpts.items():
    print(f"\n=== {topic} ===\n")
    for i, text in enumerate(texts):
        print(f"Excerpt {i+1}:")
        print(text[:500])  # limit length
        print("\n---\n")


# ================================
# SAVE EXCERPTS TO EXCEL
# ================================

# Convert excerpts dictionary to DataFrame
excerpts_list = []

for topic, texts in excerpts.items():
    for i, text in enumerate(texts):
        excerpts_list.append({
            "Topic": topic,
            "Excerpt_Number": i + 1,
            "Excerpt": text
        })

excerpts_df = pd.DataFrame(excerpts_list)

# Save to Excel
output_path = "/Users/user/Desktop/Other Docs/Multiple Sclerosis/NEw/LDA_multiple Sclerosis/LDA_topic_excerpts.xlsx"

excerpts_df.to_excel(output_path, index=False)

print(f"Excerpts saved to: {output_path}")
