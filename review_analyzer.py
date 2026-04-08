import dataclasses
import json
import os
import re
import time
import warnings
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
from deep_translator import GoogleTranslator
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from settings import (
    AUTORIA_REVIEWS_URL,
    DATA_DIR,
    HEADERS,
    MAX_REVIEW_PAGES,
    NEGATIVE_THRESHOLD,
    OUTPUT_DIR,
    POSITIVE_THRESHOLD,
    REQUEST_TIMEOUT_SEC,
    REVIEWS_JSON,
    SCRAPE_DELAY_SEC,
    SPACY_MODEL,
)

warnings.filterwarnings("ignore")

import requests
from bs4 import BeautifulSoup

nlp = spacy.load(SPACY_MODEL)
vader = SentimentIntensityAnalyzer()


@dataclasses.dataclass(frozen=True)
class CarReview:
    brand: str
    model: str
    year: str
    category: str
    title: str
    review_text: str
    rating: float
    url: str


# review scraping
def _get_review_links(page: int = 1) -> List[dict]:
    url = AUTORIA_REVIEWS_URL
    params = {"page": str(page)} if page > 1 else {}
    r = requests.get(url, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    reviews = []
    seen = set()
    for card in soup.find_all(class_="reviews-car-card_i"):
        link = card.find("a", href=re.compile(r"/reviews/\w+/\w+/\d+"))
        if not link:
            continue
        href = link["href"]
        if href in seen:
            continue
        seen.add(href)

        title = link.get_text().strip()
        if not title:
            continue

        if not href.startswith("http"):
            href = "https://auto.ria.com" + href
        reviews.append({"url": href, "title": title})

    return reviews


def _parse_review_page(url: str) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    # Review text
    review_div = soup.find(class_="review-text")
    review_text = review_div.get_text().strip() if review_div else ""
    # Remove "Відгук" prefix if present
    review_text = re.sub(r"^Відгук\s*", "", review_text).strip()

    # Rating (first one is the overall rating)
    rating_el = soup.find(class_=lambda c: c and "rat-val" in c)
    rating = float(rating_el.get_text().strip()) if rating_el else 0.0

    # Body type from initialState
    body_id = 0
    state_match = re.search(r"window\.initialState=(\{.*?\});", r.text)
    if state_match:
        try:
            import json as _json

            state = _json.loads(state_match.group(1))
            body_id = state.get("params", {}).get("bodyId", 0)
        except (ValueError, KeyError):
            pass

    return {"review_text": review_text, "rating": rating, "body_id": body_id}


# auto.ria.com bodyId -> category
_BODY_ID_TO_CATEGORY = {
    3: "sedan",  # sedan
    4: "hatchback",  # hatchback
    2: "hatchback",  # wagon
    5: "suv_crossover",
    8: "suv_crossover",
    6: "sedan",  # coupe
    7: "sedan",  # minivan
}


def _classify_category(body_id: int) -> str:
    return _BODY_ID_TO_CATEGORY.get(body_id, "sedan")


def scrape_reviews() -> List[CarReview]:
    all_reviews = []

    for page in range(1, MAX_REVIEW_PAGES + 1):
        try:
            links = _get_review_links(page)
        except Exception as e:
            print(f"Error occured while scraping {page}: {e}")
            continue

        for link_info in links:
            url = link_info["url"]
            title = link_info["title"]

            # Parse brand, model, year from title like "Toyota RAV4 2019"
            parts = title.split()
            brand = parts[0] if parts else ""
            model = parts[1] if len(parts) > 1 else ""
            year = parts[2] if len(parts) > 2 else ""

            # Extract from URL path as backup
            url_match = re.search(r"/reviews/(\w+)/(\w+)/", url)
            if url_match and not brand:
                brand = url_match.group(1).title()
                model = url_match.group(2).title()

            try:
                page_data = _parse_review_page(url)
                review_text = page_data["review_text"]
                rating = page_data["rating"]
                body_id = page_data["body_id"]

                if not review_text or len(review_text) < 20:
                    print(f"skipping {title}: review too short")
                    continue

                category = _classify_category(body_id)

                all_reviews.append(
                    CarReview(
                        brand=brand,
                        model=model,
                        year=year,
                        category=category,
                        title=title,
                        review_text=review_text,
                        rating=rating,
                        url=url,
                    )
                )
            except Exception as e:
                print(f"Error occured while parsing {title}: {e}")

            time.sleep(SCRAPE_DELAY_SEC)

    return all_reviews


# NLP / Sentiment
def translate_text(text_uk: str) -> str:
    max_len = 4500
    if len(text_uk) <= max_len:
        return GoogleTranslator(source="auto", target="en").translate(text_uk)

    chunks = [text_uk[i : i + max_len] for i in range(0, len(text_uk), max_len)]
    translated = []
    for chunk in chunks:
        translated.append(GoogleTranslator(source="auto", target="en").translate(chunk))
    return " ".join(translated)


def preprocess_text(text: str) -> str:
    doc = nlp(text)
    tokens = [
        token.lemma_ for token in doc if not token.is_stop and token.text.isalpha()
    ]
    return " ".join(tokens)


def analyze_sentiment_textblob(text: str) -> str:
    polarity = TextBlob(text).sentiment.polarity
    if polarity > POSITIVE_THRESHOLD:
        return "Positive"
    elif polarity < NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyze_sentiment_vader(text: str) -> str:
    compound = vader.polarity_scores(text)["compound"]
    if compound > POSITIVE_THRESHOLD:
        return "Positive"
    elif compound < NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def ensemble_vote(textblob_result: str, vader_result: str) -> str:
    results = [textblob_result, vader_result]
    neg_count = results.count("Negative")
    pos_count = results.count("Positive")

    if neg_count >= 2:
        return "Negative"
    if pos_count >= 2:
        return "Positive"
    if neg_count == 1 and pos_count == 1:
        return "Neutral"
    if pos_count == 1:
        return "Positive"
    if neg_count == 1:
        return "Negative"
    return "Neutral"


def analyze_reviews(reviews: List[CarReview]) -> pd.DataFrame:
    rows = []
    for i, review in enumerate(reviews):
        print(f"[{i + 1}/{len(reviews)}] Analyzing: {review.title}")

        try:
            text_en = translate_text(review.review_text)
        except Exception as e:
            print(f"Error occured while transating: {e}")
            text_en = review.review_text

        preprocessed = preprocess_text(text_en)

        s_textblob = analyze_sentiment_textblob(preprocessed)
        s_vader = analyze_sentiment_vader(text_en)
        s_final = ensemble_vote(s_textblob, s_vader)

        rows.append(
            {
                "brand": review.brand,
                "model": review.model,
                "year": review.year,
                "category": review.category,
                "title": review.title,
                "rating": review.rating,
                "sentiment_textblob": s_textblob,
                "sentiment_vader": s_vader,
                "sentiment_final": s_final,
                "review_text": review.review_text[:200],
            }
        )

        print(f"TextBlob={s_textblob}, VADER={s_vader} -> {s_final}")

    return pd.DataFrame(rows)


# plots
def plot_sentiment_pie(df: pd.DataFrame, out_dir: str) -> None:
    counts = df["sentiment_final"].value_counts()
    colors = {"Positive": "#55A868", "Negative": "#C44E52", "Neutral": "#4C72B0"}
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=[colors.get(l, "#999") for l in counts.index],
        startangle=90,
    )
    ax.set_title("Overall Sentiment Distribution of Car Reviews")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_pie.png"), dpi=150)
    plt.close()
    print("  [OK] sentiment_pie.png")


def plot_sentiment_by_category(df: pd.DataFrame, out_dir: str) -> None:
    ct = pd.crosstab(df["category"], df["sentiment_final"])
    colors = ["#C44E52", "#4C72B0", "#55A868"]
    ax = ct.plot(kind="bar", figsize=(10, 6), color=colors)
    ax.set_title("Sentiment Distribution by Car Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Reviews")
    ax.legend(title="Sentiment")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_by_category.png"), dpi=150)
    plt.close()
    print("  [OK] sentiment_by_category.png")


def plot_sentiment_by_brand(df: pd.DataFrame, out_dir: str) -> None:
    top_brands = df["brand"].value_counts().head(10).index
    subset = df[df["brand"].isin(top_brands)]
    ct = pd.crosstab(subset["brand"], subset["sentiment_final"])
    colors = ["#C44E52", "#4C72B0", "#55A868"]
    ax = ct.plot(kind="barh", stacked=True, figsize=(10, 6), color=colors)
    ax.set_title("Sentiment Distribution by Brand (Top 10)")
    ax.set_xlabel("Number of Reviews")
    ax.set_ylabel("Brand")
    ax.legend(title="Sentiment")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_by_brand.png"), dpi=150)
    plt.close()
    print("  [OK] sentiment_by_brand.png")


# save / main
def save_reviews(reviews: List[CarReview], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, REVIEWS_JSON)
    data = [dataclasses.asdict(r) for r in reviews]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(reviews)} reviews to {path}")


def save_sentiments(df: pd.DataFrame, out_dir: str) -> None:
    path = os.path.join(out_dir, "review_sentiments.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig", sep=";", decimal=",")
    print(f"[OK] {path}")


def main() -> None:
    # Step 1: Scrape reviews
    print("[INFO] Scraping car reviews from auto.ria.com")
    reviews = scrape_reviews()
    print(f"[INFO] Scraped {len(reviews)} reviews")

    if not reviews:
        return

    save_reviews(reviews, DATA_DIR)

    # Step 2: Sentiment analysis
    print("\n[INFO] Running sentiment analysis")
    df = analyze_reviews(reviews)

    # Step 3: Visualizations
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\n[INFO] Generating visualizations")
    plot_sentiment_pie(df, OUTPUT_DIR)
    plot_sentiment_by_category(df, OUTPUT_DIR)
    if len(df["brand"].unique()) > 1:
        plot_sentiment_by_brand(df, OUTPUT_DIR)
    save_sentiments(df, OUTPUT_DIR)

    # Print summary
    print("\n--- Sentiment Summary ---")
    print(df["sentiment_final"].value_counts().to_string())
    print()
    print("By category:")
    print(pd.crosstab(df["category"], df["sentiment_final"]).to_string())


if __name__ == "__main__":
    main()
