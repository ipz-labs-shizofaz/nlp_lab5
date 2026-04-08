import os

from car_scraper import main as scrape_main
from comparative_analysis import main as analysis_main
from review_analyzer import main as review_main
from settings import DATA_DIR, OUTPUT_DIR


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Task 1: Web scraping car listings from 3 platforms
    print("Web Scraping Car Listings")
    scrape_main()

    # Task 2: Comparative analysis between platforms
    print("\nComparative Analysis")
    analysis_main()

    # Task 3: Sentiment analysis of car reviews
    print("\nSentiment Analysis of Reviews")
    review_main()

    print("\nALL DONE. Data in data/, results in output/")


if __name__ == "__main__":
    main()
