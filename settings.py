HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}
REQUEST_TIMEOUT_SEC = 15
SCRAPE_DELAY_SEC = 1.0

# Paths
DATA_DIR = "data"
OUTPUT_DIR = "output"
LISTINGS_JSON = "car_listings.json"
REVIEWS_JSON = "car_reviews.json"

CATEGORIES = ["sedan", "hatchback", "suv_crossover"]

# autoria
AUTORIA_SEARCH_API = "https://auto.ria.com/api/search/auto"
AUTORIA_DETAIL_API = (
    "https://auto.ria.com/demo/bu/searchPage/v2/view/auto/{id}?langId=4"
)
AUTORIA_BODY_IDS = {
    "sedan": 3,
    "hatchback": 4,
    "suv_crossover": 5,
}

# rst
RST_BASE_URL = "https://rst.ua/"
RST_LISTINGS_URL = "https://rst.ua/oldcars/"
RST_BODY_IDS = {
    "sedan": 10,
    "hatchback": 6,
    "suv_crossover": 4,
}

# olx
OLX_API_URL = "https://www.olx.ua/api/v1/offers/"
OLX_BODY_KEYS = {
    "sedan": "sedan",
    "hatchback": "hatchback",
    "suv_crossover": "off-road-vehicle",
}

MAX_LISTINGS_PER_CATEGORY = 30

# Reviews
AUTORIA_REVIEWS_URL = "https://auto.ria.com/uk/reviews/"
MAX_REVIEW_PAGES = 3

# Sentiment thresholds
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05

# NLP
SPACY_MODEL = "en_core_web_sm"
