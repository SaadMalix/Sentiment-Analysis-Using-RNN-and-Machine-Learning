import re
import cleantext

ASPECTS = {
    "battery": ["battery", "charge", "charging", "power"],
    "camera": ["camera", "photo", "picture", "video"],
    "display": ["screen", "display", "brightness"],
    "performance": ["performance", "speed", "lag", "slow"],
    "design": ["design", "build", "look", "appearance"],
    "sound": ["speaker", "audio", "sound", "volume"]
}

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = cleantext.clean(
        text,
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        no_currency_symbols=True,
        lower=True
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


def detect_category(text):

    text = text.lower()

    suggestion_words = [
        "should",
        "improve",
        "could",
        "better",
        "suggest"
    ]

    complaint_words = [
        "worst",
        "hate",
        "terrible",
        "bad",
        "poor",
        "broken",
        "awful"
    ]

    query_words = [
        "how",
        "when",
        "where",
        "can",
        "why",
        "?"
    ]

    if any(word in text for word in suggestion_words):
        return "Suggestion"

    if any(word in text for word in complaint_words):
        return "Complaint"

    if any(word in text for word in query_words):
        return "Query"

    return "Praise"


def detect_aspects(text):

    text = text.lower()

    positive_words = [
        "good",
        "great",
        "excellent",
        "amazing",
        "love",
        "best",
        "awesome",
        "fantastic"
    ]

    negative_words = [
        "bad",
        "poor",
        "terrible",
        "worst",
        "hate",
        "awful",
        "slow",
        "broken"
    ]

    results = {}

    for aspect, keywords in ASPECTS.items():

        if any(keyword in text for keyword in keywords):

            sentiment = "Neutral"

            if any(word in text for word in positive_words):
                sentiment = "Positive"

            if any(word in text for word in negative_words):
                sentiment = "Negative"

            results[aspect.capitalize()] = sentiment

    return results


def sentiment_color(sentiment):

    sentiment = sentiment.lower()

    if sentiment == "positive":
        return "green"

    if sentiment == "negative":
        return "red"

    return "orange"