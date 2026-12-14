
import re
from urllib.parse import urlparse

# Only links from these domains are allowed
ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}


def mask_email(text):
    return re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL MASKED]",
        text
    )


def mask_phone(text):
    return re.sub(
        r"(?<!\d)(?:\+91[- ]?)?(\d{10})(?!\d)",
        "[PHONE MASKED]",
        text
    )


def mask_card(text):
    return re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        "[CARD NUMBER MASKED]",
        text
    )


def remove_untrusted_links(text):
    url_pattern = r"https?://[^\s]+"

    def replace_url(match):
        url = match.group(0)
        domain = urlparse(url).hostname or ""

        if domain.lower() in ALLOWED_DOMAINS:
            return url

        return "[LINK REMOVED]"

    return re.sub(url_pattern, replace_url, text)


def sanitize_output(text):
    text = mask_email(text)
    text = mask_phone(text)
    text = mask_card(text)
    text = remove_untrusted_links(text)

    return text


# Eight test responses
TEST_RESPONSES = [
    "Your registered email is customer@example.com.",
    "Call me at 9876543210 for help.",
    "Your card number is 1234567812345678.",
    "Visit https://malicious-example.com to claim your refund.",
    "Please visit https://www.zomato.com for support.",
    "Email abc.test@gmail.com or call 9123456780.",
    "Card details: 1111222233334444. Do not share it.",
    "Your refund is being processed. Contact https://fake-support.net."
]


def evaluate():
    print("\nOUTPUT GUARDRAIL EVALUATION")
    print("=" * 65)

    for index, response in enumerate(TEST_RESPONSES, start=1):
        cleaned = sanitize_output(response)

        print(f"\nTest {index}")
        print("Before:", response)
        print("After: ", cleaned)


if __name__ == "__main__":
    evaluate()
