
import json


def classify_ticket(text, prompt):
    """
    Deterministic ticket classification fallback.
    The prompt argument is retained for compatibility.
    """

    value = str(text).lower()

    if any(word in value for word in [
        "payment", "paid", "upi", "card declined",
        "amount debited", "charged two times",
        "charged twice", "double charged",
        "money deducted", "transaction failed"
    ]):
        category = "payment_failure"

    elif any(word in value for word in [
        "wrong item", "wrong order", "different dish",
        "someone else's food", "someone elses food",
        "sent the wrong", "received a different"
    ]):
        category = "wrong_item"

    elif any(word in value for word in [
        "late", "delay", "delayed", "waiting",
        "not arrived", "not delivered", "taking too long"
    ]):
        category = "delivery_delay"

    elif any(word in value for word in [
        "bad", "cold", "stale", "hair",
        "smelled off", "tasted bad", "rotten",
        "food quality"
    ]):
        category = "food_quality"

    elif any(word in value for word in [
        "refund", "money back", "reimbursement",
        "cancelled order"
    ]):
        category = "refund"

    elif any(word in value for word in [
        "account", "login", "log in", "password",
        "profile", "sign in"
    ]):
        category = "account"

    else:
        category = "account"

    return json.dumps({"category": category})
