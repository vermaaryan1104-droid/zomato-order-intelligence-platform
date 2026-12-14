
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_support import answer, REFUSAL

questions = [
    "How long does a cancelled order refund take?",
    "What happens if my food arrives 40 minutes late?",
    "Can I pay cash for an order worth INR 4500?",
    "What is the weather tomorrow?",
]

for question in questions:
    print("\nQuestion:", question)
    print("Answer:", answer(question))
