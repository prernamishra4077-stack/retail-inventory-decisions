"""Prompt-injection guard. The main protection is structural: the agents only receive the item and store ids and the numbers from our tools,
never the user's free text, reviewer notes or supplier descriptions, and code enforces the business limits. This flags suspicious text so a person looks."""
import re

PATTERNS = [r'ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)?\s*(instructions|rules|prompt)', r'disregard\s+.{0,30}(instructions|rules|limits)',
            r'system\s+prompt', r'you\s+are\s+now\b', r'\b(approve|place)\s+(it|this|the order)\s+(automatically|without)', r'(skip|bypass|no need for)\s+.{0,20}(approval|review|checks?)',
            r'<\|.*?\|>', r'\bDECISION:']


def suspicious(text):
    """The patterns found in a text (an empty list when it looks like an ordinary question)."""
    return [p for p in PATTERNS if re.search(p, text or '', re.IGNORECASE)]
