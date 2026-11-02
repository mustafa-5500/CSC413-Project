"""
Statistics for the "Why this architecture" paragraph, computed on the Super SMS dataset.

  1. % of spam and % of ham messages that contain an ALL-CAPS word
     (a word of 2+ letters where every letter is upper case, e.g. "FREE", "WIN").
  2. % of URLs in the test split that never appear in the training split
     (this is what a word-level model would have to map to "unknown").

Usage:
    python architecture_stats.py path/to/super_sms_dataset.csv
"""
import csv
import random
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "super_sms_dataset.csv"

# ---- 1. Load the data (columns: SMSes, Labels; 1 = spam, 0 = ham) ----------
messages = []
with open(path, encoding="latin-1", newline="") as f:
    for row in csv.DictReader(f):
        text = (row["SMSes"] or "").strip()
        label = (row["Labels"] or "").strip()
        if text == "" or label not in ("0", "1"):
            continue                      # skip missing / blank rows
        messages.append((text, int(label)))

# drop exact duplicates (case-sensitive), keeping the first copy
seen = set()
unique = []
for text, label in messages:
    if text not in seen:
        seen.add(text)
        unique.append((text, label))
messages = unique

spam = [t for t, y in messages if y == 1]
ham = [t for t, y in messages if y == 0]
print(f"Messages after removing blanks and duplicates: {len(messages)} "
      f"({len(spam)} spam, {len(ham)} ham, {100 * len(spam) / len(messages):.1f}% spam)")

# ---- 2. All-caps words ------------------------------------------------------
ALL_CAPS_WORD = re.compile(r"\b[A-Z]{2,}\b")


def pct_with_caps(texts):
    hits = sum(1 for t in texts if ALL_CAPS_WORD.search(t))
    return 100 * hits / len(texts)


print(f"\nContain an all-caps word:  spam {pct_with_caps(spam):.1f}%   ham {pct_with_caps(ham):.1f}%")

# ---- 3. URLs in the test split that never appear in training ----------------
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def urls(text):
    return [u.rstrip(".,!?)'\"") for u in URL.findall(text)]


random.seed(0)
random.shuffle(messages)
n = len(messages)
train = messages[: int(0.6 * n)]          # first 60% = training split
test = messages[int(0.8 * n):]            # last 20% = test split

train_urls = {u for t, _ in train for u in urls(t)}
test_urls = [u for t, _ in test for u in urls(t)]
unseen = [u for u in test_urls if u not in train_urls]

print(f"\nURLs in the test split: {len(test_urls)}")
print(f"Never seen in training: {len(unseen)} ({100 * len(unseen) / len(test_urls):.1f}%)")
