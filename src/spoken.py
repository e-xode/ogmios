"""Tells the language of a text to read, and writes numbers and signs out in French: the French speech model was
hardly trained on digits."""
import re

from num2words import num2words

# Words that only one of the two languages uses often ("a" and "on" are in both, so in neither list).
FRENCH = frozenset(
    "le la les un une des du de et est sont pas je tu il elle nous vous ils que qui pour dans sur avec ce cette ces "
    "mon ma mes votre vos au aux en ne plus mais ou donc si oui non bien très à été fait j l d c n qu ai as avez "
    "bonjour voici salut merci".split()
)
ENGLISH = frozenset(
    "the an is are was were be been to of and not you i it this that these those with for your my we they he she "
    "will would can could should have has had do does if so but what which from here there ll ve hello yes sure "
    "done thanks".split()
)
ACCENTED = re.compile("[àâçéèêëîïôùûœ]")


def language(text):
    """"en" when more of its words are English than French, else "fr"."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    french = sum(word in FRENCH or bool(ACCENTED.search(word)) for word in words)
    return "en" if sum(word in ENGLISH for word in words) > french else "fr"


def whole(digits):
    zeros = len(digits) - len(digits.lstrip("0"))
    rest = digits[zeros:]
    if len(rest) > 12:
        return " ".join(num2words(int(digit), lang="fr") for digit in digits)
    return " ".join(["zéro"] * zeros + ([num2words(int(rest), lang="fr")] if rest else []))


def number(match):
    parts = re.split(r"([.,])", match.group())
    names = {",": "virgule", ".": "point"}
    return " " + " ".join(names.get(part) or whole(part) for part in parts) + " "


def ordinal(match):
    value, suffix = int(match.group(1)), match.group(2)
    if value == 1:
        return " première " if suffix in ("re", "ère") else " premier "
    return " " + num2words(value, lang="fr", to="ordinal") + " "


def spoken(text):
    # A space inside a number separates the thousands: "1 200" is one number.
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)
    text = text.replace("%", " pour cent ").replace("€", " euros ").replace("$", " dollars ")
    text = re.sub(r"(\d{1,2}) ?h ?(\d{2})\b", r"\1 heures \2", text)
    text = re.sub(r"\b(\d{1,4})(ère|ème|er|re|e)\b", ordinal, text)
    text = re.sub(r"\d+(?:[.,]\d+)*", number, text)
    return re.sub(r" +([.,])", r"\1", re.sub(r"[ \u00a0\u202f]+", " ", text)).strip()
