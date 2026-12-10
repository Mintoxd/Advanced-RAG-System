import re
import unicodedata


def clean_text(text):

    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\x00", "")

    text = re.sub(r"[\t\r\f\v]+", " ", text)

    text = re.sub(r" +", " ", text)

    text = re.sub(r"\n\s*\n+", "\n\n", text)

    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    text = re.sub(r" {2,}", " ", text)

    return text.strip()