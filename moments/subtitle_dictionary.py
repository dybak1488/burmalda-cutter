"""Literal whole-word subtitle corrections, independent of audio timestamps."""

import re

EXAMPLE_DICTIONARY = "сноется -> становится\nколлаж -> калаш\nдегла -> дигла\nфэси -> фейсит"


def parse_dictionary(text):
    if len(str(text or "")) > 16000:
        raise ValueError("Словарь слишком длинный (максимум 16000 символов).")
    rules = {}
    for number, line in enumerate(str(text or "").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "->" not in line:
            raise ValueError("Строка %d: ожидается ошибка -> исправление." % number)
        source, target = [part.strip() for part in line.split("->", 1)]
        if not re.fullmatch(r"[\w-]+", source) or not target or len(target) > 100:
            raise ValueError("Строка %d: слева нужно одно слово, справа — исправление до 100 символов." % number)
        if any(ch in target for ch in "{}\\<>\r\n\t") or any(ord(ch) < 32 for ch in target):
            raise ValueError("Строка %d: служебные символы ASS/HTML недопустимы." % number)
        rules[source.casefold()] = target
    if len(rules) > 200:
        raise ValueError("В словаре допускается не более 200 замен.")
    return rules


def corrected_words(words, rules):
    if not rules:
        return [dict(word) for word in words]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(key) for key in sorted(rules, key=len, reverse=True)) + r")(?!\w)", re.I)
    # One substitution pass: A->B and B->C never turns original A into C.
    return [dict(word, word=pattern.sub(lambda match: rules[match.group().casefold()], word["word"]))
            for word in words]


def prompt_with_dictionary(base, rules):
    if not rules:
        return base
    return base + " Правильные названия и слова: " + ", ".join(sorted(set(rules.values()))) + "."
