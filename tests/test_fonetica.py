"""Del español escrito a los sonidos."""

import pytest

from kiboengine.fonetica import ipa, number, sounds, words


@pytest.mark.parametrize("text, said", [
    ("25 cajas", "veinticinco cajas"), ("1.250 cajas", "mil doscientos cincuenta cajas"), ("1 caja y 21 bolsas", "una caja y veintiuna bolsas"), ("21 días", "veintiún días"), ("1 camión", "un camión"),
    ("a las 10:30", "a las diez y treinta"), ("a la 1:00", "a la una en punto"), ("12,5 %", "doce coma cinco por ciento"), ("0,05", "cero coma cero cinco"), ("$45", "cuarenta y cinco dólares"),
    ("el 3/5/2026", "el tres de mayo de dos mil veintiséis"), ("125 kg", "ciento veinticinco kilos"), ("0991234567", "cero nueve nueve uno dos tres cuatro cinco seis siete"),
    ("2.500.000", "dos millones quinientos mil"), ("El Dr. Paz", "El doctor Paz"), ("-5", "menos cinco"), ("https://www.kibo.com/a?b=1", "kibo punto com"), ("la RTX", "la erre te equis"), ("el html", "el hache te eme ele"), ("la ONU", "la onu"),
])  # fmt: skip
def test_numbers_hours_and_acronyms_become_words(text, said):
    assert words(text) == said


def test_very_long_numbers_are_said_digit_by_digit():
    assert number("1" * 16) == " ".join(["uno"] * 16)


@pytest.mark.parametrize("word, sound", [
    ("hola", "ˈola"), ("queso", "kˈeso"), ("guitarra", "ɡitˈara"), ("vergüenza", "beɾɣwˈɛnsa"), ("chico", "tʃˈiko"), ("llave", "ʝˈaβe"), ("perro", "pˈero"), ("pero", "peɾo"), ("rosa", "rˈosa"), ("ciudad", "sjuðˈad"),
    ("camión", "kamjˈon"), ("país", "paˈis"), ("búho", "bˈuo"), ("rey", "rˈeɪ"), ("muy", "mˈuɪ"), ("niño", "nˈiɲo"), ("examen", "eksˈamen"), ("cinco", "sˈiŋko"), ("jirafa", "xiɾˈafa"), ("de", "de"),
])  # fmt: skip
def test_letters_sound_as_their_neighbours_say(word, sound):
    assert sounds(word) == sound


def test_spain_says_zeta_and_every_phrase_ends():
    assert sounds("cinco", lisp=True).startswith("θ")
    out = ipa("¿Qué hora es? Son las 3. ¡Vamos!")
    assert len(out) == 3 and [p[-1] for p in out] == ["?", ".", "!"] and not set("¿¡0123456789") & set("".join(out))
    assert ipa("...") == [] and ipa("") == []
