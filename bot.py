# -*- coding: utf-8 -*-

import argparse
import csv
import datetime as dt
import os
import random
import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "intents.csv")
CONF_THRESHOLD = 0.30          # нижче цієї впевненості бот перепитує

# =====================================================================
# 1. БАЗА ЗНАНЬ (вигадані готелі; ціни в грн за ніч за стандартний номер)
# =====================================================================
ROOM_MULT = {"одномісний": 0.75, "стандарт": 1.0, "двомісний": 1.15, "сімейний": 1.4, "люкс": 1.9}
AMENITY_NAMES = {
    "wifi": "Wi-Fi", "breakfast": "сніданок", "pool": "басейн", "parking": "паркінг",
    "pets": "проживання з тваринами", "spa": "СПА", "gym": "тренажерний зал",
    "ac": "кондиціонер", "restaurant": "ресторан", "transfer": "трансфер",
    "cot": "дитяче ліжечко", "free_cancel": "безкоштовне скасування",
}
AMENITY_GEN = {
    "wifi": "Wi-Fi", "breakfast": "сніданку", "pool": "басейну", "parking": "паркінгу",
    "pets": "дозволу на тварин", "spa": "СПА", "gym": "тренажерного залу",
    "ac": "кондиціонера", "restaurant": "ресторану", "transfer": "трансферу",
    "cot": "дитячого ліжечка", "free_cancel": "безкоштовного скасування",
}
# (назва, місто, зірки, ціна, зручності, адреса, шаблон для пошуку в тексті)
_RAW = [
    ("Дніпровські Береги", "Київ", 4, 3200, "wifi breakfast parking spa gym restaurant ac transfer free_cancel", "вул. Хрещатик, 22", r"дніпровськ"),
    ("Софія Резиденс", "Київ", 3, 2100, "wifi breakfast parking ac pets", "вул. Володимирська, 8", r"софі"),
    ("Лаврський", "Київ", 2, 1100, "wifi ac", "вул. Лаврська, 15", r"лаврськ"),
    ("Золотий Лев", "Львів", 4, 2900, "wifi breakfast spa restaurant pets ac cot free_cancel", "пл. Ринок, 4", r"золотий лев"),
    ("Ратуша Інн", "Львів", 3, 1800, "wifi breakfast ac parking", "вул. Руська, 10", r"ратуш"),
    ("Бруківка", "Львів", 2, 1000, "wifi pets", "вул. Краківська, 31", r"бруківк"),
    ("Чорноморська Перлина", "Одеса", 4, 3500, "wifi breakfast pool spa parking restaurant transfer ac gym", "Французький бульвар, 60", r"перлин"),
    ("Дюк Хаус", "Одеса", 3, 1900, "wifi breakfast ac", "вул. Дерибасівська, 12", r"дюк"),
    ("Салтівський Парк", "Харків", 3, 1700, "wifi breakfast parking ac", "просп. Науки, 40", r"салтівськ"),
    ("Каразін Плаза", "Харків", 4, 2600, "wifi breakfast gym restaurant ac pool", "майдан Свободи, 5", r"каразін"),
    ("Дніпро Гранд", "Дніпро", 4, 2700, "wifi breakfast pool spa parking ac restaurant", "просп. Яворницького, 70", r"дніпро гранд|гранд"),
    ("Стрілка", "Дніпро", 3, 1500, "wifi parking ac", "наб. Перемоги, 2", r"стрілк"),
    ("Карпатський Затишок", "Буковель", 4, 4200, "wifi breakfast spa pool restaurant transfer pets parking", "смт Поляниця, 18", r"затишок|карпатськ"),
    ("Смерека", "Буковель", 3, 2400, "wifi breakfast parking pets", "смт Поляниця, 7", r"смерек"),
    ("Старий Замок", "Ужгород", 3, 1600, "wifi breakfast parking ac pets", "пл. Корятовича, 3", r"замок"),
    ("Галицька Брама", "Івано-Франківськ", 3, 1700, "wifi breakfast parking ac", "вул. Незалежності, 21", r"галицьк|брам"),
    ("Влтава Палас", "Прага", 4, 5200, "wifi breakfast spa gym ac restaurant free_cancel", "Vodičkova 12", r"влтав"),
    ("Карлів Двір", "Прага", 3, 3300, "wifi breakfast ac", "Karlova 5", r"карлів"),
    ("Вісла Центр", "Варшава", 4, 4800, "wifi breakfast gym ac restaurant", "Marszałkowska 30", r"вісл"),
    ("Дунай Імперіал", "Відень", 5, 7500, "wifi breakfast spa pool gym ac restaurant transfer free_cancel", "Kärntner Ring 9", r"дунай"),
]
HOTELS = [dict(id=i, name=n, city=c, stars=s, base=p, amen=set(a.split()), address=ad, pat=pt)
          for i, (n, c, s, p, a, ad, pt) in enumerate(_RAW)]
CITIES = sorted({h["city"] for h in HOTELS})


def price(hotel, room=None):
    """Ціна за ніч для вибраного типу номера (за замовчуванням - стандарт)."""
    return round(hotel["base"] * ROOM_MULT.get(room or "стандарт", 1.0) / 10) * 10


def money(x):
    return f"{x:,}".replace(",", " ") + " грн"


def hotel_line(h, room=None):
    return f"«{h['name']}» {'★' * h['stars']} ({h['city']}) — {money(price(h, room))}/ніч"


# =====================================================================
# 2. NLU, частина 1: класифікація намірів (машинне навчання)
# =====================================================================
def _norm(text):
    """Нормалізація: нижній регістр, числа -> маркер, прибираємо зайве."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"\d+", " num ", t)
    return re.sub(r"[^\w\s'-]", " ", t)


class IntentClassifier:
    """TF-IDF (символьні n-грами + слова) -> логістична регресія."""

    def __init__(self, path=DATASET):
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.texts = [_norm(r["text"]) for r in rows]
        self.labels = [r["intent"] for r in rows]
        self.model = self.build()
        self.model.fit(self.texts, self.labels)

    @staticmethod
    def build():
        feats = make_union(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
        )
        return make_pipeline(feats, LogisticRegression(C=20, max_iter=3000))

    def predict(self, text):
        proba = self.model.predict_proba([_norm(text)])[0]
        i = proba.argmax()
        return self.model.classes_[i], float(proba[i])


# =====================================================================
# 3. NLU, частина 2: виділення сутностей (правила + словники)
# =====================================================================
CITY_PATTERNS = {
    "Київ": r"київ|києв", "Львів": r"льв[іо]в", "Одеса": r"одес", "Харків": r"харк",
    "Дніпро": r"дніпр", "Буковель": r"буковел", "Ужгород": r"ужгород",
    "Івано-Франківськ": r"франківськ", "Прага": r"\b(?:прага|празі|прагу|праги)\b",
    "Варшава": r"варша", "Відень": r"\bвідн[іяю]|\bвідень",
}
MONTHS = {"січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
          "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12}
WEEKDAYS = ["понеділок", "вівторок", "середа", "четвер", "п'ятниця", "субота", "неділя"]
NUMWORDS = {"один": 1, "одна": 1, "одну": 1, "два": 2, "дві": 2, "двоє": 2, "три": 3, "троє": 3,
            "чотири": 4, "четверо": 4, "п'ять": 5, "шість": 6, "сім": 7, "вісім": 8,
            "дев'ять": 9, "десять": 10}
AMENITY_PATTERNS = {
    "wifi": r"wi-?fi|вай-?фай|інтернет", "breakfast": r"сніданк", "pool": r"басейн",
    "parking": r"паркінг|парковк|стоянк", "pets": r"тварин|собак|песик|кішк",
    "spa": r"\bспа\b", "gym": r"тренажер|спортзал", "ac": r"кондиціонер",
    "restaurant": r"ресторан", "transfer": r"трансфер", "cot": r"ліжечк",
    "free_cancel": r"безкоштовн\w* скасуван",
}
ROOM_PATTERNS = {"люкс": r"люкс", "двомісний": r"двомісн", "одномісний": r"одномісн",
                 "сімейний": r"сімейн\w* номер|номер\w* для сім", "стандарт": r"стандарт"}


def _date(today, month, day):
    try:
        d = dt.date(today.year, month, day)
    except ValueError:
        return None
    return d if d >= today else d.replace(year=today.year + 1)


def fmt_date(d):
    return f"{d.strftime('%d.%m.%Y')} ({WEEKDAYS[d.weekday()]})"


def extract_entities(text, today=None):
    """Повертає словник сутностей: city, date, nights, guests, room, budget,
    booking_id, hotel, ordinal, this, amenity (список), name."""
    today = today or dt.date.today()
    t = text.lower().replace("’", "'")
    ent = {}

    for city, pat in CITY_PATTERNS.items():                       # місто
        if re.search(pat, t):
            ent["city"] = city
            break

    m = re.search(r"(\d{1,2})\s+(" + "|".join(MONTHS) + ")", t)   # дата
    m2 = re.search(r"\b(\d{1,2})[./](\d{1,2})\b", t)
    d = None
    if m:
        d = _date(today, MONTHS[m.group(2)], int(m.group(1)))
    elif m2:
        d = _date(today, int(m2.group(2)), int(m2.group(1)))
    elif "післязавтра" in t:
        d = today + dt.timedelta(days=2)
    elif "завтра" in t:
        d = today + dt.timedelta(days=1)
    elif "сьогодні" in t:
        d = today
    elif "вихідні" in t:
        d = today + dt.timedelta(days=(5 - today.weekday()) % 7)
    elif re.search(r"наступн\w* тижн|наступн\w* понеділ", t):
        d = today + dt.timedelta(days=7 - today.weekday())
    if d:
        ent["date"] = d

    m = re.search(r"(\d+)\s*(?:ніч|ночі|ночей|діб|доб|дн)", t)    # кількість ночей
    m2 = re.search(r"(" + "|".join(NUMWORDS) + r")\s+(?:ніч|ночі|ночей|дні|днів)", t)
    if m:
        ent["nights"] = int(m.group(1))
    elif m2:
        ent["nights"] = NUMWORDS[m2.group(1)]
    elif re.search(r"\bтиждень\b|на тиждень", t):
        ent["nights"] = 7

    m = re.search(r"(\d+)\s*(?:гост|осіб|особи|людин|дорослих|чол)", t)   # гості
    if m:
        ent["guests"] = int(m.group(1))
    elif re.search(r"для двох|на двох|вдвох|\bдвоє\b|нас дво", t):
        ent["guests"] = 2
    elif re.search(r"для трьох|на трьох|втрьох|\bтроє\b|нас тро", t):
        ent["guests"] = 3
    elif re.search(r"для чотирьох|на чотирьох|\bчетверо\b|нас четверо", t):
        ent["guests"] = 4
    elif re.search(r"нас\s+(\d+)", t):
        ent["guests"] = int(re.search(r"нас\s+(\d+)", t).group(1))
    elif re.search(r"на одну людину|одну людину|\bсам\b|\bсама\b", t):
        ent["guests"] = 1

    for room, pat in ROOM_PATTERNS.items():                       # тип номера
        if re.search(pat, t):
            ent["room"] = room
            break

    m = (re.search(r"(?:до|не більше|максимум)\s*(\d{3,6})", t)
         or re.search(r"(\d{3,6})\s*(?:грн|гривень|₴)", t))
    if m:
        ent["budget"] = int(m.group(1))

    m = re.search(r"\b(bk\s?-?\s?\d{4})\b", t) or re.search(r"(?:номер|№|#)\s*(\d{4})\b", t)
    if m:
        ent["booking_id"] = "BK" + re.sub(r"\D", "", m.group(1))

    for h in HOTELS:                                              # назва готелю
        if re.search(h["pat"], t):
            ent["hotel"] = h["id"]
            break
    if re.search(r"\bперш\w+|\b1-?й\b", t):
        ent["ordinal"] = 0
    elif re.search(r"\bдруг\w+|\b2-?й\b", t):
        ent["ordinal"] = 1
    elif re.search(r"\bтрет\w+|\b3-?й\b", t):
        ent["ordinal"] = 2
    if re.search(r"\bцей\b|цього|цьому|\bйого\b|\bтут\b|\bтам\b", t):
        ent["this"] = True

    am = [k for k, pat in AMENITY_PATTERNS.items() if re.search(pat, t)]
    if am:
        ent["amenity"] = am

    m = re.search(r"(?:мене звати|мене кличуть)\s+([а-яіїєґ'-]+)", t)
    if m:
        ent["name"] = m.group(1).capitalize()
    return ent


# =====================================================================
# 4. NLG: шаблони відповідей
# =====================================================================
def pick(*variants):
    return random.choice(variants)


YES = re.compile(r"^\s*(так|да|ага|угу|ок|окей|добре|підтверджую|підтверджуй|звісно|авжеж|давай|вірно|yes|y)\b")
NO = re.compile(r"^\s*(ні|нє|не\b|no|n\b|відміна|стоп)")


# =====================================================================
# 5. ДІАЛОГОВИЙ МЕНЕДЖЕР (пам'ять діалогу)
# =====================================================================
class Bot:
    def __init__(self):
        self.clf = IntentClassifier()
        self.name = None                    # ім'я користувача (пам'ять)
        self.slots = {}                     # city, date, nights, guests, room, budget
        self.hotel = None                   # обраний готель (id)
        self.results = []                   # останній показаний список готелів (id)
        self.bookings = {}                  # BKxxxx -> словник броні
        self.form = None                    # "booking" | "search" | "cancel"
        self.awaiting = None                # який слот чи підтвердження очікуємо
        self.cancel_id = None
        self.history = []                   # (хто, текст) - історія діалогу
        self.last_debug = {}

    # ---------- допоміжне ----------
    def hello_name(self):
        return f", {self.name}" if self.name else ""

    def reset_form(self):
        self.form = self.awaiting = self.cancel_id = None

    def clear_booking_data(self):
        for k in ("date", "nights", "guests"):
            self.slots.pop(k, None)
        self.hotel = None
        self.reset_form()

    def current_hotel(self):
        return HOTELS[self.hotel] if self.hotel is not None else None

    # ---------- головний метод ----------
    def respond(self, text):
        text = text.strip()
        ent = extract_entities(text)
        intent, conf = self.clf.predict(text)
        t = text.lower()

        # правила поверх ML (гібридний підхід)
        if ent.get("amenity") and intent not in ("search_hotel", "book_hotel") and conf < 0.75:
            intent = "hotel_info"
        if (ent.get("amenity") and (self.results or self.hotel is not None)
                and re.search(r"\bчи\b|(^|\s)є\b", t)
                and not re.search(r"знайди|шукаю|покажи|порадь|підбери", t)):
            intent = "hotel_info"
        if ent.get("booking_id") and conf < 0.6 and self.awaiting != "booking_id":
            intent = "cancel_booking"
        self.last_debug = {"intent": intent, "conf": round(conf, 2),
                           "entities": {k: (fmt_date(v) if isinstance(v, dt.date) else v)
                                        for k, v in ent.items()}}
        self.history.append(("user", text))

        if ent.get("name"):
            self.name = ent["name"]
        self.resolve_hotel(ent)
        for k in ("city", "date", "nights", "guests", "room", "budget"):
            if k in ent:
                self.slots[k] = ent[k]
        if self.hotel is not None:
            self.slots["city"] = HOTELS[self.hotel]["city"]

        reply = self.dispatch(text, t, intent, conf, ent)
        self.history.append(("bot", reply))
        return reply

    def resolve_hotel(self, ent):
        """Хто такий «цей готель», «перший варіант», назва готелю."""
        if "hotel" in ent:
            self.hotel = ent["hotel"]
        elif "ordinal" in ent and ent["ordinal"] < len(self.results):
            self.hotel = self.results[ent["ordinal"]]
        elif ent.get("this") and self.hotel is None and len(self.results) == 1:
            self.hotel = self.results[0]

    def dispatch(self, text, t, intent, conf, ent):
        # 1) відповідь на запитання про підтвердження
        if self.awaiting in ("confirm_booking", "confirm_cancel"):
            r = self.handle_confirmation(t, ent)
            if r:
                self.last_debug["intent"] = "відповідь на підтвердження (правило ДМ)"
                return r
        # 2) бот очікує конкретний слот (місто, дату, ночі...)
        if self.awaiting and self.awaiting not in ("confirm_booking", "confirm_cancel"):
            slot = self.awaiting
            if self.fill_awaiting(t, ent):
                self.last_debug["intent"] = f"відповідь на запитання «{slot}» (правило ДМ)"
                return self.continue_form()
            if intent in ("ask_price", "hotel_info") and conf >= CONF_THRESHOLD:
                ans = self.handlers()[intent](ent)
                pr = self.prompt_awaiting()
                return ans if ans.endswith(pr) else ans + "\n\n" + pr
            if intent in ("goodbye", "cancel_booking", "thanks", "greeting", "help") and conf >= 0.5:
                self.reset_form()      # користувач передумав - перериваємо форму
            else:
                return pick("Мені не вистачає відповіді на попереднє запитання. ",
                            "Не зовсім зрозумів. ") + self.prompt_awaiting()
        if conf < CONF_THRESHOLD:
            return pick("Вибачте, я не зрозумів. Спробуйте переформулювати, наприклад: "
                        "«знайди готель у Львові» або «забронюй номер на завтра».",
                        "Не впевнений, що правильно вас розумію. Я вмію шукати готелі, бронювати, "
                        "казати ціни, скасовувати бронь. Напишіть «що ти вмієш?», щоб дізнатися більше.")
        return self.handlers()[intent](ent)

    def handlers(self):
        return {"greeting": self.h_greeting, "goodbye": self.h_goodbye, "thanks": self.h_thanks,
                "help": self.h_help, "search_hotel": self.h_search, "book_hotel": self.h_book,
                "ask_price": self.h_price, "cancel_booking": self.h_cancel,
                "hotel_info": self.h_info}

    # ---------- прості наміри ----------
    def h_greeting(self, ent):
        return pick(f"Привіт{self.hello_name()}! Я допоможу знайти й забронювати готель. З чого почнемо?",
                    f"Вітаю{self.hello_name()}! Шукаєте готель чи хочете забронювати номер?")

    def h_goodbye(self, ent):
        extra = " Ваші бронювання збережено." if self.bookings else ""
        return pick(f"До побачення{self.hello_name()}! Гарної подорожі!{extra}",
                    f"Бувайте{self.hello_name()}! Звертайтеся, якщо знадобиться допомога.{extra}")

    def h_thanks(self, ent):
        return pick("Будь ласка! Звертайтеся ще.", "Радий допомогти! Щось іще?",
                    "Нема за що. Можу ще щось підказати?")

    def h_help(self, ent):
        return ("Я вмію:\n"
                "  • шукати готелі («знайди готель у Львові до 3000 грн»);\n"
                "  • бронювати номер («забронюй номер на завтра на 3 ночі для двох»);\n"
                "  • казати ціни («скільки коштує люкс?»);\n"
                "  • розповідати про готель («чи є басейн?», «о котрій заселення?»);\n"
                "  • скасовувати бронювання («скасуй бронь BK1234»).\n"
                f"Доступні міста: {', '.join(CITIES)}.")

    # ---------- пошук ----------
    def h_search(self, ent):
        self.form = "search"
        if "city" not in self.slots:
            self.awaiting = "city"
            m = re.search(r"\b(?:у|в)\s+([А-ЯІЇЄҐ][а-яіїєґ'-]+)", self.history[-1][1])
            pre = f"Міста «{m.group(1)}» поки немає в моїй базі. " if m else ""
            return pre + self.prompt_awaiting()
        return self.do_search(ent.get("amenity"))

    def do_search(self, amenities=None):
        city, budget, room = self.slots["city"], self.slots.get("budget"), self.slots.get("room")
        found = [h for h in HOTELS if h["city"] == city]
        if budget:
            found = [h for h in found if price(h, room) <= budget]
        if amenities:
            found = [h for h in found if set(amenities) <= h["amen"]]
        self.reset_form()
        if not found:
            self.results = []
            return (f"У місті {city} не знайшлося готелів за цими умовами"
                    + (f" (бюджет до {money(budget)})" if budget else "")
                    + ". Спробуйте збільшити бюджет або змінити умови.")
        found.sort(key=lambda h: price(h, room))
        self.results = [h["id"] for h in found]
        if len(found) == 1:
            self.hotel = found[0]["id"]
        lines = [f"{i}. {hotel_line(h, room)}" for i, h in enumerate(found, 1)]
        tail = ("Скажіть, наприклад, «забронюй перший варіант» або «чи є там басейн?»."
                if len(found) > 1 else "Можу забронювати його — просто скажіть «забронюй».")
        return f"Ось що є у місті {city}:\n" + "\n".join(lines) + "\n" + tail

    # ---------- бронювання ----------
    def h_book(self, ent):
        self.form = "booking"
        return self.continue_form()

    def continue_form(self):
        if self.form == "search":
            return self.do_search()
        if self.form == "cancel":
            return self.h_cancel({})
        return self.advance_booking()

    def advance_booking(self):
        s = self.slots
        if "city" not in s:
            self.awaiting = "city"
            return self.prompt_awaiting()
        if self.hotel is None:
            cands = [h for h in HOTELS if h["city"] == s["city"]]
            if s.get("budget"):
                cands = [h for h in cands if price(h, s.get("room")) <= s["budget"]] or cands
            self.results = [h["id"] for h in cands]
            if len(cands) == 1:
                self.hotel = cands[0]["id"]
            else:
                self.awaiting = "hotel"
                return self.prompt_awaiting()
        for slot in ("date", "nights", "guests"):
            if slot not in s:
                self.awaiting = slot
                return self.prompt_awaiting()
        h = self.current_hotel()
        room = s.get("room")
        per, total = price(h, room), price(h, room) * s["nights"]
        self.awaiting = "confirm_booking"
        return (f"Перевірте, будь ласка, бронювання:\n"
                f"  Готель: «{h['name']}» {'★' * h['stars']}, {h['city']}\n"
                f"  Заїзд: {fmt_date(s['date'])}, ночей: {s['nights']}, гостей: {s['guests']}\n"
                f"  Номер: {room or 'стандарт'} — {money(per)}/ніч, разом {money(total)}\n"
                f"Підтверджуєте? (так / ні)")

    def prompt_awaiting(self):
        a = self.awaiting
        if a == "city":
            return pick("У якому місті шукаємо? ", "Вкажіть, будь ласка, місто. ") + f"Доступні: {', '.join(CITIES)}."
        if a == "hotel":
            lines = [f"{i}. {hotel_line(HOTELS[i_], self.slots.get('room'))}" for i, i_ in enumerate(self.results, 1)]
            return f"Який готель у місті {self.slots['city']} обираєте?\n" + "\n".join(lines) + "\nНапишіть назву або «перший», «другий»."
        if a == "date":
            return pick("На яку дату заїзд? (наприклад, «завтра» або «15 грудня»)", "Коли плануєте заїзд?")
        if a == "nights":
            return pick("Скільки ночей плануєте залишитись?", "На скільки ночей бронюємо?")
        if a == "guests":
            return pick("Скільки гостей буде проживати?", "Для скількох гостей номер?")
        if a == "booking_id":
            return "Вкажіть номер бронювання (наприклад, BK1234)."
        return ""

    def fill_awaiting(self, t, ent):
        """Чи дала відповідь користувача очікуваний слот."""
        a = self.awaiting
        bare = re.fullmatch(r"\s*(\d+|" + "|".join(NUMWORDS) + r")\s*", t)
        if bare:
            v = bare.group(1)
            v = int(v) if v.isdigit() else NUMWORDS[v]
            if a in ("nights", "guests"):
                self.slots[a] = v
        if a == "booking_id" and "booking_id" in ent:
            self.cancel_id = ent["booking_id"]
            self.awaiting = None
            return True
        ok = {"city": "city" in self.slots, "hotel": self.hotel is not None,
              "date": "date" in self.slots, "nights": "nights" in self.slots,
              "guests": "guests" in self.slots}.get(a, False)
        if ok:
            self.awaiting = None
        return ok

    def handle_confirmation(self, t, ent):
        if self.awaiting == "confirm_booking":
            if YES.match(t):
                return self.make_booking()
            if NO.match(t):
                self.clear_booking_data()
                return "Гаразд, бронювання не створено. Дані очищено. Чим ще можу допомогти?"
            if any(k in ent for k in ("date", "nights", "guests", "room", "hotel")):
                return self.advance_booking()      # користувач уточнив деталі
            return "Підтвердіть, будь ласка: «так» або «ні»."
        if self.awaiting == "confirm_cancel":
            if YES.match(t):
                bid = self.cancel_id
                self.bookings.pop(bid, None)
                self.reset_form()
                return f"Бронювання {bid} скасовано. Кошти буде повернено згідно з умовами готелю."
            if NO.match(t):
                self.reset_form()
                return "Добре, бронювання залишаю без змін."
            return "Скасувати бронювання? (так / ні)"
        return None

    def make_booking(self):
        s, h = self.slots, self.current_hotel()
        while True:
            bid = f"BK{random.randint(1000, 9999)}"
            if bid not in self.bookings:
                break
        total = price(h, s.get("room")) * s["nights"]
        self.bookings[bid] = {"hotel": h["name"], "city": h["city"], "date": s["date"],
                              "nights": s["nights"], "guests": s["guests"], "total": total}
        self.clear_booking_data()
        return (f"Готово! Бронювання {bid} підтверджено: «{h['name']}», "
                f"{fmt_date(self.bookings[bid]['date'])}, разом {money(total)}.\n"
                f"Збережіть номер {bid}, він знадобиться для скасування.")

    # ---------- скасування ----------
    def h_cancel(self, ent):
        self.form = "cancel"
        bid = ent.get("booking_id") or self.cancel_id
        if not self.bookings:
            self.reset_form()
            return "У мене немає активних бронювань, які можна скасувати."
        if bid is None and len(self.bookings) == 1:
            bid = next(iter(self.bookings))
        if bid is None:
            self.awaiting = "booking_id"
            return "Яке бронювання скасувати? Активні: " + ", ".join(self.bookings) + "."
        if bid not in self.bookings:
            self.awaiting = "booking_id"
            return f"Бронювання {bid} не знайдено. Активні: {', '.join(self.bookings)}."
        b = self.bookings[bid]
        self.cancel_id, self.awaiting = bid, "confirm_cancel"
        return f"Скасувати бронювання {bid} («{b['hotel']}», {fmt_date(b['date'])})? (так / ні)"

    # ---------- ціни та інформація ----------
    def h_price(self, ent):
        room = self.slots.get("room")
        h = self.current_hotel()
        if h:
            p = price(h, room)
            n = self.slots.get("nights")
            tail = f" За {n} ноч. разом {money(p * n)}." if n else ""
            return f"«{h['name']}»: номер «{room or 'стандарт'}» коштує {money(p)} за ніч.{tail}"
        if self.results:
            return "Ціни за ніч (" + (room or "стандарт") + "):\n" + "\n".join(
                f"  • «{HOTELS[i]['name']}» — {money(price(HOTELS[i], room))}" for i in self.results)
        city = self.slots.get("city")
        if city:
            ps = [price(h_, room) for h_ in HOTELS if h_["city"] == city]
            return f"У місті {city} номер коштує від {money(min(ps))} до {money(max(ps))} за ніч."
        self.form, self.awaiting = "search", "city"
        return "Щоб назвати ціну, мені потрібно місто. " + self.prompt_awaiting()

    def h_info(self, ent):
        am = ent.get("amenity")
        hotels = [self.current_hotel()] if self.hotel is not None else [HOTELS[i] for i in self.results]
        if not hotels:
            return "Про який готель розповісти? Спочатку знайдіть готель, наприклад: «знайди готель у Львові»."
        out = []
        q = self.history[-1][1].lower()
        for h in hotels:
            if re.search(r"заселен|виселен|о котрій|до котрої", q):
                out.append(f"«{h['name']}»: заселення з 14:00, виселення до 12:00.")
            elif re.search(r"адрес|де знаходиться|де розташован", q):
                out.append(f"«{h['name']}»: {h['city']}, {h['address']}.")
            elif am:
                parts = [("так, є " + AMENITY_NAMES[a]) if a in h["amen"] else ("ні, " + AMENITY_GEN[a] + " немає")
                         for a in am]
                out.append(f"«{h['name']}»: " + "; ".join(parts) + ".")
            else:
                zs = ", ".join(AMENITY_NAMES[a] for a in sorted(h["amen"]))
                out.append(f"«{h['name']}» {'★' * h['stars']}, {h['address']}. Заселення з 14:00, виселення до 12:00. "
                           f"Зручності: {zs}.")
        return "\n".join(out)


# =====================================================================
# 6. ЗАПУСК: консоль, демо, оцінка якості
# =====================================================================
DEMO = [
    "Привіт, мене звати Олег",
    "Знайди готель у Львові до 3000 грн",
    "А там є басейн?",
    "Скільки коштує другий?",
    "Забронюй перший варіант на завтра",
    "3 ночі",
    "Нас двоє",
    "так",
    "Дякую!",
    "Скасуй бронювання",
    "так",
    "Бувай",
]


def evaluate():
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    clf = IntentClassifier()
    pred = cross_val_predict(clf.build(), clf.texts, clf.labels,
                             cv=StratifiedKFold(5, shuffle=True, random_state=1))
    print(f"Приклади: {len(clf.texts)}, класів: {len(set(clf.labels))}")
    print(f"Точність (5-fold крос-валідація): {accuracy_score(clf.labels, pred):.3f}\n")
    print(classification_report(clf.labels, pred, digits=3, zero_division=0))

    # незалежний тест: нові фрази, яких немає в навчальному наборі
    path = os.path.join(HERE, "test_set.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ok, bad = 0, []
        for r in rows:
            got, conf = clf.predict(r["text"])
            if got == r["intent"]:
                ok += 1
            else:
                bad.append((r["text"], r["intent"], got, round(conf, 2)))
        print(f"\nНезалежний тестовий набір: {ok}/{len(rows)} = {ok / len(rows):.3f}")
        for text, exp, got, c in bad:
            print(f"  помилка: «{text}» очікувалось {exp}, отримано {got} ({c})")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="ЛР №8: чат-бот бронювання готелів")
    ap.add_argument("--debug", action="store_true", help="показувати наміри та сутності")
    ap.add_argument("--demo", action="store_true", help="автоматичний демонстраційний діалог")
    ap.add_argument("--eval", action="store_true", help="оцінка якості класифікатора")
    args = ap.parse_args()
    if args.eval:
        return evaluate()

    bot = Bot()
    print("=" * 60)
    print(" Бот-консультант з бронювання готелів (для виходу: «вихід»)")
    print("=" * 60)
    script = iter(DEMO) if args.demo else None
    while True:
        try:
            if script:
                msg = next(script)
                print(f"\nВи: {msg}")
            else:
                msg = input("\nВи: ")
        except (StopIteration, EOFError, KeyboardInterrupt):
            break
        if not msg.strip():
            continue
        if msg.strip().lower() in ("вихід", "exit", "quit"):
            print("Бот: До побачення!")
            break
        reply = bot.respond(msg)
        if args.debug:
            d = bot.last_debug
            print(f"   [NLU] намір={d['intent']} ({d['conf']}), сутності={d['entities']}")
        print("Бот: " + reply)


if __name__ == "__main__":
    main()
