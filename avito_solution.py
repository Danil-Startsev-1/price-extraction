#!/usr/bin/env python3
"""Train the Avito price extraction solution and write a checked submission."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

# Находим все записи, похожие на цену. Пока сюда попадут и лишние числа, например год или пробег.
space = r"[ \t\u00a0\u202f]*"
currency = r"(?:₽|руб(?:лей|ля|ль)?\b\.?|р\b\.?)(?:/мес\b)?"
million = r"(?:млн|мил(?:лион(?:а|ов)?)?)\b\.?"
scale = rf"(?:{million}|(?:тыс(?:яч(?:а|и|у)?)?|тыщ|мл|тр|т|к)\b\.?)"
amount_pattern = re.compile(rf"(?P<number>\d+(?:[.,]\d+|[ '’\u00a0\u202f]\d{{3}}(?!\d))*)"rf"(?:{space}{million}[ \t\u00a0\u202f]+\d{{1,3}}\b"
    rf"|{space}(?:{scale}(?:{space}{currency})?|{currency}))?",re.IGNORECASE,)


def collect_candidates(payload):
    candidates = []

    for message_index, message in enumerate(json.loads(payload)):
        text = message["text"]
        clean_text = re.sub(r"<[^>]+>", lambda m: " " * len(m.group()), text)
        for match in amount_pattern.finditer(clean_text):
            candidates.append({"amount": match.group(),           # Например, "5к"
                "number": match.group("number"),                  # Например, "5"
                "message_index": message_index, "start": match.start(),"end": match.end(),
                "side": message["side"],"text": text,
            })
    return candidates


# Собираем по строке на каждый вариант ответа. На val проверяем, есть ли среди вариантов цена из разметки.

def make_candidate_table(df, training=False):
    rows = []

    for row in df.itertuples(index=False):
        messages = json.loads(row.payload)
        target = str(row.target).strip() if "target" in df.columns else None
        candidates = collect_candidates(row.payload)

        options = [{"answer": "NONE","context": " ".join(f'{message["side"]}: {message["text"]}'
                for message in messages),}]

        for candidate in candidates:
            i = candidate["message_index"]
            nearby = messages[max(0, i - 2):i + 3]
            context = " ".join(f'{message["side"]}: {message["text"]}'
                for message in nearby)
            text = candidate["text"]
            start, end = candidate["start"], candidate["end"]
            marked_text = (f"{text[:start]} НАЧАЛО_СУММЫ "
                f"{text[start:end]} КОНЕЦ_СУММЫ {text[end:]}")

            answers = [candidate["amount"],
                candidate["amount"].rstrip("."),candidate["number"],]
            for answer in dict.fromkeys(answers):
                options.append({"answer": answer,
                    "context": (f"Сумма: {answer}. "
                        f'Реплика: {candidate["side"]}: {marked_text}. '
                        f"Контекст: {context}"),})

        # Для обучения на кандидатах нужна хотя бы одна положительная метка.
        if training and all(option["answer"] != target for option in options):
            continue

        for option in options:
            rows.append({"chat_id": row.chat_id,**option,
                "label": int(option["answer"] == target),})
    return pd.DataFrame(rows, columns=["chat_id", "answer", "context", "label"])


# Проверяем простой признак: участник прямо называет бюджет рядом с найденной ценой.

budget_cue = re.compile( r"\b(?:бюджет|располагаю|располагаем|"
    r"(?:могу|можем|готов[аы]?)\s+заплатить)\b" r"[^\d.!?\n]{0,30}$",  re.IGNORECASE,)

def has_explicit_budget(payload, answer):
    if pd.isna(answer):
        return False

    for candidate in collect_candidates(payload):
        variants = { candidate["amount"], candidate["amount"].rstrip("."), candidate["number"],}

        if answer in variants:
            start = candidate["start"]
            before_amount = candidate["text"][max(0, start - 70):start]
            if budget_cue.search(before_amount):
                return True

    return False


# Пробуем взять большую из двух похожих ставок, если обе назвал один участник и модель уверена в обеих.
plain_price = re.compile( r"(?P<digits>\d+(?:[ \u00a0\u202f]\d{3})*)"  r"(?:\s*(?:₽|руб(?:лей|ля|ль)?))?",  re.IGNORECASE,)
def comparable_price(answer):
    match = plain_price.fullmatch(answer.strip().rstrip("."))
    if match is None:
        return None
    return int(re.sub(r"\s", "", match["digits"]))


# Добавляем варианты записи цены словами, сокращениями и с обозначением валюты.
transport_money = re.compile(r"(?<!\w)\d+(?:[.,]\d+|[ ’'\u00a0\u202f]\d{3})*"
    r"[ \t\u00a0\u202f]*(?:(?:лям(?:а|ов)?|мр|м)\b|\$)",re.IGNORECASE,)
numeral = (r"(?:один|два|две|три|четыре|пять|шесть|семь|восемь|девять"r"|десять|двадцать|тридцать|сорок|пятьдесят|шестьдесят"
    r"|семьдесят|восемьдесят|девяносто|сто|двести|триста"r"|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот)")
transport_word_money = re.compile(rf"\b(?:{numeral}[ \t]+){{0,3}}"rf"(?:миллион(?:а|ов)?|тысяч(?:а|и)?)"rf"(?:[ \t]+{numeral})?\b", re.IGNORECASE,)
def collect_transport_candidates(payload):
    candidates = collect_candidates(payload)
    seen = {(c["message_index"], c["start"], c["end"])
        for c in candidates}

    for i, message in enumerate(json.loads(payload)):
        text = message["text"]
        clean_text = re.sub(r"<[^>]+>", lambda m: " " * len(m.group()), text)
        for pattern in (transport_money, transport_word_money):
            for match in pattern.finditer(clean_text):
                span = (i, match.start(), match.end())
                if span in seen:
                    continue
                seen.add(span)
                candidates.append({ "amount": match.group(), "number": match.group(),"message_index": i, "start": match.start(),
                    "end": match.end(), "side": message["side"], "text": text, })

    return candidates


# Для каждого числа отдельно смотрим слова до и после него, а также соседние реплики.

def tagged_words(text, prefix, limit=24, take_last=False):
    words = re.findall(r"[а-яёa-z0-9]+", text.lower())
    words = words[-limit:] if take_last else words[:limit]
    return [f"{prefix}_{word}" for word in words]
def make_local_candidate_rows(df):
    rows = []
    for row in df.itertuples(index=False):
        messages = json.loads(row.payload)
        target = str(row.target).strip()

        for candidate in collect_candidates(row.payload):
            i = candidate["message_index"]
            start, end = candidate["start"], candidate["end"]
            text = candidate["text"]
            features = [f"категория_{row.vertical}",f"сторона_{candidate['side']}",]
            # Отдельно кодируем слова до и после конкретной суммы.
            features += tagged_words(text[:start], "до", limit=12, take_last=True)
            features += tagged_words(text[end:], "после", limit=12)
            if i > 0:
                previous = messages[i - 1]
                features.append(f"предыдущая_сторона_{previous['side']}")
                features += tagged_words(previous["text"], "пред", take_last=True)
            if i + 1 < len(messages):
                following = messages[i + 1]
                features.append(f"следующая_сторона_{following['side']}")
                features += tagged_words(following["text"], "след")
            for answer in dict.fromkeys([
                candidate["amount"],candidate["amount"].rstrip("."),candidate["number"],]):
                answer_format = re.sub(r"\d", "0", answer)
                answer_format = re.sub(r"\s+", "_", answer_format)

                rows.append({ "chat_id": row.chat_id, "answer": answer, "text": " ".join(features + [f"формат_{answer_format}"]), "label": int(answer == target),})

    return pd.DataFrame(rows)


# Описываем модели для разбиений train и признаки для CatBoost.
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

CATEGORIES = ("Goods", "Realty", "Services", "Transport")
KEYS = ["chat_id", "answer"]
NON_FEATURES = {"chat_id", "answer", "label", "vertical", "base"}
baseline_functions = {
    "make_candidate_table": make_candidate_table,
    "make_local_candidate_rows": make_local_candidate_rows,
}

def fit_fold_models(train, val):
    train_candidates = make_candidate_table(train, training=True)
    val_candidates = make_candidate_table(val)

    # Обучаем модель, которая по переписке целиком оценивает, была ли предложена цена.

    def dialogue_text(payload):
        return "\n".join(
            f'сторона_{message["side"]}: {message["text"]}'
            for message in json.loads(payload)
        )


    offer_detector = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000),
        LogisticRegression(max_iter=500),
    )

    offer_detector.fit(
        train["payload"].map(dialogue_text),
        train["target"].str.strip().ne("NONE"),
    )

    # Готовим словесные и символьные признаки для каждой найденной записи цены.

    positive_chats = train_candidates.loc[
        train_candidates["answer"].ne("NONE") & train_candidates["label"].eq(1),
        "chat_id",
    ]

    rank_train = train_candidates.loc[
        train_candidates["answer"].ne("NONE")
        & train_candidates["chat_id"].isin(positive_chats)
    ].reset_index(drop=True)

    rank_val = val_candidates.loc[val_candidates["answer"].ne("NONE")].copy()

    amount_model = make_pipeline(
        FeatureUnion([
            ("words", TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=60_000
            )),
            ("chars", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=40_000
            )),
        ]),
        LogisticRegression(max_iter=500),
    )
    amount_model.fit(rank_train["context"], rank_train["label"])

    text_features = amount_model.named_steps["featureunion"]
    train_features = text_features.transform(rank_train["context"])

    # Сравниваем варианты внутри одного чата. Учим модель ставить правильную цену выше других найденных чисел.

    positive_indices = []
    negative_indices = []

    for _, group in rank_train.groupby("chat_id", sort=False):
        positives = group.index[group["label"].eq(1)].tolist()
        negatives = group.index[group["label"].eq(0)].tolist()
        for positive in positives:
            positive_indices.extend([positive] * len(negatives))
            negative_indices.extend(negatives)

    # Обе перестановки пары дают примеры двух классов.
    differences = train_features[positive_indices] - train_features[negative_indices]
    pair_features = vstack([differences, -differences], format="csr")
    pair_labels = np.repeat([1, 0], differences.shape[0])

    pair_model = LogisticRegression(fit_intercept=False, max_iter=500)
    pair_model.fit(pair_features, pair_labels)

    # Добавляем к обучению числа из чатов с ответом NONE. Модель должна отличать предложение цены от других чисел.

    # Берём числовые варианты из всех обучающих чатов, включая чаты с NONE.
    accept_train = train_candidates.loc[train_candidates["answer"].ne("NONE")]

    accept_model = LogisticRegression(max_iter=500)
    accept_model.fit(
        text_features.transform(accept_train["context"]),
        accept_train["label"],
    )

    local_train = make_local_candidate_rows(train)
    local_accept_model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000),
        LogisticRegression(max_iter=500),
    )
    local_accept_model.fit(local_train["text"], local_train["label"])

    # Обучаем модель сравнивать два числа из одного диалога по словам вокруг каждого из них.

    # Берём чаты, где среди вариантов есть размеченная сумма.
    local_labeled = local_train.loc[
        local_train["chat_id"].isin(
            local_train.loc[local_train["label"].eq(1), "chat_id"]
        )
    ].reset_index(drop=True)

    local_vectorizer = local_accept_model.named_steps["tfidfvectorizer"]
    local_train_features = local_vectorizer.transform(local_labeled["text"])

    pos_indices = []
    neg_indices = []

    for _, group in local_labeled.groupby("chat_id", sort=False):
        positives = group.index[group["label"].eq(1)].tolist()
        negatives = group.index[group["label"].eq(0)].tolist()

        for pos in positives:
            pos_indices.extend([pos] * len(negatives))
            neg_indices.extend(negatives)

    diff = local_train_features[pos_indices] - local_train_features[neg_indices]
    local_pair_model = LogisticRegression(fit_intercept=False, max_iter=500)
    local_pair_model.fit(
        vstack([diff, -diff], format="csr"),
        np.repeat([1, 0], diff.shape[0]),
    )

    return {**baseline_functions, **locals()}


def group_splits(frame, count, seed):
    strata = frame["vertical"].astype(str) + "_" + frame["target"].ne("NONE").astype(str)
    return list(StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
                .split(frame, strata, groups=frame["chat_id"]))


def unique_amounts(ns, chats):
    amounts = ns["make_candidate_table"](chats)
    amounts = amounts.loc[amounts["answer"].ne("NONE")].reset_index(drop=True)
    local = ns["make_local_candidate_rows"](chats)
    assert len(local) == len(amounts)
    for id_col in KEYS:
        assert np.array_equal(local[id_col].to_numpy(), amounts[id_col].to_numpy())

    X = ns["text_features"].transform(amounts["context"])
    local_X = ns["local_vectorizer"].transform(local["text"])
    amounts["pair"] = ns["pair_model"].decision_function(X)
    amounts["exact"] = ns["accept_model"].predict_proba(X)[:, 1]
    amounts["pos_chat"] = ns["amount_model"].named_steps["logisticregression"].predict_proba(X)[:, 1]
    amounts["local_pair"] = ns["local_pair_model"].decision_function(local_X)
    amounts["local_exact"] = ns["local_accept_model"].named_steps["logisticregression"].predict_proba(local_X)[:, 1]
    amounts["side"] = amounts["context"].str.contains(r"\. Реплика: True:", regex=True).astype("int8")
    word_text = local["text"]
    cues = {
        "budget_words": r"(?:до|после)_(?:бюджет\w*|располага\w*|заплачу|заплатить)",
        "bid_words": r"(?:до|после)_(?:отдадите|уступите|возьм\w*|заберу|готов\w*|отдать|предлагаю)",
        "price_words": r"(?:до|после)_(?:цен[ауеы]|стоимость|рубл\w*|дорого|дешевле)",
        "other_number": r"(?:до|после)_(?:пробег|год[ау]?|час\w*|метр\w*|квартир\w*)",
        "previous_question": r"пред_(?:сколько|бюджет|цена|край|стоимость)",
        "following_reply": r"след_(?:дорого|нет|да|соглас\w*|готов\w*|цена|край)",
        "question_amount": r"(?:до|после)_(?:сколько|какая|какой|стоить|стоит)",
    }
    for name, pattern in cues.items():
        amounts[name] = word_text.str.contains(pattern, regex=True).astype("int8")
    amounts["local_words"] = word_text.str.count(r"(?:^| )до_|(?:^| )после_")
    amounts["occurrences"] = amounts.groupby(KEYS)["answer"].transform("size")
    side_counts = amounts.groupby(KEYS)["side"].transform("nunique")
    amounts["both_sides"] = side_counts.gt(1).astype("int8")

    best = amounts.sort_values("pair", kind="stable", ascending=False).drop_duplicates(KEYS).copy()
    max_scores = amounts.groupby(KEYS)[["exact", "local_pair", "local_exact"]].max()
    for col in max_scores:
        best[col+"_max"] = max_scores[col].reindex(pd.MultiIndex.from_frame(best[KEYS])).to_numpy()
    best = best.drop(columns="context")

    dialogue_meta = chats[["chat_id", "vertical"]].copy()
    dialogue_meta["offer"] = ns["offer_detector"].predict_proba(
        chats["payload"].map(ns["dialogue_text"])
    )[:, 1]
    dialogue_meta["turns"] = chats["payload"].map(lambda p: len(json.loads(p))).to_numpy()
    dialogue_meta["length"] = chats["payload"].str.len().to_numpy()
    best = best.merge(dialogue_meta, on="chat_id", validate="many_to_one")
    best["n_answers"] = best.groupby("chat_id")["answer"].transform("size")
    best["length_answer"] = best["answer"].str.len()
    best["digits"] = best["answer"].str.count(r"\d")
    best["spaces"] = best["answer"].str.count(r"\s")
    best["currency"] = best["answer"].str.contains(r"₽|руб|[рк]$|\$",case=False,regex=True).astype("int8")
    best["scale"] = best["answer"].str.contains(r"мл|ты[сщ]|тр|[тк]$",case=False,regex=True).astype("int8")
    best["dot"] = best["answer"].str.contains(r"\.",regex=True).astype("int8")
    best["comma"] = best["answer"].str.contains(",",regex=False).astype("int8")
    raw_number = best["answer"].str.extract(r"(^\d{1,12})",expand=False)
    best["leading_log"] = np.log1p(pd.to_numeric(raw_number,errors="coerce")).fillna(0)
    for v in CATEGORIES:
        best[f"vertical_{v}"] = best["vertical"].eq(v).astype("int8")
    for col in ("pair","exact_max","local_pair_max","local_exact_max"):
        groups = best.groupby("chat_id")[col]
        best[col+"_rank"] = groups.rank(ascending=False, method="min")
        best[col+"_gap"] = groups.transform("max") - best[col]
        best[col+"_lead"] = groups.transform("max")
    return best


def model():
    return CatBoostClassifier(
        iterations=480, depth=5, learning_rate=.04,
        loss_function="Logloss", random_seed=172, thread_count=5,
        verbose=False, allow_writing_files=False,
    )


def columns(features):
    return [col for col in features if col not in NON_FEATURES]


def choices(features):
    idx = features.groupby("chat_id", sort=False)["meta"].idxmax()
    return features.loc[idx,["chat_id","answer","vertical","meta"]].set_index("chat_id")


def propose(features, chats, base, thresholds, mode):
    winners = choices(features)
    alternative = chats["chat_id"].map(winners["answer"]).astype("string")
    confidence = chats["chat_id"].map(winners["meta"])
    pass_score = confidence.ge(chats["vertical"].map(thresholds)) & alternative.notna()
    if mode == "replace":
        return alternative.where(pass_score, "NONE")
    if mode == "rescue":
        return base.where(~(base.eq("NONE") & pass_score), alternative)
    if mode == "rerank":
        return base.where(~(base.ne("NONE") & pass_score), alternative)
    raise ValueError(mode)


def metrics(frame, pred):
    truth = frame["target"].str.strip().reset_index(drop=True)
    pred = pd.Series(np.asarray(pred), dtype="string").fillna("NONE")
    exact = pred.eq(truth)
    has = truth.ne("NONE")
    nonempty = pred.ne("NONE")
    stats = pd.DataFrame({
        "vertical":frame["vertical"].reset_index(drop=True),
        "TP":has & exact,"FP":nonempty & ~exact,"FN":has & ~exact
    }).groupby("vertical").sum()
    stats["F1"] = 2*stats.TP/(2*stats.TP+stats.FP+stats.FN)
    return stats["F1"].to_dict() | {"macro":float(stats.F1.mean())}


# Сохраняем прежний способ прогноза для Services и сравниваем две версии на val.
def score_amounts(candidates):
    scored = candidates[["chat_id", "answer", "context"]].copy()
    if scored.empty:
        return scored.assign(accept_score=pd.Series(dtype=float),
                             pair_score=pd.Series(dtype=float))

    features = text_features.transform(scored["context"])
    scored["accept_score"] = accept_model.predict_proba(features)[:, 1]
    scored["pair_score"] = pair_model.decision_function(features)
    return scored


def best_rows(scored, score_column):
    indices = scored.groupby("chat_id", sort=False)[score_column].idxmax()
    return scored.loc[indices]


def previous_predictions(frame):
    test = frame.drop(columns="target", errors="ignore").reset_index(drop=True)
    test_ids = test["chat_id"]

    test_candidates = make_candidate_table(test)
    test_amounts = score_amounts(test_candidates.loc[test_candidates["answer"].ne("NONE")])

    winners = best_rows(test_amounts, "pair_score").set_index("chat_id")
    best_amount_test = test_ids.map(winners["answer"]).astype("string")

    scores_by_answer = test_amounts.groupby(["chat_id", "answer"])["accept_score"].max()
    keys = pd.MultiIndex.from_arrays([test_ids, best_amount_test])
    chosen_score = pd.Series(scores_by_answer.reindex(keys).to_numpy(), index=test.index)

    use_amount = best_amount_test.notna() & chosen_score.ge(0.20)
    is_services_test = test["vertical"].eq("Services")
    service_test = test.loc[is_services_test].copy()

    if not service_test.empty:
        service_best = best_amount_test.loc[service_test.index]
        service_score = chosen_score.loc[service_test.index]

        service_offer_prob = pd.Series(
            offer_detector.predict_proba(service_test["payload"].map(dialogue_text))[:, 1],
            index=service_test.index,
        )
        service_budget = pd.Series(
            [
                has_explicit_budget(payload, answer)
                for payload, answer in zip(service_test["payload"], service_best)
            ],
            index=service_test.index,
            dtype=bool,
        )

        service_extra = service_best.notna() & (
            (
                service_score.ge(0.10)
                & service_score.lt(0.20)
                & service_offer_prob.ge(0.60)
            )
            | service_budget
        )
        use_amount.loc[service_test.index] |= service_extra

    prediction = best_amount_test.where(use_amount, "NONE")
    services_with_amount = is_services_test & prediction.ne("NONE")
    changes = {}


    # 2. В Goods и Transport проверяем более высокую уверенную ставку той же стороны.
    before = prediction.copy()
    eligible = test["vertical"].isin(["Goods", "Transport"]) & prediction.ne("NONE")

    for i, row in test.loc[eligible].iterrows():
        current = prediction.loc[i]
        current_value = comparable_price(current)
        if current_value is None or current_value <= 0:
            continue

        candidates = collect_candidates(row["payload"])
        occurrences = [c for c in candidates if c["amount"].rstrip(".") == current]

        sides = {c["side"] for c in occurrences}
        if len(sides) != 1:
            continue

        side = next(iter(sides))
        current_turns = {c["message_index"] for c in occurrences}
        current_score = scores_by_answer.get((row["chat_id"], current), 0.0)
        min_score = max(0.20, 0.80 * current_score)
        alternatives = []

        for candidate in candidates:
            if candidate["side"] != side or candidate["message_index"] in current_turns:
                continue

            answers = dict.fromkeys([candidate["amount"], candidate["amount"].rstrip(".")])
            for answer in answers:
                value = comparable_price(answer)
                if value is None or not current_value < value <= 2 * current_value:
                    continue

                score = scores_by_answer.get((row["chat_id"], answer), 0.0)
                if score >= min_score:
                    alternatives.append((value, score, answer))

        if alternatives:
            prediction.loc[i] = max(alternatives)[2]

    changes["Большая ставка"] = int(prediction.ne(before).sum())


    # 3. Для оставшихся NONE ищем запасной кандидат с оценкой от 0,40.
    before = prediction.copy()
    accepted = test_amounts.loc[test_amounts["accept_score"].ge(0.40)]
    fallback_by_chat = best_rows(accepted, "pair_score").set_index("chat_id")["answer"]
    fallback = test_ids.map(fallback_by_chat)
    use_fallback = prediction.eq("NONE") & fallback.notna()
    prediction = prediction.where(~use_fallback, fallback)

    changes["Запасной кандидат"] = int(prediction.ne(before).sum())


    # 4. В Transport пробуем дополнительные записи цены только для оставшихся NONE.
    before = prediction.copy()
    transport_none = test["vertical"].eq("Transport") & prediction.eq("NONE")
    extra_rows = []

    for row in test.loc[transport_none].itertuples(index=False):
        messages = json.loads(row.payload)
        original = collect_candidates(row.payload)
        extras = collect_transport_candidates(row.payload)[len(original):]

        for candidate in extras:
            i = candidate["message_index"]
            start, end = candidate["start"], candidate["end"]
            text = candidate["text"]
            marked = (
                f"{text[:start]} НАЧАЛО_СУММЫ "
                f"{text[start:end]} КОНЕЦ_СУММЫ {text[end:]}"
            )
            nearby = messages[max(0, i - 2):i + 3]
            context = " ".join(f'{m["side"]}: {m["text"]}' for m in nearby)

            for answer in dict.fromkeys([candidate["amount"], candidate["amount"].rstrip(".")]):
                extra_rows.append({
                    "chat_id": row.chat_id,
                    "answer": answer,
                    "context": (
                        f"Сумма: {answer}. "
                        f'Реплика: {candidate["side"]}: {marked}. '
                        f"Контекст: {context}"
                    ),
                })

    if extra_rows:
        extras = score_amounts(pd.DataFrame(extra_rows)).assign(is_extra=True)
        original = test_amounts.loc[
            test_amounts["chat_id"].isin(extras["chat_id"])
        ].assign(is_extra=False)

        combined = pd.concat([original, extras], ignore_index=True)
        transport_winners = best_rows(combined, "pair_score")
        extra_winners = transport_winners.loc[
            transport_winners["is_extra"] & transport_winners["accept_score"].ge(0.20)
        ].set_index("chat_id")["answer"]

        extra_answer = test_ids.map(extra_winners)
        prediction = prediction.where(~(transport_none & extra_answer.notna()), extra_answer)

    changes["Дополнительные суммы Transport"] = int(prediction.ne(before).sum())


    # 5. В Services переранжируем суммы, принятые исходным фильтром.
    before = prediction.copy()

    if services_with_amount.any():
        service_for_rank = test.loc[services_with_amount].assign(target="NONE")
        local_test = make_local_candidate_rows(service_for_rank)

        if not local_test.empty:
            local_test["local_pair_score"] = local_pair_model.decision_function(
                local_vectorizer.transform(local_test["text"])
            )
            local_scores = (
                local_test.groupby(["chat_id", "answer"], as_index=False)["local_pair_score"]
                .max()
            )

            service_rank = test_amounts.loc[
                test_amounts["chat_id"].isin(service_for_rank["chat_id"])
            ].merge(local_scores, on=["chat_id", "answer"], how="inner")

            service_rank["joint_score"] = (
                service_rank["pair_score"] + service_rank["local_pair_score"]
            )
            service_winners = best_rows(service_rank, "joint_score").set_index("chat_id")
            service_answer = test_ids.map(service_winners["answer"])
            prediction = prediction.where(
                ~(services_with_amount & service_answer.notna()), service_answer
            )

    changes["Локальное ранжирование Services"] = int(prediction.ne(before).sum())


    # 6. Записываем ответ и проверяем его после чтения.
    submission = pd.DataFrame({
        "chat_id": test_ids,
        "target_price": prediction.astype("string"),
    })
    return submission["target_price"]


def final_predictions(frame, previous, full_models, stack_ranker, stack_features, stack_thresholds):
    labelled = frame if "target" in frame.columns else frame.assign(target="NONE")
    features = unique_amounts(full_models, labelled)
    features["meta"] = stack_ranker.predict_proba(features[stack_features])[:, 1]
    boosted = propose(features, labelled, previous, stack_thresholds, "replace")
    return boosted.where(~frame["vertical"].eq("Services"), previous)


def train_stacker(train):
    # Получаем оценки кандидатов на чатах, не использованных в обучении соответствующей модели.
    stack_train = train.drop_duplicates("chat_id").reset_index(drop=True)
    fit_indices, _ = group_splits(stack_train, 5, 6209)[0]
    stack_fit = stack_train.iloc[fit_indices].reset_index(drop=True)

    oof_batches = []
    for fold, (learn_indices, score_indices) in enumerate(group_splits(stack_fit, 3, 1145), start=1):
        learn = stack_fit.iloc[learn_indices].reset_index(drop=True)
        score = stack_fit.iloc[score_indices].reset_index(drop=True)

        with threadpool_limits(limits=4):
            fold_models = fit_fold_models(learn, score)
            oof_batches.append(unique_amounts(fold_models, score))

        del fold_models
        print(f"Часть {fold}/3: готовы оценки для {len(score)} чатов")

    stack_training = pd.concat(oof_batches, ignore_index=True)
    stack_features = columns(stack_training)
    stack_ranker = model()
    stack_ranker.fit(stack_training[stack_features], stack_training["label"])

    # Эти пороги выбраны на прогнозах внутри train.
    stack_thresholds = {"Goods": 0.30, "Realty": 0.35, "Services": 0.26, "Transport": 0.40}
    return stack_ranker, stack_features, stack_thresholds



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()

    train, val, test = (
        pd.read_csv(args.data_dir / filename, dtype="string", keep_default_na=False)
        for filename in ("train.csv", "val.csv", "test.csv")
    )
    stack_ranker, stack_features, stack_thresholds = train_stacker(train)
    with threadpool_limits(limits=4):
        full_models = fit_fold_models(train, val)
        globals().update({name: full_models[name] for name in (
            "text_features", "pair_model", "accept_model", "offer_detector",
            "dialogue_text", "local_vectorizer", "local_pair_model",
        )})

        previous_val = previous_predictions(val)
        improved_val = final_predictions(
            val, previous_val, full_models, stack_ranker, stack_features, stack_thresholds
        )
        print(pd.DataFrame({
            "Предыдущая версия": metrics(val, previous_val),
            "Итоговая версия": metrics(val, improved_val),
        }).round(4))

        previous_test = previous_predictions(test)
        improved_test = final_predictions(
            test, previous_test, full_models, stack_ranker, stack_features, stack_thresholds
        )

    # Финальный answer.csv для Stepik.
    test_ids = test["chat_id"]
    if len(test) != 3349 or test_ids.isna().any() or test_ids.str.strip().eq("").any() or not test_ids.is_unique:
        raise ValueError("Проверьте строки и идентификаторы test.csv.")

    submission = pd.DataFrame({
        "chat_id": test_ids,
        "target_price": improved_test.astype("string"),
    })
    if submission["target_price"].isna().any() or submission["target_price"].str.strip().eq("").any():
        raise ValueError("В прогнозе есть пустые ответы.")

    output_path = args.output
    submission.to_csv(output_path, index=False, encoding="utf-8")
    saved = pd.read_csv(output_path, dtype="string", keep_default_na=False)

    if saved.columns.tolist() != ["chat_id", "target_price"] or len(saved) != 3349:
        raise ValueError("Неверный заголовок или число строк в answer.csv.")
    if not saved["chat_id"].equals(test_ids.reset_index(drop=True)):
        raise ValueError("Идентификаторы или порядок строк изменились.")
    if not saved["target_price"].equals(submission["target_price"].reset_index(drop=True)):
        raise ValueError("Прогноз изменился при записи CSV.")

    print(f"Проверен {output_path}: {len(saved)} строк, заголовок {','.join(saved.columns)}")


if __name__ == "__main__":
    main()
