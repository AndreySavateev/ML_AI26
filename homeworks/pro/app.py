import io
import pickle
import re
import warnings
from pathlib import Path
from urllib.request import urlopen

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("car_price_model.pickle")
DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1"
TRAIN_URL = f"{DATA_URL}/cars_train.csv"
TEST_URL = f"{DATA_URL}/cars_test.csv"


INPUT_COLUMNS = (
    "name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque", "seats",
)


def prepare_features(cars, bundle):
    if cars.empty:
        raise ValueError("В CSV нет строк с автомобилями.")
    missing = [column for column in INPUT_COLUMNS if column not in cars.columns]
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(missing)}.")

    data = cars.loc[:, list(INPUT_COLUMNS)].copy()
    for column in ("year", "km_driven"):
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Столбец {column} должен содержать число в каждой строке.")
        data[column] = values

    if (data["km_driven"] < 0).any() or (data["year"] % 1 != 0).any():
        raise ValueError("Год выпуска должен быть целым, пробег — неотрицательным.")
    if data["name"].astype("string").str.strip().fillna("").eq("").any():
        raise ValueError("Для каждой строки нужно заполнить name.")

    for column in ("mileage", "engine", "max_power"):
        first_token = data[column].astype("string").str.split(" ").str[0]
        data[column] = pd.to_numeric(first_token, errors="coerce").astype(float)

    raw_torque = data["torque"].astype("string")
    torque_parts = raw_torque.str.split(r"@|\bat\b", n=1)
    torque = torque_parts.str[0].str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    torque_nm = pd.to_numeric(torque, errors="coerce").astype(float)
    torque_nm.loc[raw_torque.str.contains("kgm", case=False, na=False)] *= 9.80665
    data["torque"] = torque_nm.round(2)

    rpm_text = torque_parts.str[1].astype("string").str.replace(",", "", regex=False)
    rpm = rpm_text.str.findall(r"\d+").str[-1]
    data["max_torque_rpm"] = pd.to_numeric(rpm, errors="coerce").astype(float)
    data["seats"] = pd.to_numeric(data["seats"], errors="coerce").astype(float)
    fill_values = bundle["fill_values"]
    fill_columns = list(fill_values)
    data[fill_columns] = data[fill_columns].replace([np.inf, -np.inf], np.nan).fillna(fill_values)
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)

    name = data.pop("name").astype("string").str.strip()
    brand_pattern = bundle["brand_pattern"]
    data["brand"] = name.str.extract(rf"^({brand_pattern})(?=\s|$)", flags=re.IGNORECASE, expand=False)
    name_without_brand = name.str.replace(
        rf"^(?:{brand_pattern})(?:\s+|$)", "", n=1, flags=re.IGNORECASE, regex=True
    )
    data["model"] = name_without_brand.str.split(n=1).str[0]

    cat_cols = bundle["cat_cols"]
    categories = data[cat_cols].astype(object)
    categories = categories.where(categories.notna(), np.nan)
    encoder = bundle["encoder"]
    with warnings.catch_warnings():
        # При handle_unknown="ignore" индикаторы неизвестного уровня равны нулю.
        warnings.filterwarnings("ignore", message=r"Found unknown categories in columns .*", category=UserWarning)
        indicators = encoder.transform(categories)
    encoded = pd.DataFrame(indicators, index=data.index, columns=encoder.get_feature_names_out(cat_cols))
    data = data.drop(columns=cat_cols).join(encoded)

    age = (bundle["current_year"] - data["year"]).clip(lower=1)
    data["annual mileage"] = (data["km_driven"] / age).round()
    for column in bundle["polynomial_columns"]:
        data[f"{column}_degree_2"] = data[column].astype(float) ** 2

    scaled_columns = bundle["scaled_columns"]
    if not np.isfinite(data[scaled_columns].to_numpy(dtype=float)).all():
        raise ValueError("Есть числовые значения вне допустимого диапазона.")
    data[scaled_columns] = bundle["scaler"].transform(data[scaled_columns])
    return data.loc[:, bundle["feature_columns"]]


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data(ttl=3600, show_spinner="Загружаем обучающую выборку…")
def load_train_data():
    with urlopen(TRAIN_URL, timeout=15) as response:
        data = pd.read_csv(io.BytesIO(response.read()))
    return data.drop_duplicates().drop_duplicates(subset=list(INPUT_COLUMNS))


def show_predictions(bundle):
    st.subheader("Прогноз по CSV")
    st.markdown("Загрузи CSV в исходном формате задания. [Скачать пример — cars_test.csv](" + TEST_URL + ")")
    with st.expander("Какие столбцы нужны"):
        st.code(", ".join(INPUT_COLUMNS), language="text")
        st.write("Фактическая цена `selling_price` необязательна. Если она есть в CSV, модель её пропустит.")

    uploaded = st.file_uploader("CSV с автомобилями", type=["csv"])
    if uploaded is None:
        return

    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
        data.columns = data.columns.str.strip()
        features = prepare_features(data, bundle)
        predictions = bundle["model"].predict(features)
    except (ValueError, pd.errors.ParserError) as error:
        st.error(f"Не удалось получить прогноз. {error}")
        return

    result = pd.DataFrame({"name": data["name"], "predicted_price": predictions})
    st.write(f"Получено прогнозов: {len(result):,}".replace(",", " "))
    st.dataframe(
        result,
        column_config={
            "name": "Автомобиль",
            "predicted_price": st.column_config.NumberColumn("Прогноз цены", format="%.2f"),
        },
        hide_index=True,
    )
    if (result["predicted_price"] < 0).any():
        st.warning("Для некоторых строк линейная модель вернула отрицательную цену. Такие прогнозы требуют проверки.")
    st.caption("Строки идут в порядке исходного CSV. Для редких моделей и неизвестных категорий прогноз может быть менее точным.")
    st.download_button("Скачать прогнозы", result.to_csv(index=False), "car_price_predictions.csv", "text/csv")


def show_eda():
    st.subheader("Обучающая выборка")
    try:
        data = load_train_data()
    except (OSError, ValueError):
        st.error("Не удалось загрузить CSV из задания. Открой раздел позже или перейди к прогнозу.")
        return

    count, price, mileage = st.columns(3)
    count.metric("Строк после удаления дублей", f"{len(data):,}".replace(",", " "))
    price.metric("Медианная цена", f"{data.selling_price.median():,.0f}".replace(",", " "))
    mileage.metric("Медианный пробег, км", f"{data.km_driven.median():,.0f}".replace(",", " "))

    label = st.selectbox("Признак для гистограммы", ["Цена", "Пробег, км", "Год выпуска"])
    column = {"Цена": "selling_price", "Пробег, км": "km_driven", "Год выпуска": "year"}[label]
    histogram = alt.Chart(data[[column]]).mark_bar(color="#286e63").encode(
        x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=42), title=label),
        y=alt.Y("count():Q", title="Количество автомобилей"),
        tooltip=[alt.Tooltip("count():Q", title="Автомобилей")],
    ).properties(height=280)

    years = data.groupby("year", as_index=False).agg(
        median_price=("selling_price", "median"),
        count=("selling_price", "size"),
    )
    year_chart = alt.Chart(years).mark_line(point=True, color="#286e63").encode(
        x=alt.X("year:O", title="Год выпуска", axis=alt.Axis(labelAngle=-55)),
        y=alt.Y("median_price:Q", title="Медианная цена"),
        tooltip=[
            alt.Tooltip("year:O", title="Год"),
            alt.Tooltip("median_price:Q", title="Медианная цена", format=",.0f"),
            alt.Tooltip("count:Q", title="Автомобилей"),
        ],
    ).properties(height=280)

    distribution, years_column = st.columns(2)
    with distribution:
        st.markdown("**Распределение признака**")
        st.altair_chart(histogram, width="stretch")
    with years_column:
        st.markdown("**Медианная цена по году выпуска**")
        st.altair_chart(year_chart, width="stretch")
    st.caption("На гистограммах показан весь диапазон. Редкие высокие цены и пробеги могут сжимать основную часть распределения.")
    st.markdown(f"[Источник обучающей выборки]({TRAIN_URL})")


def show_coefficients(bundle):
    st.subheader("Коэффициенты Ridge")
    model = bundle["model"]
    coefficients = pd.DataFrame({"Признак": bundle["feature_columns"], "Коэффициент": model.coef_})
    coefficients["Модуль"] = coefficients["Коэффициент"].abs()
    coefficients = coefficients.sort_values("Модуль", ascending=False)
    count = st.slider("Сколько коэффициентов показать", 5, min(30, len(coefficients)), 12)
    top = coefficients.head(count).copy()
    top["Знак"] = top["Коэффициент"].map(lambda value: "Плюс" if value >= 0 else "Минус")

    chart = alt.Chart(top).mark_bar().encode(
        x=alt.X("Коэффициент:Q", title="Коэффициент"),
        y=alt.Y("Признак:N", sort=top["Признак"].tolist(), axis=alt.Axis(labelLimit=280), title=None),
        color=alt.Color("Знак:N", scale=alt.Scale(domain=["Плюс", "Минус"], range=["#286e63", "#ac513a"]), legend=None),
        tooltip=[alt.Tooltip("Признак:N"), alt.Tooltip("Коэффициент:Q", format=",.2f")],
    ).properties(height=26 * count)
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Числовые признаки стандартизованы, а категории закодированы индикаторами 0/1. "
        "График показывает веса обученной модели. Сравнивать их как единый рейтинг важности следует с учётом разного масштаба."
    )
    with st.expander("Все коэффициенты"):
        st.dataframe(coefficients[["Признак", "Коэффициент"]], hide_index=True)


st.set_page_config(page_title="Цена автомобиля", layout="wide")
st.title("Цена подержанного автомобиля")

section = st.segmented_control(
    "Раздел", ["Прогноз", "Анализ данных", "Коэффициенты"], default="Прогноз", label_visibility="collapsed"
)
if section == "Анализ данных":
    show_eda()
elif section == "Коэффициенты":
    show_coefficients(load_model())
else:
    show_predictions(load_model())
