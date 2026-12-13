"""Подготовка исходных строк в том же формате, что и в ДЗ №1."""

import re
import warnings

import numpy as np
import pandas as pd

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
