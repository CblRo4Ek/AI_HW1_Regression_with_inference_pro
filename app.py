"""Прогноз цены автомобиля и визуализация результатов модели."""

import pickle
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
TARGET = "selling_price"
PREDICTION = "predicted_price"
BLUE = "#277D91"
RED = "#B64E43"


@st.cache_resource
def load_model():
    with (ROOT / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_training_data():
    data = pd.read_csv(ROOT / "cars_train.csv")
    return data.drop_duplicates(data.columns.drop(TARGET)).reset_index(drop=True)


def show_predictions(model, demo):
    source = st.radio("Данные для прогноза", ("Пример", "Загрузить CSV"), horizontal=True)
    st.download_button(
        "Скачать пример CSV",
        demo.to_csv(index=False),
        file_name="cars_example.csv",
        mime="text/csv",
    )

    cars = demo
    if source == "Загрузить CSV":
        uploaded = st.file_uploader(
            "CSV с характеристиками автомобилей",
            type="csv",
            help="Кодировка UTF-8, разделитель — запятая или точка с запятой.",
        )
        if uploaded is None:
            return
        try:
            cars = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
        except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            st.error("Не удалось прочитать CSV. Проверьте кодировку UTF-8 и заголовки столбцов.")
            return

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Found unknown categories in columns", category=UserWarning
            )
            prices = model.predict(cars)
    except ValueError as error:
        st.error(f"Прогноз не рассчитан. {error}")
        return

    result = cars.assign(**{PREDICTION: prices.round(2)})
    st.dataframe(
        result[["name", "year", "km_driven", PREDICTION]],
        hide_index=True,
        column_config={
            "name": "Автомобиль",
            "year": st.column_config.NumberColumn("Год выпуска", format="%d"),
            "km_driven": st.column_config.NumberColumn("Пробег, км", format="localized"),
            PREDICTION: st.column_config.NumberColumn("Прогноз цены", format="localized"),
        },
    )
    st.download_button(
        "Скачать CSV с прогнозами",
        result.to_csv(index=False),
        file_name="car_predictions.csv",
        mime="text/csv",
    )


def show_eda(training):
    prices = training.loc[training[TARGET] > 0, TARGET]
    counts, edges = np.histogram(prices, bins=np.geomspace(prices.min(), prices.max(), 31))
    histogram = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "count": counts})
    distribution = (
        alt.Chart(histogram, title="Распределение цен")
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X("from:Q", title="Цена, логарифмическая шкала", scale=alt.Scale(type="log")),
            x2="to:Q",
            y=alt.Y("count:Q", title="Объявления"),
            tooltip=[
                alt.Tooltip("from:Q", title="Цена от", format=",.0f"),
                alt.Tooltip("to:Q", title="Цена до", format=",.0f"),
                alt.Tooltip("count:Q", title="Объявления", format="d"),
            ],
        )
        .properties(height=280)
    )

    per_year = (
        training.groupby("year")[TARGET]
        .agg(median="median", count="size")
        .query("count >= 15")
        .reset_index()
    )
    yearly = (
        alt.Chart(per_year, title="Медианная цена по году выпуска")
        .mark_line(color=BLUE, point=True)
        .encode(
            x=alt.X("year:Q", title="Год выпуска", scale=alt.Scale(zero=False), axis=alt.Axis(format="d")),
            y=alt.Y("median:Q", title="Медианная цена"),
            tooltip=[
                alt.Tooltip("year:Q", title="Год выпуска", format="d"),
                alt.Tooltip("median:Q", title="Медианная цена", format=",.0f"),
                alt.Tooltip("count:Q", title="Объявления", format="d"),
            ],
        )
        .properties(height=280)
    )

    left, right = st.columns(2)
    with left:
        st.altair_chart(distribution, width="stretch")
    with right:
        st.altair_chart(yearly, width="stretch")
    st.caption(
        f"Train после удаления повторов · {len(training):,} объявлений. "
        "На графике по годам показаны группы от 15 объявлений."
    )


def show_coefficients(model):
    preprocessing = model.named_steps["columntransformer"]
    names = [name.split("__", 1)[1] for name in preprocessing.get_feature_names_out()]
    weights = model.named_steps["ridge"].coef_
    coefficients = pd.DataFrame({"feature": names, "weight": weights})
    coefficients = coefficients.sort_values("weight", key=abs, ascending=False)

    limit = st.select_slider(
        "Показать коэффициенты",
        options=[10, 15, 25, len(coefficients)],
        value=15,
        format_func=lambda count: "Все" if count == len(coefficients) else str(count),
    )
    chart = (
        alt.Chart(coefficients.head(limit))
        .mark_bar()
        .encode(
            x=alt.X("weight:Q", title="Коэффициент"),
            y=alt.Y("feature:N", title=None, sort=alt.SortField("weight", order="descending")),
            color=alt.condition("datum.weight >= 0", alt.value(BLUE), alt.value(RED)),
            tooltip=[
                alt.Tooltip("feature:N", title="Признак"),
                alt.Tooltip("weight:Q", title="Коэффициент", format=",.2f"),
            ],
        )
        .properties(height=max(280, 22 * limit))
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Для числового признака вес соответствует изменению на одно стандартное отклонение. "
        "Для категории вес считается относительно базового уровня."
    )
    with st.expander("Таблица коэффициентов"):
        st.dataframe(
            coefficients.rename(columns={"feature": "Признак", "weight": "Коэффициент"}),
            hide_index=True,
        )


def main():
    st.set_page_config(page_title="Оценка цены автомобиля", layout="wide")
    st.title("Оценка цены автомобиля")
    model = load_model()
    training = load_training_data()
    prediction, eda, coefficients = st.tabs(["Прогноз", "Анализ данных", "Коэффициенты"])
    with prediction:
        show_predictions(model, training.drop(columns=TARGET).head(5))
    with eda:
        show_eda(training)
    with coefficients:
        show_coefficients(model)


if __name__ == "__main__":
    main()
