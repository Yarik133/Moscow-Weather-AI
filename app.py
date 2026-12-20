from datetime import date
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import load_weather, download_weather
from model import train_model, load_model, FEATURES
from catboost import Pool

st.set_page_config(page_title="Moscow Weather AI", page_icon="🌦️", layout="wide")

st.markdown("""
<style>
.main {background: linear-gradient(180deg, #101827 0%, #17263a 100%);}
.block-container {padding-top: 2rem; max-width: 1450px;}
[data-testid="stMetric"] {background: rgba(255,255,255,.06); padding: 16px; border-radius: 14px; border: 1px solid rgba(255,255,255,.10);}
.hero {padding: 26px 30px; border-radius: 20px; background: linear-gradient(110deg,#173b5b,#245c78); margin-bottom: 22px;}
.hero h1 {font-size: 2.4rem; margin: 0; color: white;}
.hero p {color: #d5e8f3; margin: 8px 0 0 0;}
.small-note {color: #9fb4c8; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

st.title("🌦️ Moscow Weather AI — Москва")
st.markdown('<div class="hero"><p>Интеллектуальный анализ погоды и оценка вероятности осадков в Москве</p></div>', unsafe_allow_html=True)

@st.cache_data(show_spinner="Загружаем исторические данные Москвы...")
def get_data():
    return load_weather()

@st.cache_resource(show_spinner="Обучаем CatBoost на погодной истории Москвы...")
def get_trained():
    df = get_data()
    return train_model(df)

try:
    raw_df = get_data()
    model, metrics, prepared = get_trained()
except Exception as exc:
    st.error("Не удалось получить исторический датасет или обучить модель.")
    st.exception(exc)
    st.info("Проверьте подключение к интернету: при первом запуске данные загружаются из Open-Meteo Historical Weather API.")
    st.stop()

latest = raw_df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Дней в датасете", f"{len(raw_df):,}".replace(",", " "))
col2.metric("Средняя температура", f"{raw_df.temp_mean.mean():.1f} °C")
col3.metric("Доля дней с осадками", f"{(raw_df.precipitation_mm >= 0.1).mean()*100:.1f}%")
col4.metric("Период наблюдений", f"{pd.to_datetime(raw_df.date.min()).year}–{pd.to_datetime(raw_df.date.max()).year}")

st.divider()
left, right = st.columns([1, 1.35], gap="large")
with left:
    st.subheader("🔮 Проверка погодного сценария")
    st.caption("Укажите погодные условия — модель оценит вероятность осадков.")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        temp_mean = c1.slider("Средняя температура, °C", -30.0, 35.0, float(round(latest.temp_mean, 1)))
        temp_max = c2.slider("Максимальная температура, °C", -30.0, 40.0, float(round(latest.temp_max, 1)))
        temp_min = c1.slider("Минимальная температура, °C", -40.0, 30.0, float(round(latest.temp_min, 1)))
        humidity = c2.slider("Влажность, %", 0, 100, int(round(latest.humidity_mean)))
        cloud = c1.slider("Облачность, %", 0, 100, int(round(latest.cloud_cover_mean)))
        pressure = c2.slider("Давление, гПа", 950, 1080, int(round(latest.pressure_mean)))
        wind = c1.slider("Скорость ветра, км/ч", 0.0, 100.0, float(round(latest.wind_speed_max, 1)))
        gust = c2.slider("Порывы ветра, км/ч", 0.0, 140.0, float(round(latest.wind_gusts_max, 1)))
        month = st.select_slider("Месяц", options=list(range(1, 13)), value=date.today().month, format_func=lambda x: ["Янв","Фев","Мар","Апр","Май","Июн","Июл","Авг","Сен","Окт","Ноя","Дек"][x-1])
        day_of_year = st.slider("День года", 1, 366, date.today().timetuple().tm_yday)
        prev_precip = st.number_input("Осадки за предыдущий день, мм", 0.0, 100.0, float(round(latest.precipitation_mm, 1)))
        prev_temp = st.number_input("Температура предыдущего дня, °C", -50.0, 50.0, float(round(latest.temp_mean, 1)))
        wind_direction = st.slider("Направление ветра, °", 0, 360, int(round(latest.wind_direction)))
        radiation = st.slider("Солнечная радиация, МДж/м²", 0.0, 35.0, float(round(latest.solar_radiation, 1)))
        submitted = st.form_submit_button("🌧️ Рассчитать вероятность", use_container_width=True, type="primary")

with right:
    st.subheader("📍 Прогноз для Москвы")
    if submitted:
        row = pd.DataFrame([{
            "temp_mean": temp_mean, "temp_max": temp_max, "temp_min": temp_min,
            "humidity_mean": humidity, "cloud_cover_mean": cloud, "pressure_mean": pressure,
            "wind_speed_max": wind, "wind_gusts_max": gust, "wind_direction": wind_direction,
            "solar_radiation": radiation, "month": month, "day_of_year": day_of_year,
            "prev_precipitation_mm": prev_precip, "prev_temp_mean": prev_temp,
        }])[FEATURES]
        probability = float(model.predict_proba(row)[0, 1])
        predicted = int(probability >= 0.5)
        st.session_state["last_prediction"] = {"row": row.copy(), "probability": probability, "wind": wind, "temp": temp_mean, "humidity": humidity}
        st.markdown("### Вероятность осадков")
        st.progress(probability)
        st.metric("Оценка модели", f"{probability*100:.1f}%")
        if predicted:
            st.warning("🌧️ Модель прогнозирует осадки (класс 1).")
        else:
            st.success("☀️ Модель не прогнозирует осадки (класс 0).")
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=probability*100,
            number={"suffix": "%"}, title={"text": "Вероятность осадков"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4fc3f7"},
                   "steps": [{"range": [0, 50], "color": "#183b52"}, {"range": [50, 100], "color": "#694b37"}] }))
        gauge.update_layout(height=280, margin=dict(l=20,r=20,t=55,b=10), paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(gauge, use_container_width=True)
        st.markdown("#### 🧥 Умный советчик")
        advice = []
        advice.append("Возьми зонт или непромокаемую куртку: модель оценивает вероятность осадков как повышенную." if predicted else "Осадки менее вероятны по оценке модели, но перед выходом проверь актуальный прогноз.")
        if wind >= 30: advice.append("Сильный ветер по введённому сценарию — лучше выбрать ветроустойчивую верхнюю одежду.")
        elif wind >= 18: advice.append("Ветрено: пригодится лёгкая ветровка.")
        if temp_mean <= 0: advice.append("Температура около нуля или ниже — выбирай тёплую одежду и нескользящую обувь.")
        elif temp_mean < 10: advice.append("Прохладно — стоит надеть куртку или несколько слоёв одежды.")
        elif temp_mean >= 25: advice.append("Тепло — не забудь воду и защиту от солнца.")
        if humidity >= 85: advice.append("Высокая влажность может усиливать ощущение сырости.")
        for tip in advice: st.write(f"• {tip}")
        st.caption("Советы сформированы по введённому сценарию и результату модели; это не официальный прогноз погоды.")
    else:
        st.info("Измените параметры слева и нажмите «Рассчитать вероятность». Модель обучена на исторических наблюдениях Москвы.")
        st.markdown("**Что означает результат?**")
        st.write("Модель возвращает вероятность класса 1. При значении от 50% сценарий классифицируется как день с осадками; ниже 50% — без осадков.")

st.divider()
st.header("📊 Погодная аналитика Москвы")
tab1, tab2, tab3, tab4, tab5, tab_map, tab6, tab7 = st.tabs([
    "Температура", "Осадки", "Сезонность", "Качество модели",
    "Календарь осадков", "Карта осадков", "2016 vs 2026", "Как думает AI"
])

with tab1:
    period = st.selectbox("Период отображения", ["Последние 90 дней", "Последний год", "Весь датасет"], index=1)
    days = {"Последние 90 дней": 90, "Последний год": 365, "Весь датасет": len(raw_df)}[period]
    view = raw_df.tail(days)
    fig = px.line(view, x="date", y=["temp_max", "temp_mean", "temp_min"], labels={"value":"Температура, °C","date":"Дата","variable":"Показатель"}, title="Динамика температуры")
    fig.update_layout(legend_title_text="", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    rain_view = raw_df.tail(365)
    fig = px.bar(rain_view, x="date", y="precipitation_mm", labels={"precipitation_mm":"Осадки, мм","date":"Дата"}, title="Ежедневное количество осадков за последний год")
    st.plotly_chart(fig, use_container_width=True)
    monthly_rain = raw_df.assign(month=pd.to_datetime(raw_df.date).dt.month).groupby("month", as_index=False).agg(avg_precipitation=("precipitation_mm","mean"), rainy_days=("precipitation_mm", lambda x: (x>=0.1).mean()*100))
    fig2 = px.bar(monthly_rain, x="month", y="avg_precipitation", labels={"month":"Месяц","avg_precipitation":"Средние осадки, мм"}, title="Среднее количество осадков по месяцам")
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    seasonal = raw_df.assign(month=pd.to_datetime(raw_df.date).dt.month).groupby("month", as_index=False).agg(temp=("temp_mean","mean"), humidity=("humidity_mean","mean"), rainy=("precipitation_mm",lambda x:(x>=0.1).mean()*100))
    fig = px.line(seasonal, x="month", y="temp", markers=True, labels={"month":"Месяц","temp":"Средняя температура, °C"}, title="Годовой температурный профиль Москвы")
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.bar(seasonal, x="month", y="rainy", labels={"month":"Месяц","rainy":"Дней с осадками, %"}, title="Доля дней с осадками по месяцам")
    st.plotly_chart(fig2, use_container_width=True)

with tab4:
    a,b,c = st.columns(3)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("F1-score", f"{metrics['f1']:.3f}")
    c.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}" if np.isfinite(metrics['roc_auc']) else "н/д")
    cm_fig = px.imshow(np.array(metrics["confusion"]), text_auto=True, x=["Нет осадков (0)","Осадки (1)"], y=["Нет осадков (0)","Осадки (1)"], labels=dict(x="Предсказание",y="Факт",color="Количество"), title="Матрица ошибок на тестовой выборке")
    st.plotly_chart(cm_fig, use_container_width=True)
    importance = pd.DataFrame({"Признак": FEATURES, "Важность": model.get_feature_importance()}).sort_values("Важность", ascending=True)
    st.plotly_chart(px.bar(importance, x="Важность", y="Признак", orientation="h", title="Общая важность признаков CatBoost"), use_container_width=True)

with tab5:
    st.subheader("🗓️ Календарь дождливых дней")
    st.caption("Каждая ячейка — день из архива. Чем насыщеннее цвет, тем больше осадков выпало.")
    dates = pd.to_datetime(raw_df["date"])
    years = sorted(dates.dt.year.unique().tolist())
    selected_year = st.selectbox("Год календаря", years, index=len(years)-1, key="rain_calendar_year")
    year_df = raw_df[dates.dt.year == selected_year].copy()
    year_df["date"] = pd.to_datetime(year_df["date"])
    year_df["weekday"] = year_df["date"].dt.weekday
    year_df["week_index"] = ((year_df["date"].dt.dayofyear - 1 + pd.Timestamp(f"{selected_year}-01-01").weekday()) // 7).astype(int)
    calendar = year_df.pivot_table(index="weekday", columns="week_index", values="precipitation_mm", aggfunc="sum").reindex(index=range(7))
    heat = go.Figure(go.Heatmap(z=calendar.values, x=[f"Неделя {i+1}" for i in calendar.columns], y=["Пн","Вт","Ср","Чт","Пт","Сб","Вс"], colorscale="Blues", colorbar={"title":"Осадки, мм"}, hovertemplate="%{y}, %{x}<br>Осадки: %{z:.1f} мм<extra></extra>", zmin=0))
    heat.update_layout(title=f"Карта осадков по дням недели — {selected_year}", height=330, margin=dict(l=20,r=20,t=55,b=20))
    st.plotly_chart(heat, use_container_width=True)
    m1,m2,m3 = st.columns(3)
    m1.metric("Дней в архиве", len(year_df))
    m2.metric("Дней с осадками", int((year_df.precipitation_mm >= 0.1).sum()))
    m3.metric("Всего осадков", f"{year_df.precipitation_mm.sum():.1f} мм")
    st.caption("Это фактические исторические осадки, не прогноз на будущие даты.")

with tab_map:
    st.subheader("🗺️ Карта осадков Москвы")
    st.write("Выберите день из исторического архива, чтобы посмотреть количество осадков в Москве на карте.")
    map_data = raw_df.copy()
    map_data["date"] = pd.to_datetime(map_data["date"])
    map_dates = map_data["date"].dt.strftime("%Y-%m-%d").tolist()
    selected_map_date = st.selectbox(
        "Дата наблюдения",
        options=map_dates,
        index=len(map_dates) - 1,
        format_func=lambda value: pd.to_datetime(value).strftime("%d.%m.%Y"),
        key="precipitation_map_date",
    )
    map_row = map_data.loc[map_data["date"].dt.strftime("%Y-%m-%d") == selected_map_date].iloc[0]
    # Open-Meteo provides total precipitation (mm water equivalent), rain (mm),
    # and snowfall (cm) as separate daily variables.
    def safe_number(value):
        number = pd.to_numeric(value, errors="coerce")
        return 0.0 if pd.isna(number) else float(number)
    total_precip_mm = safe_number(map_row.get("precipitation_mm", 0))
    rain_mm = safe_number(map_row.get("rain_mm", 0))
    snowfall_cm = safe_number(map_row.get("snowfall_cm", 0))
    if snowfall_cm >= 0.1 and rain_mm < 0.1:
        rain_label, rain_color = "Снегопад", "#8b5cf6"
    elif snowfall_cm >= 0.1 and rain_mm >= 0.1:
        rain_label, rain_color = "Смешанные осадки: дождь и снег", "#6366f1"
    elif rain_mm >= 0.1:
        rain_label, rain_color = "Дождь", "#2563eb"
    elif total_precip_mm >= 0.1:
        rain_label, rain_color = "Осадки (смешанный/иной тип)", "#0ea5e9"
    else:
        rain_label, rain_color = "Осадков не зафиксировано", "#94a3b8"

    map_left, map_right = st.columns([1.5, 1])
    with map_left:
        # A city-level marker is used because the source archive contains one coordinate,
        # not separate measurements for Moscow districts.
        circle_lats, circle_lons = [], []
        radius_km = 2.5
        for angle in np.linspace(0, 2 * np.pi, 49):
            circle_lats.append(55.7558 + (radius_km / 111.0) * np.cos(angle))
            circle_lons.append(37.6173 + (radius_km / (111.0 * np.cos(np.radians(55.7558)))) * np.sin(angle))
        map_fig = go.Figure()
        map_fig.add_trace(go.Scattermap(
            lat=circle_lats, lon=circle_lons, mode="lines", fill="toself",
            fillcolor="rgba(37, 99, 235, 0.18)", line={"color": rain_color, "width": 2},
            hoverinfo="skip", name="Зона условного отображения"
        ))
        map_fig.add_trace(go.Scattermap(
            lat=[55.7558], lon=[37.6173], mode="markers+text",
            marker={"size": 19 + min(total_precip_mm * 1.5 + snowfall_cm * 0.5, 28), "color": rain_color, "opacity": 0.95},
            text=["Москва"], textposition="top right",
            customdata=[[total_precip_mm, rain_mm, snowfall_cm, rain_label]],
            hovertemplate="Москва<br>Всего осадков: %{customdata[0]:.1f} мм водного эквивалента<br>Дождь: %{customdata[1]:.1f} мм<br>Снег: %{customdata[2]:.1f} см<br>%{customdata[3]}<extra></extra>",
            name="Наблюдение"
        ))
        map_fig.update_layout(
            map={"style": "open-street-map", "center": {"lat": 55.7558, "lon": 37.6173}, "zoom": 9},
            height=470, margin={"l": 0, "r": 0, "t": 10, "b": 0},
            showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(map_fig, use_container_width=True)
    with map_right:
        st.metric("Всего осадков", f"{total_precip_mm:.1f} мм")
        snow_col, rain_col = st.columns(2)
        snow_col.metric("Снегопад", f"{snowfall_cm:.1f} см")
        rain_col.metric("Дождь", f"{rain_mm:.1f} мм")
        st.markdown(f"### {rain_label}")
        st.write(f"**Дата:** {pd.to_datetime(selected_map_date):%d.%m.%Y}")
        st.write(f"**Город:** Москва")
        st.write("**Координаты точки:** 55.7558° с. ш., 37.6173° в. д.")
        st.caption("Всего осадков указано в мм водного эквивалента; снегопад отдельно — в см свежевыпавшего снега.")
    st.info("Источник содержит ежедневные данные для одной координаты в Москве. Карта показывает городское наблюдение, а не распределение осадков по районам.")
    with st.expander("Данные по выбранной дате"):
        st.json({
            "date": selected_map_date,
            "precipitation_total_mm_water_equivalent": round(total_precip_mm, 2),
            "rain_mm": round(rain_mm, 2),
            "snowfall_cm": round(snowfall_cm, 2),
        })
    if st.button("🔄 Перезагрузить архив погоды", key="refresh_weather_archive"):
        with st.spinner("Повторно загружаем исторический архив Open-Meteo..."):
            download_weather(force=True)
            st.cache_data.clear()
            st.cache_resource.clear()
        st.success("Архив обновлён. Перезапускаем приложение…")
        st.rerun()

with tab6:
    st.subheader("🌡️ Погодное сравнение: 2016 и 2026")
    dated = raw_df.copy()
    dated["date"] = pd.to_datetime(dated["date"])
    dated["year"] = dated["date"].dt.year
    dated["month"] = dated["date"].dt.month
    compare = dated[dated["year"].isin([2016, 2026])].copy()
    if compare["year"].nunique() < 2:
        st.info("Для сравнения нужны наблюдения за оба года. Проверьте, что архив содержит данные за 2016 и 2026 годы.")
    else:
        last_2026 = compare.loc[compare.year == 2026, "date"].max()
        month_day_limit = last_2026.strftime("%m-%d")
        st.caption(f"Сравниваем одинаковую часть календарного года — по {last_2026:%d.%m.%Y}.")
        compare["month_day"] = compare["date"].dt.strftime("%m-%d")
        compare = compare[(compare.year != 2016) | (compare.month_day <= month_day_limit)]
        monthly = compare.groupby(["year", "month"], as_index=False).agg(temp_mean=("temp_mean","mean"), precipitation_sum=("precipitation_mm","sum"), rainy_days=("precipitation_mm", lambda x: int((x >= 0.1).sum())))
        monthly["Месяц"] = monthly["month"].map({1:"Янв",2:"Фев",3:"Мар",4:"Апр",5:"Май",6:"Июн",7:"Июл",8:"Авг",9:"Сен",10:"Окт",11:"Ноя",12:"Дек"})
        st.plotly_chart(px.line(monthly, x="Месяц", y="temp_mean", color="year", markers=True, labels={"temp_mean":"Средняя температура, °C","year":"Год"}, title="Средняя температура по месяцам"), use_container_width=True)
        st.plotly_chart(px.bar(monthly, x="Месяц", y="precipitation_sum", color="year", barmode="group", labels={"precipitation_sum":"Осадки, мм","year":"Год"}, title="Сумма осадков по месяцам"), use_container_width=True)
        totals = monthly.groupby("year", as_index=False).agg(mean_temp=("temp_mean","mean"), rain=("precipitation_sum","sum"), rainy_days=("rainy_days","sum"))
        st.dataframe(totals.rename(columns={"year":"Год","mean_temp":"Средняя температура, °C","rain":"Осадки, мм","rainy_days":"Дней с осадками"}), hide_index=True, use_container_width=True)
        st.caption("Это сравнение фактической погоды за одинаковые периоды, а не сравнение с климатической нормой.")

with tab7:
    st.subheader("🧠 Как думает AI")
    st.write("Посмотрим, какие параметры повлияли на последнее предсказание CatBoost.")
    last = st.session_state.get("last_prediction")
    if last is None:
        st.info("Сначала задайте погодный сценарий и нажмите «Рассчитать вероятность». Тогда здесь появится объяснение результата.")
    else:
        st.metric("Вероятность осадков в последнем сценарии", f"{last['probability']*100:.1f}%")
        try:
            shap_pool = Pool(data=last["row"], feature_names=FEATURES)
            shap_values = model.get_feature_importance(data=shap_pool, type="ShapValues")[0][:-1]
            explanation = pd.DataFrame({"Погодный фактор": FEATURES, "Вклад в прогноз": shap_values})
            explanation["Направление"] = np.where(explanation["Вклад в прогноз"] >= 0, "Повышает оценку осадков", "Снижает оценку осадков")
            explanation["Модуль"] = explanation["Вклад в прогноз"].abs()
            explanation = explanation.sort_values("Модуль", ascending=True)
            fig = px.bar(explanation, x="Вклад в прогноз", y="Погодный фактор", color="Направление", orientation="h", title="Вклад параметров в решение модели")
            fig.update_layout(height=520)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Три наиболее влиятельных фактора:**")
            for _, item in explanation.nlargest(3, "Модуль").iterrows():
                direction = "повышает" if item["Вклад в прогноз"] >= 0 else "снижает"
                st.write(f"- **{item['Погодный фактор']}** — {direction} оценку модели (вклад {item['Вклад в прогноз']:+.3f}).")
            st.caption("SHAP показывает вклад признаков в решение модели, а не причинно-следственную связь.")
        except Exception as exc:
            st.warning(f"Не удалось построить локальное объяснение: {exc}")

with st.expander("Посмотреть последние строки датасета"):
    st.dataframe(raw_df.tail(20), use_container_width=True)

st.markdown('<p class="small-note">Выполнено студентом группы ИНИбд-01-25 Дементеев Я.</p>', unsafe_allow_html=True)
