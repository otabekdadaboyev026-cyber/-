import streamlit as st
import pandas as pd
import joblib
import numpy as np


# 1. Загрузка сохраненных моделей и инструментов
@st.cache_resource
def load_models():
    model = joblib.load('dc.pkl')
    le_home = joblib.load('lb.pkl')
    le_intent = joblib.load('lb1.pkl')
    le_grade = joblib.load('lb2.pkl')
    le_default = joblib.load('lb3.pkl')
    scaler = joblib.load('st.pkl')
    pca = joblib.load('pc.pkl')
    return model, le_home, le_intent, le_grade, le_default, scaler, pca


try:
    model, le_home, le_intent, le_grade, le_default, scaler, pca = load_models()
except FileNotFoundError:
    st.error("Ошибка: Не найдены файлы .pkl. Сначала запустите код обучения!")
    st.stop()

# 2. Интерфейс сайта
st.title("🏦 Проверка кредитного риска")
st.write("Введите данные клиента, чтобы узнать, одобрить ли кредит.")

# Создаем форму для ввода данных
# Важно: Порядок полей должен совпадать с вашим датасетом!

col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input("Возраст", min_value=18, max_value=80, value=25)
    person_income = st.number_input("Годовой доход ($)", min_value=0, value=50000)
    person_emp_length = st.number_input("Стаж работы (лет)", min_value=0.0, max_value=80.0, value=2.0)

    # Выпадающие списки для категорий
    # Обратите внимание: классы в LabelEncoder хранятся в .classes_
    home_ownership = st.selectbox("Недвижимость", le_home.classes_)
    loan_intent = st.selectbox("Цель кредита", le_intent.classes_)

with col2:
    loan_amnt = st.number_input("Сумма кредита ($)", min_value=0, value=10000)
    loan_int_rate = st.number_input("Процентная ставка (%)", min_value=0.0, value=10.0)
    loan_grade = st.selectbox("Класс кредита (Grade)", le_grade.classes_)
    cb_person_default_on_file = st.selectbox("Был ли дефолт ранее?", le_default.classes_)

# Вычисляем процент дохода (loan_percent_income), так как он был в исходном датасете
if person_income > 0:
    loan_percent_income = loan_amnt / person_income
else:
    loan_percent_income = 0.0
st.info(f"Нагрузка на доход: {loan_percent_income:.2%}")

# 3. Кнопка предсказания
if st.button("Рассчитать риск"):
    # Сбор данных в DataFrame (порядок колонок критически важен!)
    # Вспоминаем структуру: age, income, home_ownership, emp_length, intent, grade, amount, int_rate, status(нет), percent_income, default, cred_hist_len(нет?)

    # ВНИМАНИЕ: В вашем коде вы использовали df.drop('loan_status').
    # Нужно убедиться, что мы передаем колонки в том же порядке, что и в X при обучении.
    # Обычно в датасете порядок такой:
    # person_age, person_income, person_home_ownership, person_emp_length,
    # loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status (удален),
    # loan_percent_income, cb_person_default_on_file, cb_person_cred_hist_length

    # В вашем коде выше вы не удаляли 'cb_person_cred_hist_length'. Если он был в CSV, он нужен и тут.
    # Я добавлю его в ввод, так как он обычно есть в этом датасете.
    cb_person_cred_hist_length = st.number_input("Кредитная история (лет)", min_value=0, value=2)

    data = {
        'person_age': [person_age],
        'person_income': [person_income],
        'person_home_ownership': [le_home.transform([home_ownership])[0]],  # Кодируем сразу
        'person_emp_length': [person_emp_length],
        'loan_intent': [le_intent.transform([loan_intent])[0]],
        'loan_grade': [le_grade.transform([loan_grade])[0]],
        'loan_amnt': [loan_amnt],
        'loan_int_rate': [loan_int_rate],
        'loan_percent_income': [loan_percent_income],
        'cb_person_default_on_file': [le_default.transform([cb_person_default_on_file])[0]],
        'cb_person_cred_hist_length': [cb_person_cred_hist_length]
    }

    df_input = pd.DataFrame(data)

    # 4. Обработка данных (Масштабирование + PCA)
    try:
        # Сначала StandardScaler
        x_scaled = scaler.transform(df_input)
        # Потом PCA
        x_pca = pca.transform(x_scaled)

        # 5. Предсказание
        prediction = model.predict(x_pca)
        probability = model.predict_proba(x_pca)

        st.divider()
        if prediction[0] == 1:
            st.error(f"🚫 КРЕДИТ НЕ ОДОБРЕН (Высокий риск дефолта)")
            st.write(f"Вероятность невозврата: {probability[0][1]:.2%}")
        else:
            st.success(f"✅ КРЕДИТ ОДОБРЕН")
            st.write(f"Вероятность возврата: {probability[0][0]:.2%}")

    except Exception as e:
        st.error(f"Ошибка при обработке данных. Проверьте количество колонок. Ошибка: {e}")