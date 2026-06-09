
import os
import io
import json
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from agent import (
    create_initial_state,
    set_schema_from_dataframe,
    check_required_fields,
    check_empty_values,
    check_duplicates,
    check_allowed_values,
    check_numeric_range,
    generate_quality_report,
    clear_issues,
    run_graph
)


try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


st.set_page_config(
    page_title="DataQualityGraph Assistant",
    page_icon="🧠",
    layout="wide"
)


st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
        }

        .small-note {
            font-size: 14px;
            color: #777;
        }

        .success-box {
            padding: 14px 16px;
            background: #ecfdf3;
            border: 1px solid #b7ebc6;
            border-radius: 12px;
            margin-bottom: 12px;
        }

        .warning-box {
            padding: 14px 16px;
            background: #fff8e6;
            border: 1px solid #f3d27a;
            border-radius: 12px;
            margin-bottom: 12px;
        }

        .error-box {
            padding: 14px 16px;
            background: #fff1f0;
            border: 1px solid #ffa39e;
            border-radius: 12px;
            margin-bottom: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Привіт! Я DataQualityGraph Web Assistant. "
                    "Можу допомогти перевірити якість CSV / Excel-експорту з Notion або Coda."
                )
            }
        ]

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None

    if "agent_state" not in st.session_state:
        st.session_state.agent_state = create_initial_state()
        st.session_state.thread_id = st.session_state.agent_state["thread_id"]

    if "data_df" not in st.session_state:
        st.session_state.data_df = None

    if "uploaded_file_name" not in st.session_state:
        st.session_state.uploaded_file_name = None

    if "last_uploaded_at" not in st.session_state:
        st.session_state.last_uploaded_at = None


def get_gemini_api_key():
    try:
        key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        key = ""

    if not key:
        key = os.environ.get("GOOGLE_API_KEY", "")

    return key


@st.cache_resource
def get_gemini_client(api_key: str):
    if genai is None:
        return None

    return genai.Client(api_key=api_key)


def stream_text(text: str, delay: float = 0.01):
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


def build_context_for_gemini():
    state = st.session_state.agent_state
    schema_info = state.get("schema_info", {})
    issues = state.get("issues", [])
    last_report = state.get("last_report", "")

    context = {
        "schema_info": schema_info,
        "issues_count": len(issues),
        "last_report": last_report[:3000]
    }

    return json.dumps(context, ensure_ascii=False, indent=2)


def stream_gemini_response(prompt: str, model_name: str, temperature: float, max_tokens: int):
    api_key = get_gemini_api_key()

    if not api_key:
        yield "Gemini API key не знайдено. Перевірте файл `.streamlit/secrets.toml` або Google Colab Secrets."
        return

    client = get_gemini_client(api_key)

    if client is None or types is None:
        yield "Бібліотека google-genai не підключилась. Перевірте встановлення пакета `google-genai`."
        return

    system_instruction = f"""
Ти DataQualityGraph Web Assistant.

Твоя роль:
- допомагати користувачу аналізувати якість даних;
- пояснювати результати перевірок простими словами;
- працювати в контексті Notion / Coda баз даних;
- не вигадувати проблеми, якщо їх немає у переданому контексті;
- відповідати українською мовою.

Важливо:
Основні перевірки виконуються локально через Python та pandas.
Gemini використовується лише для пояснення, діалогу та узагальнення.

Поточний контекст застосунку:
{build_context_for_gemini()}
"""

    try:
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part(text=prompt)
                ]
            )
        ]

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_instruction
        )

        response_stream = client.models.generate_content_stream(
            model=model_name,
            contents=contents,
            config=config
        )

        for chunk in response_stream:
            if hasattr(chunk, "text") and chunk.text:
                yield chunk.text

    except Exception as error:
        yield f"Під час виклику Gemini сталася помилка: {error}"


def local_agent_reply(prompt: str):
    text = prompt.lower()
    state = st.session_state.agent_state
    df = st.session_state.data_df

    issues = state.get("issues", [])
    schema_info = state.get("schema_info", {})
    last_report = state.get("last_report", "")

    if "звіт" in text or "report" in text:
        if last_report:
            return last_report

        return (
            "Звіт ще не сформовано. "
            "Спочатку завантажте таблицю, запустіть перевірки, а потім натисніть кнопку формування звіту."
        )

    if "проблем" in text or "issues" in text:
        if not issues:
            return "Поки що проблем не знайдено або перевірки ще не запускались."

        high_count = sum(1 for issue in issues if issue.get("severity") == "high")
        medium_count = sum(1 for issue in issues if issue.get("severity") == "medium")
        low_count = sum(1 for issue in issues if issue.get("severity") == "low")

        return (
            f"Зараз у стані агента знайдено проблем: {len(issues)}.\n\n"
            f"High: {high_count}\n"
            f"Medium: {medium_count}\n"
            f"Low: {low_count}\n\n"
            "Детальний список можна переглянути у вкладці «Перевірки й проблеми»."
        )

    if "схем" in text or "колон" in text or "поля" in text:
        if not schema_info:
            return "Схему ще не створено. Спочатку завантажте CSV або Excel-файл."

        fields = schema_info.get("fields", [])
        field_names = [field.get("name", "") for field in fields]

        return (
            f"Поточна схема таблиці: {schema_info.get('table_name', 'Uploaded database')}.\n\n"
            f"Кількість рядків: {schema_info.get('row_count', 0)}\n"
            f"Кількість колонок: {schema_info.get('column_count', 0)}\n\n"
            f"Поля:\n- " + "\n- ".join(field_names)
        )

    if "очист" in text:
        st.session_state.agent_state = clear_issues(state)
        st.session_state.agent_state = run_graph(st.session_state.agent_state)

        return "Список проблем очищено."

    if df is None:
        return (
            "Файл ще не завантажено. "
            "Перейдіть у вкладку «Дані» та завантажте CSV або Excel-файл з експорту Notion / Coda."
        )

    return (
        "Я працюю в економному режимі локального агента. "
        "Можу показати схему, кількість проблем або звіт без використання Gemini API.\n\n"
        "Приклади запитів:\n"
        "- Покажи схему таблиці\n"
        "- Скільки проблем знайдено?\n"
        "- Покажи звіт\n"
        "- Очисти проблеми"
    )


def read_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raise ValueError("Підтримуються тільки CSV, XLSX або XLS файли.")


def issues_to_dataframe(issues):
    if not issues:
        return pd.DataFrame(
            columns=[
                "severity",
                "type",
                "field",
                "row",
                "value",
                "description",
                "recommendation"
            ]
        )

    return pd.DataFrame(issues)


def render_issue(issue, index):
    severity = issue.get("severity", "medium")
    field = issue.get("field", "невідоме поле")
    row = issue.get("row", "-")
    description = issue.get("description", "Без опису")
    recommendation = issue.get("recommendation", "Потрібна ручна перевірка.")

    message = (
        f"{index}. Поле: {field} | Рядок: {row}\n\n"
        f"{description}\n\n"
        f"Рекомендація: {recommendation}"
    )

    if severity == "high":
        st.error(message)
    elif severity == "medium":
        st.warning(message)
    else:
        st.info(message)


init_session_state()

st.title("🧠 DataQualityGraph Web Assistant")
st.caption("Streamlit-застосунок для перевірки якості Notion / Coda баз даних")


with st.sidebar:
    st.header("⚙️ Налаштування")

    work_mode = st.radio(
        "Режим роботи",
        [
            "Агент з інструментами",
            "Звичайний чат Gemini"
        ],
        help="Економний режим не витрачає Gemini API-запити."
    )

    st.divider()

    st.subheader("🌐 Gemini")

    model_name = st.selectbox(
        "Модель",
        [
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.0-flash"
        ],
        index=0
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=256,
        max_value=4096,
        value=1024,
        step=256
    )

    st.divider()

    st.subheader("📊 Статистика")

    df = st.session_state.data_df
    state = st.session_state.agent_state
    issues = state.get("issues", [])

    if df is not None:
        st.metric("Рядків", df.shape[0])
        st.metric("Колонок", df.shape[1])
    else:
        st.metric("Рядків", 0)
        st.metric("Колонок", 0)

    st.metric("Проблем", len(issues))
    st.metric("Повідомлень", len(st.session_state.messages))

    approx_words = sum(
        len(message.get("content", "").split())
        for message in st.session_state.messages
    )

    st.metric("Приблизно слів у чаті", approx_words)

    st.divider()

    if st.button("🧹 Очистити історію чату", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Історію очищено. Можемо почати новий діалог."
            }
        ]
        st.rerun()

    if st.button("♻️ Очистити проблеми агента", use_container_width=True):
        st.session_state.agent_state = clear_issues(st.session_state.agent_state)
        st.session_state.agent_state = run_graph(st.session_state.agent_state)
        st.rerun()

    st.divider()

    st.info(
        "У режимі агента перевірки виконуються локально через Python та pandas. "
        "Gemini використовується тільки в режимі звичайного чату."
    )


tab_chat, tab_data, tab_schema, tab_checks, tab_report = st.tabs(
    [
        "💬 Чат",
        "📄 Дані",
        "🧩 Схема",
        "🛠 Перевірки й проблеми",
        "📋 Звіт"
    ]
)


with tab_chat:
    st.subheader("💬 Чат з асистентом")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Напишіть повідомлення...")

    if prompt:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            if work_mode == "Звичайний чат Gemini":
                with st.spinner("Gemini формує відповідь..."):
                    response = st.write_stream(
                        stream_gemini_response(
                            prompt=prompt,
                            model_name=model_name,
                            temperature=temperature,
                            max_tokens=max_tokens
                        )
                    )
            else:
                response_text = local_agent_reply(prompt)
                response = st.write_stream(stream_text(response_text))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response
            }
        )


with tab_data:
    st.subheader("📄 Завантаження та перегляд даних")

    uploaded_file = st.file_uploader(
        "Завантажте CSV або Excel-файл з бази Notion / Coda",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:
        if st.session_state.uploaded_file_name != uploaded_file.name:
            try:
                df = read_uploaded_file(uploaded_file)

                st.session_state.data_df = df
                st.session_state.uploaded_file_name = uploaded_file.name
                st.session_state.last_uploaded_at = datetime.now().isoformat(timespec="seconds")

                st.session_state.agent_state = set_schema_from_dataframe(
                    state=st.session_state.agent_state,
                    df=df,
                    platform="Notion / Coda",
                    table_name=uploaded_file.name
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)

                st.success("Файл успішно завантажено. Схему даних створено.")

            except Exception as error:
                st.error(f"Не вдалося прочитати файл: {error}")

    df = st.session_state.data_df

    if df is not None:
        col1, col2, col3 = st.columns(3)

        col1.metric("Рядків", df.shape[0])
        col2.metric("Колонок", df.shape[1])
        col3.metric("Файл", st.session_state.uploaded_file_name or "—")

        if df.shape[0] <= 5:
            preview_rows = df.shape[0]
            st.caption(f"Показано всі рядки таблиці: {preview_rows}")
        else:
            preview_rows = st.slider(
                "Кількість рядків для перегляду",
                min_value=5,
                max_value=min(df.shape[0], 100),
                value=min(20, df.shape[0])
            )

        st.dataframe(
            df.head(preview_rows),
            use_container_width=True
        )

        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)

        st.download_button(
            "📥 Завантажити поточні дані як CSV",
            data=csv_buffer.getvalue(),
            file_name="dataqualitygraph_uploaded_data.csv",
            mime="text/csv"
        )
    else:
        st.info("Файл ще не завантажено.")


with tab_schema:
    st.subheader("🧩 Автоматична схема даних")

    schema_info = st.session_state.agent_state.get("schema_info", {})

    if schema_info:
        col1, col2, col3 = st.columns(3)

        col1.metric("Платформа", schema_info.get("platform", "—"))
        col2.metric("Рядків", schema_info.get("row_count", 0))
        col3.metric("Колонок", schema_info.get("column_count", 0))

        with st.expander("Показати JSON-схему", expanded=True):
            st.json(schema_info)

        fields = schema_info.get("fields", [])

        if fields:
            st.subheader("Поля таблиці")
            st.dataframe(
                pd.DataFrame(fields),
                use_container_width=True
            )
    else:
        st.info("Схему ще не створено. Завантажте файл у вкладці «Дані».")


with tab_checks:
    st.subheader("🛠 Перевірки якості даних")

    df = st.session_state.data_df

    if df is None:
        st.info("Спочатку завантажте CSV або Excel-файл у вкладці «Дані».")
    else:
        columns = list(df.columns)

        check_tab_1, check_tab_2, check_tab_3, check_tab_4, check_tab_5 = st.tabs(
            [
                "Обовʼязкові поля",
                "Порожні значення",
                "Дублікати",
                "Статуси",
                "Числа"
            ]
        )

        with check_tab_1:
            st.write("Перевірка наявності обовʼязкових полів у таблиці.")

            required_fields_text = st.text_area(
                "Список обовʼязкових полів, кожне з нового рядка",
                value="Client ID\nName\nStatus\nBudget"
            )

            if st.button("Запустити перевірку обовʼязкових полів", use_container_width=True):
                required_fields = [
                    field.strip()
                    for field in required_fields_text.splitlines()
                    if field.strip()
                ]

                st.session_state.agent_state = check_required_fields(
                    state=st.session_state.agent_state,
                    df=df,
                    required_fields=required_fields
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)
                st.success("Перевірку обовʼязкових полів виконано.")
                st.rerun()

        with check_tab_2:
            st.write("Перевірка порожніх значень у вибраних полях.")

            empty_fields = st.multiselect(
                "Поля для перевірки",
                options=columns,
                default=columns[:min(3, len(columns))]
            )

            if st.button("Запустити перевірку порожніх значень", use_container_width=True):
                st.session_state.agent_state = check_empty_values(
                    state=st.session_state.agent_state,
                    df=df,
                    fields_to_check=empty_fields
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)
                st.success("Перевірку порожніх значень виконано.")
                st.rerun()

        with check_tab_3:
            st.write("Перевірка дублікатів у вибраному полі.")

            duplicate_field = st.selectbox(
                "Поле для перевірки дублікатів",
                options=columns
            )

            if st.button("Запустити перевірку дублікатів", use_container_width=True):
                st.session_state.agent_state = check_duplicates(
                    state=st.session_state.agent_state,
                    df=df,
                    field_name=duplicate_field
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)
                st.success("Перевірку дублікатів виконано.")
                st.rerun()

        with check_tab_4:
            st.write("Перевірка статусів або категорій за дозволеним списком.")

            status_field = st.selectbox(
                "Поле зі статусом / категорією",
                options=columns,
                key="status_field_select"
            )

            allowed_values_text = st.text_area(
                "Дозволені значення, кожне з нового рядка",
                value="Lead\nActive\nArchived"
            )

            if st.button("Запустити перевірку статусів", use_container_width=True):
                allowed_values = [
                    value.strip()
                    for value in allowed_values_text.splitlines()
                    if value.strip()
                ]

                st.session_state.agent_state = check_allowed_values(
                    state=st.session_state.agent_state,
                    df=df,
                    field_name=status_field,
                    allowed_values=allowed_values
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)
                st.success("Перевірку статусів виконано.")
                st.rerun()

        with check_tab_5:
            st.write("Перевірка числового поля за мінімальним і максимальним значенням.")

            numeric_field = st.selectbox(
                "Числове поле",
                options=columns,
                key="numeric_field_select"
            )

            col_min, col_max = st.columns(2)

            with col_min:
                min_value = st.number_input(
                    "Мінімальне значення",
                    value=0.0
                )

            with col_max:
                max_value = st.number_input(
                    "Максимальне значення",
                    value=10000.0
                )

            if st.button("Запустити перевірку числового діапазону", use_container_width=True):
                st.session_state.agent_state = check_numeric_range(
                    state=st.session_state.agent_state,
                    df=df,
                    field_name=numeric_field,
                    min_value=min_value,
                    max_value=max_value
                )

                st.session_state.agent_state = run_graph(st.session_state.agent_state)
                st.success("Перевірку числового діапазону виконано.")
                st.rerun()

        st.divider()

        st.subheader("Знайдені проблеми")

        issues = st.session_state.agent_state.get("issues", [])

        if not issues:
            st.success("Проблем поки не знайдено.")
        else:
            issues_df = issues_to_dataframe(issues)

            high_count = sum(1 for issue in issues if issue.get("severity") == "high")
            medium_count = sum(1 for issue in issues if issue.get("severity") == "medium")
            low_count = sum(1 for issue in issues if issue.get("severity") == "low")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Усього", len(issues))
            col2.metric("High", high_count)
            col3.metric("Medium", medium_count)
            col4.metric("Low", low_count)

            with st.expander("Показати таблицю проблем", expanded=True):
                st.dataframe(
                    issues_df,
                    use_container_width=True
                )

            with st.expander("Показати проблеми списком", expanded=False):
                for index, issue in enumerate(issues[:50], start=1):
                    render_issue(issue, index)

                if len(issues) > 50:
                    st.info(f"Показано перші 50 проблем із {len(issues)}.")

            issues_json = json.dumps(issues, ensure_ascii=False, indent=2, default=str)

            st.download_button(
                "📥 Експортувати проблеми як JSON",
                data=issues_json,
                file_name="data_quality_issues.json",
                mime="application/json"
            )


with tab_report:
    st.subheader("📋 Звіт про якість даних")

    if st.button("Сформувати / оновити звіт", use_container_width=True):
        st.session_state.agent_state = generate_quality_report(st.session_state.agent_state)
        st.session_state.agent_state = run_graph(st.session_state.agent_state)
        st.success("Звіт сформовано.")
        st.rerun()

    report = st.session_state.agent_state.get("last_report", "")

    if report:
        st.text_area(
            "Останній звіт",
            value=report,
            height=420
        )

        st.download_button(
            "📥 Завантажити звіт TXT",
            data=report,
            file_name="data_quality_report.txt",
            mime="text/plain"
        )
    else:
        st.info("Звіт ще не сформовано.")

    st.divider()

    st.subheader("💬 Експорт історії чату")

    chat_history_json = json.dumps(
        st.session_state.messages,
        ensure_ascii=False,
        indent=2
    )

    st.download_button(
        "📥 Завантажити історію чату JSON",
        data=chat_history_json,
        file_name="chat_history.json",
        mime="application/json"
    )
