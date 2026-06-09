
import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict, total=False):
    thread_id: str
    schema_info: Dict[str, Any]
    issues: List[Dict[str, Any]]
    last_report: str
    tool_call_log: List[Dict[str, Any]]


def create_initial_state() -> AgentState:
    return {
        "thread_id": str(uuid.uuid4()),
        "schema_info": {},
        "issues": [],
        "last_report": "",
        "tool_call_log": []
    }


def normalize_name(value: Any) -> str:
    return str(value).strip().lower()


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, str) and not value.strip():
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def log_tool_call(
    state: AgentState,
    tool_name: str,
    summary: str
) -> AgentState:
    logs = state.get("tool_call_log", [])

    logs.append({
        "tool": tool_name,
        "summary": summary,
        "timestamp": datetime.now().isoformat(timespec="seconds")
    })

    state["tool_call_log"] = logs
    return state


def set_schema_from_dataframe(
    state: AgentState,
    df: pd.DataFrame,
    platform: str = "Notion / Coda",
    table_name: str = "Uploaded database"
) -> AgentState:
    fields = []

    for column in df.columns:
        non_empty_values = df[column].dropna()
        sample_values = non_empty_values.astype(str).head(5).tolist()

        fields.append({
            "name": str(column),
            "type": str(df[column].dtype),
            "non_empty_count": int(non_empty_values.shape[0]),
            "empty_count": int(df[column].isna().sum()),
            "sample_values": sample_values
        })

    schema_info = {
        "platform": platform,
        "table_name": table_name,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "fields": fields,
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    state["schema_info"] = schema_info

    return log_tool_call(
        state,
        "set_schema_from_dataframe",
        f"Схему таблиці '{table_name}' збережено. Рядків: {df.shape[0]}, колонок: {df.shape[1]}."
    )


def check_required_fields(
    state: AgentState,
    df: pd.DataFrame,
    required_fields: List[str]
) -> AgentState:
    existing_fields = {
        normalize_name(column): column
        for column in df.columns
    }

    new_issues = []

    for field in required_fields:
        if normalize_name(field) not in existing_fields:
            new_issues.append({
                "type": "missing_required_field",
                "severity": "high",
                "field": field,
                "row": None,
                "description": f"У таблиці відсутнє обовʼязкове поле '{field}'.",
                "recommendation": f"Додати поле '{field}' у базу Notion / Coda або уточнити список обовʼязкових полів."
            })

    state["issues"] = state.get("issues", []) + new_issues

    if new_issues:
        summary = f"Перевірка обовʼязкових полів завершена. Знайдено проблем: {len(new_issues)}."
    else:
        summary = "Перевірка обовʼязкових полів завершена. Усі обовʼязкові поля присутні."

    return log_tool_call(state, "check_required_fields", summary)


def check_empty_values(
    state: AgentState,
    df: pd.DataFrame,
    fields_to_check: Optional[List[str]] = None
) -> AgentState:
    fields = fields_to_check or list(df.columns)
    new_issues = []

    for field in fields:
        if field not in df.columns:
            new_issues.append({
                "type": "field_not_found",
                "severity": "medium",
                "field": field,
                "row": None,
                "description": f"Поле '{field}' не знайдено в таблиці.",
                "recommendation": f"Перевірити назву поля '{field}'."
            })
            continue

        empty_rows = df[df[field].isna() | (df[field].astype(str).str.strip() == "")].index.tolist()

        for row_index in empty_rows:
            new_issues.append({
                "type": "empty_value",
                "severity": "medium",
                "field": field,
                "row": int(row_index) + 1,
                "description": f"У рядку {int(row_index) + 1} поле '{field}' порожнє.",
                "recommendation": f"Заповнити поле '{field}' або перевірити, чи воно справді не є обовʼязковим."
            })

    state["issues"] = state.get("issues", []) + new_issues

    if new_issues:
        summary = f"Перевірка порожніх значень завершена. Знайдено проблем: {len(new_issues)}."
    else:
        summary = "Перевірка порожніх значень завершена. Проблем не знайдено."

    return log_tool_call(state, "check_empty_values", summary)


def check_duplicates(
    state: AgentState,
    df: pd.DataFrame,
    field_name: str
) -> AgentState:
    new_issues = []

    if field_name not in df.columns:
        new_issues.append({
            "type": "field_not_found",
            "severity": "medium",
            "field": field_name,
            "row": None,
            "description": f"Поле '{field_name}' не знайдено в таблиці.",
            "recommendation": f"Перевірити назву поля '{field_name}'."
        })

        state["issues"] = state.get("issues", []) + new_issues
        return log_tool_call(state, "check_duplicates", "Перевірку дублікатів не виконано, бо поле не знайдено.")

    normalized_values = df[field_name].astype(str).str.strip().str.lower()
    duplicated_mask = normalized_values.duplicated(keep=False) & (normalized_values != "")

    duplicated_rows = df[duplicated_mask]

    for row_index, row in duplicated_rows.iterrows():
        new_issues.append({
            "type": "duplicate_value",
            "severity": "high",
            "field": field_name,
            "row": int(row_index) + 1,
            "value": row[field_name],
            "description": f"У рядку {int(row_index) + 1} знайдено дубль у полі '{field_name}': {row[field_name]}.",
            "recommendation": f"Перевірити дублікати у полі '{field_name}' та обʼєднати або перейменувати записи."
        })

    state["issues"] = state.get("issues", []) + new_issues

    if new_issues:
        summary = f"Перевірка дублікатів у полі '{field_name}' завершена. Знайдено проблем: {len(new_issues)}."
    else:
        summary = f"Перевірка дублікатів у полі '{field_name}' завершена. Дублікатів не знайдено."

    return log_tool_call(state, "check_duplicates", summary)


def check_allowed_values(
    state: AgentState,
    df: pd.DataFrame,
    field_name: str,
    allowed_values: List[str]
) -> AgentState:
    new_issues = []

    if field_name not in df.columns:
        new_issues.append({
            "type": "field_not_found",
            "severity": "medium",
            "field": field_name,
            "row": None,
            "description": f"Поле '{field_name}' не знайдено в таблиці.",
            "recommendation": f"Перевірити назву поля '{field_name}'."
        })

        state["issues"] = state.get("issues", []) + new_issues
        return log_tool_call(state, "check_allowed_values", "Перевірку статусів не виконано, бо поле не знайдено.")

    allowed_normalized = {
        normalize_name(value)
        for value in allowed_values
    }

    for row_index, value in df[field_name].items():
        if pd.isna(value) or str(value).strip() == "":
            new_issues.append({
                "type": "empty_category_value",
                "severity": "medium",
                "field": field_name,
                "row": int(row_index) + 1,
                "value": None,
                "description": f"У рядку {int(row_index) + 1} поле '{field_name}' порожнє.",
                "recommendation": f"Заповнити поле '{field_name}' одним із дозволених значень: {allowed_values}."
            })
            continue

        if normalize_name(value) not in allowed_normalized:
            new_issues.append({
                "type": "invalid_category_value",
                "severity": "high",
                "field": field_name,
                "row": int(row_index) + 1,
                "value": value,
                "description": f"У рядку {int(row_index) + 1} значення '{value}' не входить до дозволеного списку.",
                "recommendation": f"Замінити '{value}' на одне з дозволених значень: {allowed_values}."
            })

    state["issues"] = state.get("issues", []) + new_issues

    if new_issues:
        summary = f"Перевірка дозволених значень у полі '{field_name}' завершена. Знайдено проблем: {len(new_issues)}."
    else:
        summary = f"Перевірка дозволених значень у полі '{field_name}' завершена. Проблем не знайдено."

    return log_tool_call(state, "check_allowed_values", summary)


def check_numeric_range(
    state: AgentState,
    df: pd.DataFrame,
    field_name: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None
) -> AgentState:
    new_issues = []

    if field_name not in df.columns:
        new_issues.append({
            "type": "field_not_found",
            "severity": "medium",
            "field": field_name,
            "row": None,
            "description": f"Поле '{field_name}' не знайдено в таблиці.",
            "recommendation": f"Перевірити назву поля '{field_name}'."
        })

        state["issues"] = state.get("issues", []) + new_issues
        return log_tool_call(state, "check_numeric_range", "Перевірку числового діапазону не виконано, бо поле не знайдено.")

    for row_index, raw_value in df[field_name].items():
        number = safe_float(raw_value)

        if number is None:
            new_issues.append({
                "type": "invalid_numeric_value",
                "severity": "high",
                "field": field_name,
                "row": int(row_index) + 1,
                "value": raw_value,
                "description": f"У рядку {int(row_index) + 1} поле '{field_name}' має нечислове або порожнє значення.",
                "recommendation": f"Замінити значення у полі '{field_name}' на число."
            })
            continue

        if min_value is not None and number < min_value:
            new_issues.append({
                "type": "numeric_value_below_min",
                "severity": "high",
                "field": field_name,
                "row": int(row_index) + 1,
                "value": number,
                "description": f"У рядку {int(row_index) + 1} значення {number} менше мінімуму {min_value}.",
                "recommendation": f"Перевірити значення та встановити число не менше {min_value}."
            })

        if max_value is not None and number > max_value:
            new_issues.append({
                "type": "numeric_value_above_max",
                "severity": "high",
                "field": field_name,
                "row": int(row_index) + 1,
                "value": number,
                "description": f"У рядку {int(row_index) + 1} значення {number} більше максимуму {max_value}.",
                "recommendation": f"Перевірити значення та встановити число не більше {max_value}."
            })

    state["issues"] = state.get("issues", []) + new_issues

    if new_issues:
        summary = f"Перевірка числового діапазону для поля '{field_name}' завершена. Знайдено проблем: {len(new_issues)}."
    else:
        summary = f"Перевірка числового діапазону для поля '{field_name}' завершена. Проблем не знайдено."

    return log_tool_call(state, "check_numeric_range", summary)


def generate_quality_report(state: AgentState) -> AgentState:
    issues = state.get("issues", [])
    schema_info = state.get("schema_info", {})

    table_name = schema_info.get("table_name", "невідома таблиця")
    platform = schema_info.get("platform", "Notion / Coda")

    unique_issues = []
    seen = set()

    for issue in issues:
        key = json.dumps(issue, ensure_ascii=False, sort_keys=True, default=str)

        if key not in seen:
            unique_issues.append(issue)
            seen.add(key)

    high_count = sum(1 for issue in unique_issues if issue.get("severity") == "high")
    medium_count = sum(1 for issue in unique_issues if issue.get("severity") == "medium")
    low_count = sum(1 for issue in unique_issues if issue.get("severity") == "low")

    if not unique_issues:
        report = (
            f"Звіт про якість даних для таблиці '{table_name}' ({platform})\n\n"
            f"Явних проблем не знайдено.\n"
            f"Таблиця виглядає готовою для подальшої роботи."
        )
    else:
        lines = [
            f"Звіт про якість даних для таблиці '{table_name}' ({platform})",
            "",
            f"Усього знайдено проблем: {len(unique_issues)}",
            f"High: {high_count}",
            f"Medium: {medium_count}",
            f"Low: {low_count}",
            "",
            "Основні проблеми:"
        ]

        for index, issue in enumerate(unique_issues[:30], start=1):
            field = issue.get("field", "невідоме поле")
            row = issue.get("row", "-")
            description = issue.get("description", "Без опису")
            recommendation = issue.get("recommendation", "Потрібна ручна перевірка.")

            lines.append(
                f"{index}. Поле: {field}; рядок: {row}; проблема: {description}; рекомендація: {recommendation}"
            )

        if len(unique_issues) > 30:
            lines.append("")
            lines.append(f"Показано перші 30 проблем із {len(unique_issues)}.")

        report = "\n".join(lines)

    state["last_report"] = report

    return log_tool_call(
        state,
        "generate_quality_report",
        f"Звіт сформовано. Кількість унікальних проблем: {len(unique_issues)}."
    )


def clear_issues(state: AgentState) -> AgentState:
    state["issues"] = []
    state["last_report"] = ""

    return log_tool_call(
        state,
        "clear_issues",
        "Список проблем очищено."
    )


def graph_node(state: AgentState) -> AgentState:
    return state


def build_quality_graph():
    builder = StateGraph(AgentState)

    builder.add_node("data_quality_agent", graph_node)

    builder.add_edge(START, "data_quality_agent")
    builder.add_edge("data_quality_agent", END)

    return builder.compile()


quality_graph = build_quality_graph()


def run_graph(state: AgentState) -> AgentState:
    return quality_graph.invoke(state)
