"""Streamlit UI for the travel planner."""

from __future__ import annotations

import asyncio
from datetime import date

import streamlit as st
from langchain_core.tools.base import ToolException

from mcp_client import McpClientManager, McpServiceUnavailableError
from render import parse_plan


st.set_page_config(
    page_title="智能旅行助手",
    page_icon="🧳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        padding: 0.5rem 0;
        border-bottom: 3px solid #4A90D9;
        margin-bottom: 1rem;
    }
    .plan-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #2E7D32;
        text-align: center;
        margin: 1rem 0;
    }
    .day-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1565C0;
        border-bottom: 2px solid #BBDEFB;
        padding: 0.5rem 0;
        margin: 1rem 0 0.5rem;
    }
    .weather-card {
        background: #E3F2FD;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        color: #1A1A1A;
    }
    .weather-card b {
        color: #1565C0;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_planner():
    from config import CONFIG
    from agents.planner import TripPlanner

    return TripPlanner(CONFIG.create_llm())


def build_prompt(
    city: str,
    start_date: date,
    end_date: date,
    transport: list[str],
    hotel_type: str,
    preferences: list[str],
    extra: str,
) -> str:
    days = max((end_date - start_date).days, 0)
    parts = [
        f"{city}{days}日游",
        f"{start_date.strftime('%Y年%m月%d日')}-{end_date.strftime('%Y年%m月%d日')}",
    ]
    if preferences:
        parts.append(f"喜欢{'、'.join(preferences)}")
    if hotel_type:
        parts.append(f"住宿偏好{hotel_type}")
    if transport:
        parts.append(f"交通方式偏好{'、'.join(transport)}")
    if extra.strip():
        parts.append(f"额外要求: {extra.strip()}")
    parts.append("中等预算")
    return "，".join(parts)


def ensure_state() -> None:
    defaults = {
        "plan_data": None,
        "plan_raw": "",
        "plan_error": "",
        "status_lines": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_result_state() -> None:
    st.session_state.plan_data = None
    st.session_state.plan_raw = ""
    st.session_state.plan_error = ""
    st.session_state.status_lines = []


async def collect_tokens(prompt: str) -> list[str]:
    await McpClientManager().validate_access()
    planner = get_planner()
    tokens: list[str] = []
    async for token in planner.stream(prompt):
        tokens.append(token)
    return tokens


def run_planning(prompt: str) -> None:
    reset_result_state()
    with st.spinner("AI 正在为您规划旅行方案..."):
        try:
            tokens = asyncio.run(collect_tokens(prompt))
        except McpServiceUnavailableError as exc:
            st.session_state.plan_error = str(exc)
            return
        except ToolException as exc:
            st.session_state.plan_error = f"Amap Maps MCP tool call failed: {exc}"
            return
        except Exception as exc:
            st.session_state.plan_error = f"Planning failed: {exc}"
            return

    full_text = "".join(tokens)
    status_lines = [line.strip() for line in tokens if line.strip()]
    plan = parse_plan(full_text)

    st.session_state.plan_raw = full_text
    st.session_state.status_lines = status_lines
    st.session_state.plan_data = plan

    if plan is None:
        st.session_state.plan_error = (
            "规划完成了，但模型返回的内容不是可解析的结构化 JSON 计划。"
        )
    else:
        st.session_state.plan_error = ""


def render_intro() -> None:
    st.info("在左侧填写旅行参数，然后点击 **开始规划** 按钮")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("##### 🌤️ 实时天气查询")
        st.caption("接入高德地图 MCP，获取目的地准确天气预报")
    with col_b:
        st.markdown("##### 🏛️ 智能景点推荐")
        st.caption("根据你的偏好，AI 精准匹配适合的景点和路线")
    with col_c:
        st.markdown("##### 📊 预算自动汇总")
        st.caption("景点门票、餐饮、住宿、交通费用一目了然")


def render_result(plan: dict) -> None:

    st.markdown(
        (
            f"<div class='plan-title'>🗺️ {plan.get('city', '')}旅行计划 · "
            f"{plan.get('start_date', '')} ~ {plan.get('end_date', '')}</div>"
        ),
        unsafe_allow_html=True,
    )

    weather = plan.get("weather_info", [])
    if weather:
        st.markdown("##### 🌤️ 天气预报")
        cols = st.columns(len(weather))
        weather_icon_map = {
            "晴": "☀️",
            "多云": "⛅",
            "阴": "☁️",
            "小雨": "🌧️",
            "中雨": "🌧️",
            "大雨": "⛈️",
            "暴雨": "⛈️",
        }
        for index, item in enumerate(weather):
            with cols[index]:
                icon = weather_icon_map.get(item.get("day_weather", ""), "🌥️")
                st.markdown(
                    (
                        "<div class='weather-card' style='text-align:center'>"
                        f"<b>{item.get('date', '')[-5:]}</b><br>"
                        f"{icon} {item.get('day_weather', '?')}<br>"
                        f"🌡️ {item.get('day_temp', '?')}°C / "
                        f"{item.get('night_temp', '?')}°C<br>"
                        f"🧭 {item.get('wind_direction', '')}{item.get('wind_power', '')}"
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    st.markdown("##### 📅 每日行程")
    days = plan.get("days", [])
    if days:
        tabs = st.tabs([f"Day {i + 1}" for i, _ in enumerate(days)])
        for index, (tab, day) in enumerate(zip(tabs, days)):
            with tab:
                st.markdown(
                    (
                        f"<div class='day-header'>📅 {day.get('date', '')[-5:]} "
                        f"{day.get('description', '')}</div>"
                    ),
                    unsafe_allow_html=True,
                )

                hotel = day.get("hotel", {})
                if hotel.get("name"):
                    st.markdown(
                        f"🏨 **{hotel['name']}**  ·  ¥{hotel.get('estimated_cost', 0)}/晚"
                    )
                    st.caption(hotel.get("address", ""))

                transportation = day.get("transportation", "")
                if transportation:
                    st.caption(f"🚗 {transportation}")

                attractions = day.get("attractions", [])
                if attractions:
                    st.markdown("**🏛️ 景点**")
                    for attraction in attractions:
                        with st.container(border=True):
                            ticket_price = attraction.get("ticket_price", 0)
                            ticket_label = "免费" if ticket_price == 0 else f"¥{ticket_price}"
                            st.markdown(
                                (
                                    f"**{attraction.get('name', '?')}**  |  "
                                    f"{attraction.get('category', '')}  |  "
                                    f"⏱️ {attraction.get('visit_duration', 0)}分钟  |  "
                                    f"🎫 {ticket_label}"
                                )
                            )
                            if attraction.get("address"):
                                st.caption(attraction["address"])
                            if attraction.get("description"):
                                st.caption(attraction["description"])

                meals = day.get("meals", [])
                if meals:
                    st.markdown("**🍽️ 餐饮推荐**")
                    meal_cols = st.columns(len(meals))
                    meal_types = {
                        "breakfast": "早餐",
                        "lunch": "午餐",
                        "dinner": "晚餐",
                    }
                    for col, meal in zip(meal_cols, meals):
                        with col:
                            st.markdown(
                                (
                                    f"**{meal_types.get(meal.get('type', ''), '餐饮')}**\n\n"
                                    f"{meal.get('name', '?')}\n\n"
                                    f"¥{meal.get('estimated_cost', 0)}"
                                )
                            )

    budget = plan.get("budget", {})
    if budget:
        st.markdown("---")
        st.markdown("##### 📊 预算汇总")
        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        with bc1:
            st.metric("景点门票", f"¥{budget.get('total_attractions', 0):,}")
        with bc2:
            st.metric("酒店住宿", f"¥{budget.get('total_hotels', 0):,}")
        with bc3:
            st.metric("餐饮美食", f"¥{budget.get('total_meals', 0):,}")
        with bc4:
            st.metric("交通出行", f"¥{budget.get('total_transportation', 0):,}")
        with bc5:
            st.metric("总计", f"¥{budget.get('total', 0):,}")

    suggestions = plan.get("overall_suggestions", "")
    if suggestions:
        st.markdown("---")
        st.markdown("##### 💡 旅行建议")
        for tip in suggestions.replace("；", ";").split(";"):
            tip = tip.strip()
            if tip:
                st.markdown(f"- {tip}")

    st.markdown("---")
    st.markdown("##### 📄 导出计划")
    st.download_button(
        label="下载 Markdown",
        data=build_markdown(plan),
        file_name=f"{plan.get('city', '旅行')}_旅行计划.md",
        mime="text/markdown",
        use_container_width=True,
    )


def build_markdown(plan: dict) -> str:
    lines = [
        f"# {plan.get('city', '')}旅行计划",
        "",
        f"**日期:** {plan.get('start_date', '')} ~ {plan.get('end_date', '')}",
        "",
        "## 天气预报",
        "",
    ]
    for weather in plan.get("weather_info", []):
        lines.append(
            (
                f"- {weather.get('date', '')[-5:]}: "
                f"{weather.get('day_weather', '')}/{weather.get('night_weather', '')} "
                f"{weather.get('day_temp', '')}°C~{weather.get('night_temp', '')}°C"
            )
        )

    lines.extend(["", "## 每日行程", ""])
    for index, day in enumerate(plan.get("days", []), start=1):
        lines.append(
            f"### Day {index} - {day.get('date', '')[-5:]} {day.get('description', '')}"
        )
        hotel = day.get("hotel", {})
        if hotel.get("name"):
            lines.append(
                f"- **住宿:** {hotel['name']} · ¥{hotel.get('estimated_cost', 0)}/晚"
            )
        if day.get("transportation"):
            lines.append(f"- **交通:** {day.get('transportation', '')}")
        for attraction in day.get("attractions", []):
            lines.append(
                (
                    f"  - **{attraction.get('name', '')}** "
                    f"({attraction.get('category', '')}) · "
                    f"{attraction.get('visit_duration', 0)}分钟 · "
                    f"¥{attraction.get('ticket_price', 0)}"
                )
            )
        for meal in day.get("meals", []):
            lines.append(
                f"  - {meal.get('type', 'meal')}: {meal.get('name', '')} · ¥{meal.get('estimated_cost', 0)}"
            )
        lines.append("")

    budget = plan.get("budget", {})
    if budget:
        lines.extend(
            [
                "## 预算汇总",
                "",
                f"- 景点门票: ¥{budget.get('total_attractions', 0):,}",
                f"- 酒店住宿: ¥{budget.get('total_hotels', 0):,}",
                f"- 餐饮美食: ¥{budget.get('total_meals', 0):,}",
                f"- 交通出行: ¥{budget.get('total_transportation', 0):,}",
                f"- 总计: ¥{budget.get('total', 0):,}",
            ]
        )

    suggestions = plan.get("overall_suggestions", "")
    if suggestions:
        lines.extend(["", "## 旅行建议", ""])
        for tip in suggestions.replace("；", ";").split(";"):
            tip = tip.strip()
            if tip:
                lines.append(f"- {tip}")

    return "\n".join(lines) + "\n"


ensure_state()

st.markdown("<div class='main-header'>🧳 智能旅行助手</div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 📋 旅行参数")
    city = st.text_input("📍 目的地城市", placeholder="例如: 杭州、成都、三亚...")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("📅 开始日期", value=date.today())
    with col2:
        end_date = st.date_input("📅 结束日期", value=date.today())

    if end_date >= start_date:
        st.info(f"📌 共计 **{(end_date - start_date).days}** 天")
    else:
        st.error("结束日期不能早于开始日期")

    st.markdown("---")
    st.markdown("### 🚗 交通方式")
    transport_options = ["公共交通", "自驾", "打车/网约车", "骑行", "步行"]
    transport_selected = [
        option for option in transport_options if st.checkbox(option, key=f"trans_{option}")
    ]

    st.markdown("---")
    st.markdown("### 🏨 住宿偏好")
    hotel_type = st.selectbox(
        "住宿类型",
        ["不限", "经济型酒店", "中档型酒店", "豪华型酒店", "民宿/客栈", "青年旅舍"],
        index=2,
        label_visibility="collapsed",
    )
    hotel_type = "" if hotel_type == "不限" else hotel_type

    st.markdown("---")
    st.markdown("### 🎯 旅行偏好")
    preference_options = [
        "自然风光",
        "历史文化",
        "美食探店",
        "休闲度假",
        "艺术展览",
        "购物逛街",
        "亲子乐园",
    ]
    pref_selected = [
        option
        for option in preference_options
        if st.checkbox(option, key=f"pref_{option}")
    ]

    st.markdown("---")
    st.markdown("### 💬 额外要求")
    extra_requirements = st.text_area(
        "补充说明",
        placeholder="例如: 带老人出行需要轻松行程、想在市中心活动...",
        label_visibility="collapsed",
    )

    st.markdown("---")
    submit_btn = st.button("🚀 开始规划", type="primary", use_container_width=True)


if submit_btn:
    if not city.strip():
        st.error("请输入目的地城市")
    elif end_date < start_date:
        st.error("结束日期不能早于开始日期")
    else:
        prompt = build_prompt(
            city,
            start_date,
            end_date,
            transport_selected,
            hotel_type,
            pref_selected,
            extra_requirements,
        )
        run_planning(prompt)


if st.session_state.plan_error:
    st.error(st.session_state.plan_error)

if st.session_state.plan_data is None:
    if st.session_state.plan_raw:
        with st.expander("查看最近一次原始输出", expanded=False):
            st.code(st.session_state.plan_raw, language="json")
    else:
        render_intro()
else:
    render_result(st.session_state.plan_data)
