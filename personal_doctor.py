import streamlit as st
import pandas as pd
from datetime import datetime, date, time
import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# 페이지 설정
st.set_page_config(
    page_title="나의 주치의 · 약사",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일링
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        color: #0e7c66;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .sub-header {
        text-align: center;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }
    .disclaimer-box {
        background-color: #fff7ed;
        border-left: 4px solid #f59e0b;
        padding: 1rem 1.2rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #92400e;
    }
    .emergency-box {
        background-color: #fef2f2;
        border-left: 4px solid #dc2626;
        padding: 1rem 1.2rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        color: #991b1b;
    }
    .info-card {
        background-color: #f0fdf4;
        padding: 1.2rem;
        border-radius: 0.6rem;
        border-left: 4px solid #0e7c66;
        margin: 0.6rem 0;
    }
    .med-card {
        background-color: #f0f9ff;
        padding: 0.9rem 1.1rem;
        border-radius: 0.6rem;
        border-left: 4px solid #0284c7;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 상수 및 안전 관련 설정
# ---------------------------------------------------------------------------
MODEL_NAME = "gemini-2.5-flash"

# 응급 상황을 시사하는 키워드 (한국어 상담 대응용)
EMERGENCY_KEYWORDS = [
    "가슴이 조여", "가슴 통증", "숨을 못", "숨쉬기 힘들", "호흡곤란",
    "의식을 잃", "쓰러졌", "말이 어눌", "한쪽 마비", "얼굴이 처",
    "심한 출혈", "피를 토", "경련", "발작", "자살", "죽고 싶",
    "극심한 두통", "갑작스러운 시야", "약을 너무 많이", "과다복용",
    "아나필락시스", "목이 부어",
]

DISCLAIMER = (
    "본 서비스는 일반적인 건강 정보를 제공하는 AI 도우미이며, "
    "의사·약사의 진단이나 처방을 대신할 수 없습니다. "
    "정확한 진단과 치료는 반드시 의료 전문가와 상담하세요."
)


def build_profile_context():
    """세션에 저장된 사용자 프로필을 텍스트 컨텍스트로 변환"""
    p = st.session_state.get("profile", {})
    meds = st.session_state.get("medications", [])

    lines = ["[사용자 건강 프로필]"]
    if p.get("name"):
        lines.append(f"- 이름/호칭: {p['name']}")
    if p.get("age"):
        lines.append(f"- 나이: {p['age']}세")
    if p.get("sex") and p["sex"] != "선택 안 함":
        lines.append(f"- 성별: {p['sex']}")
    if p.get("height"):
        lines.append(f"- 키: {p['height']}cm")
    if p.get("weight"):
        lines.append(f"- 몸무게: {p['weight']}kg")
    if p.get("height") and p.get("weight"):
        try:
            bmi = p["weight"] / ((p["height"] / 100) ** 2)
            lines.append(f"- BMI: {bmi:.1f}")
        except ZeroDivisionError:
            pass
    if p.get("pregnant") and p.get("pregnant") != "해당 없음":
        lines.append(f"- 임신/수유: {p['pregnant']}")
    if p.get("conditions"):
        lines.append(f"- 기저질환/병력: {p['conditions']}")
    if p.get("allergies"):
        lines.append(f"- 알레르기: {p['allergies']}")
    if p.get("lifestyle"):
        lines.append(f"- 생활습관(흡연/음주 등): {p['lifestyle']}")

    if meds:
        lines.append("\n[현재 복용 중인 약]")
        for m in meds:
            detail = m.get("name", "")
            if m.get("dose"):
                detail += f" / 용량: {m['dose']}"
            if m.get("schedule"):
                detail += f" / 복용시점: {m['schedule']}"
            lines.append(f"- {detail}")

    records = st.session_state.get("health_records", [])
    if records:
        lines.append("\n[건강검진 이력 (업로드한 결과지 분석 요약)]")
        for r in records:
            label = r.get("date") or r.get("label") or "검진"
            lines.append(f"◆ {label}\n{r.get('summary', '').strip()}")

    if len(lines) == 1:
        return "[사용자 건강 프로필: 아직 입력된 정보 없음]"
    return "\n".join(lines)


def check_emergency(text):
    """응급 키워드 포함 여부 확인"""
    return [kw for kw in EMERGENCY_KEYWORDS if kw in text]


def get_client():
    """Gemini 클라이언트 반환 (없으면 None)"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def ask_gemini(system_role, user_content, temperature=0.5):
    """공통 Gemini 호출 함수"""
    client = get_client()
    if client is None:
        return ("⚠️ Gemini API 키가 설정되지 않았습니다. "
                "`.env` 파일에 `GEMINI_API_KEY`를 설정해주세요.")

    profile_context = build_profile_context()
    full_prompt = f"""{system_role}

{profile_context}

[사용자 요청]
{user_content}

주의: 답변 마지막에는 항상 "이 정보는 참고용이며, 정확한 진단·처방은 의료 전문가와 상담하세요."
라는 안내를 한 줄 덧붙이세요. 심각하거나 응급으로 의심되는 증상이면 즉시 병원 방문 또는 119를 안내하세요.
모든 답변은 한국어로, 이해하기 쉽고 구체적으로 작성하세요."""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=10000,
                thinking_config=types.ThinkingConfig(thinking_budget=-1),
            ),
        )
        return response.text
    except Exception as e:  # noqa: BLE001
        return f"❌ AI 응답 생성 중 오류가 발생했습니다: {str(e)}"


def analyze_health_image(image_bytes, mime_type, extra_note=""):
    """건강검진 결과지 이미지를 Gemini 비전으로 분석하여 요약을 반환"""
    client = get_client()
    if client is None:
        return ("⚠️ Gemini API 키가 설정되지 않았습니다. "
                "`.env` 파일에 `GEMINI_API_KEY`를 설정해주세요.")

    prompt = f"""당신은 건강검진 결과를 해석해 주는 의료 전문가입니다.
첨부된 건강검진 결과지 이미지를 읽고 아래 형식으로 한국어로 정리해 주세요.

1. 📅 검진일 / 종류 (읽을 수 있으면)
2. 📋 주요 검사 수치: 항목명 | 결과값 | 정상범위 | 상태(정상/주의/이상) 를 표로 정리
3. ⚠️ 정상 범위를 벗어난 항목과 그 의미
4. 🩺 종합 소견 및 생활습관/추가검진 제안

읽을 수 없는 값은 추측하지 말고 '판독 불가'로 표시하세요.
{('추가 참고: ' + extra_note) if extra_note else ''}

답변 마지막에 "이 요약은 참고용이며, 정확한 해석은 검진 의료기관·의사와 상담하세요."를 덧붙이세요."""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=10000,
                thinking_config=types.ThinkingConfig(thinking_budget=-1),
            ),
        )
        return response.text
    except Exception as e:  # noqa: BLE001
        return f"❌ 이미지 분석 중 오류가 발생했습니다: {str(e)}"


# ---------------------------------------------------------------------------
# 세션 상태 초기화
# ---------------------------------------------------------------------------
if "profile" not in st.session_state:
    st.session_state.profile = {}
if "medications" not in st.session_state:
    st.session_state.medications = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "health_records" not in st.session_state:
    st.session_state.health_records = []


# ---------------------------------------------------------------------------
# 헤더
# ---------------------------------------------------------------------------
st.markdown('<h1 class="main-header">🩺 나의 주치의 · 약사</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">건강 상담부터 복약 관리까지, AI 건강 도우미</p>',
            unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer-box">⚠️ <b>안내</b><br>{DISCLAIMER}</div>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 사이드바: 내 건강 프로필
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("👤 내 건강 프로필")
    st.caption("입력한 정보는 상담 시 AI에게 함께 전달되어 맞춤형 답변에 활용됩니다. "
               "(서버에 저장되지 않으며 현재 세션에서만 유지됩니다.)")

    with st.form("profile_form"):
        p = st.session_state.profile
        name = st.text_input("이름/호칭", value=p.get("name", ""))
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("나이", min_value=0, max_value=120,
                                  value=int(p.get("age", 0)))
            height = st.number_input("키(cm)", min_value=0.0, max_value=250.0,
                                     value=float(p.get("height", 0.0)), step=0.5)
        with col2:
            sex = st.selectbox("성별", ["선택 안 함", "남성", "여성"],
                               index=["선택 안 함", "남성", "여성"].index(
                                   p.get("sex", "선택 안 함")))
            weight = st.number_input("몸무게(kg)", min_value=0.0, max_value=300.0,
                                     value=float(p.get("weight", 0.0)), step=0.5)
        pregnant = st.selectbox(
            "임신/수유 여부",
            ["해당 없음", "임신 중", "수유 중", "임신 계획 중"],
            index=["해당 없음", "임신 중", "수유 중", "임신 계획 중"].index(
                p.get("pregnant", "해당 없음")))
        conditions = st.text_area("기저질환 / 병력",
                                  value=p.get("conditions", ""),
                                  placeholder="예: 고혈압, 당뇨, 위염 등")
        allergies = st.text_area("알레르기",
                                 value=p.get("allergies", ""),
                                 placeholder="예: 페니실린, 아스피린, 특정 음식 등")
        lifestyle = st.text_input("생활습관",
                                  value=p.get("lifestyle", ""),
                                  placeholder="예: 비흡연, 주 2회 음주")

        submitted = st.form_submit_button("💾 프로필 저장", use_container_width=True)
        if submitted:
            st.session_state.profile = {
                "name": name, "age": age, "sex": sex,
                "height": height, "weight": weight,
                "pregnant": pregnant, "conditions": conditions,
                "allergies": allergies, "lifestyle": lifestyle,
            }
            st.success("프로필이 저장되었습니다!")

    # BMI 표시
    if st.session_state.profile.get("height") and st.session_state.profile.get("weight"):
        try:
            h = st.session_state.profile["height"] / 100
            w = st.session_state.profile["weight"]
            bmi = w / (h ** 2)
            if bmi < 18.5:
                cat = "저체중"
            elif bmi < 23:
                cat = "정상"
            elif bmi < 25:
                cat = "과체중"
            else:
                cat = "비만"
            st.metric("BMI", f"{bmi:.1f}", cat)
        except ZeroDivisionError:
            pass

    st.divider()
    api_ok = bool(os.getenv("GEMINI_API_KEY"))
    st.write(f"🔑 Gemini API: {'✅ 연결됨' if api_ok else '❌ 미설정'}")


# ---------------------------------------------------------------------------
# 메인 탭 구성
# ---------------------------------------------------------------------------
tab_doctor, tab_pharma, tab_meds, tab_records, tab_chat = st.tabs([
    "🩺 증상 상담 (주치의)",
    "💊 약 정보 (약사)",
    "🗓️ 복약 관리",
    "🧾 건강검진 분석",
    "💬 건강 대화",
])


# ---------------- 탭 1: 증상 상담 (주치의) ----------------
with tab_doctor:
    st.subheader("🩺 증상 상담")
    st.write("현재 겪고 있는 증상을 자세히 적어주세요. AI 주치의가 가능한 원인과 "
             "대처 방법, 병원 방문이 필요한 시점을 안내해 드립니다.")

    col_a, col_b = st.columns(2)
    with col_a:
        symptom = st.text_area(
            "증상 설명",
            height=140,
            placeholder="예: 3일 전부터 마른기침과 미열(37.8도)이 있고, 목이 따끔합니다.",
            key="symptom_input",
        )
    with col_b:
        duration = st.text_input("증상 지속 기간", placeholder="예: 3일째")
        severity = st.select_slider(
            "증상 정도",
            options=["매우 약함", "약함", "보통", "심함", "매우 심함"],
            value="보통",
        )
        onset = st.text_input("추가 정보", placeholder="예: 밤에 심해짐, 열 동반")

    if st.button("🔍 증상 분석 받기", type="primary", use_container_width=True):
        if not symptom.strip():
            st.warning("증상을 입력해주세요.")
        else:
            combined = (f"증상: {symptom}\n지속 기간: {duration}\n"
                        f"증상 정도: {severity}\n추가 정보: {onset}")
            hits = check_emergency(symptom)
            if hits:
                st.markdown(
                    '<div class="emergency-box">🚨 <b>응급 상황이 의심됩니다.</b><br>'
                    '입력하신 증상은 즉각적인 진료가 필요할 수 있습니다. '
                    '지체하지 말고 <b>119에 연락</b>하거나 가까운 응급실을 방문하세요.</div>',
                    unsafe_allow_html=True,
                )

            system_role = (
                "당신은 친절하고 신중한 1차 진료 주치의입니다. "
                "환자의 증상을 듣고 (1) 가능성 있는 원인들, (2) 집에서 할 수 있는 대처법, "
                "(3) 병원(진료과 포함) 방문이 필요한 경고 신호, (4) 응급 여부를 "
                "차분하게 설명합니다. 확정 진단을 내리지 말고 가능성으로 설명하며, "
                "과도한 불안을 주지 않되 위험 신호는 분명히 알려주세요."
            )
            with st.spinner("AI 주치의가 증상을 분석하고 있습니다..."):
                answer = ask_gemini(system_role, combined, temperature=0.4)
            st.markdown(f'<div class="info-card">{answer}</div>',
                        unsafe_allow_html=True)


# ---------------- 탭 2: 약 정보 (약사) ----------------
with tab_pharma:
    st.subheader("💊 약 정보 & 상호작용 상담")
    st.write("궁금한 약의 이름을 입력하면 효능, 복용법, 주의사항을 알려드립니다. "
             "여러 약을 함께 입력하면 상호작용도 확인해 드립니다.")

    pharma_mode = st.radio(
        "무엇을 도와드릴까요?",
        ["약 정보 조회", "약물 상호작용 확인", "증상별 일반의약품 추천"],
        horizontal=True,
    )

    if pharma_mode == "약 정보 조회":
        drug = st.text_input("약 이름", placeholder="예: 타이레놀, 이부프로펜, 아모잘탄")
        if st.button("📋 약 정보 조회", type="primary", use_container_width=True):
            if not drug.strip():
                st.warning("약 이름을 입력해주세요.")
            else:
                system_role = (
                    "당신은 경험 많은 약사입니다. 특정 약에 대해 "
                    "성분/효능, 일반적인 용법·용량, 주요 부작용, 복용 시 주의사항, "
                    "함께 먹으면 안 되는 약이나 음식을 항목별로 명확히 설명하세요. "
                    "사용자 프로필(기저질환, 알레르기, 임신 여부 등)을 고려해 주의점을 "
                    "개인화하세요."
                )
                with st.spinner("약사가 정보를 확인하고 있습니다..."):
                    answer = ask_gemini(system_role, f"'{drug}'에 대해 알려주세요.",
                                        temperature=0.3)
                st.markdown(f'<div class="info-card">{answer}</div>',
                            unsafe_allow_html=True)

    elif pharma_mode == "약물 상호작용 확인":
        st.caption("확인하고 싶은 약들을 한 줄에 하나씩 입력하세요. "
                   "현재 복용 중인 약도 자동으로 함께 검토됩니다.")
        drugs_text = st.text_area(
            "확인할 약 목록",
            height=120,
            placeholder="예:\n아스피린\n와파린\n오메가3",
        )
        if st.button("🔗 상호작용 확인", type="primary", use_container_width=True):
            current = [m["name"] for m in st.session_state.medications if m.get("name")]
            new_list = [d.strip() for d in drugs_text.splitlines() if d.strip()]
            all_drugs = current + new_list
            if len(all_drugs) < 2:
                st.warning("상호작용을 확인하려면 최소 2가지 이상의 약이 필요합니다. "
                           "(현재 복용약 포함)")
            else:
                content = ("다음 약들을 함께 복용할 때의 상호작용, 위험도, 주의사항을 "
                           f"알려주세요: {', '.join(all_drugs)}")
                system_role = (
                    "당신은 약물 상호작용 전문 약사입니다. 제시된 약들 간의 "
                    "상호작용을 위험도(높음/중간/낮음)로 구분해 표처럼 정리하고, "
                    "각 조합의 이유와 대처법을 설명하세요. 위험한 조합은 명확히 경고하세요."
                )
                with st.spinner("약물 상호작용을 분석하고 있습니다..."):
                    answer = ask_gemini(system_role, content, temperature=0.3)
                st.markdown(f'<div class="info-card">{answer}</div>',
                            unsafe_allow_html=True)

    else:  # 증상별 일반의약품 추천
        symptom_otc = st.text_input(
            "증상", placeholder="예: 콧물과 코막힘, 소화불량, 근육통")
        if st.button("💡 일반의약품 추천", type="primary", use_container_width=True):
            if not symptom_otc.strip():
                st.warning("증상을 입력해주세요.")
            else:
                system_role = (
                    "당신은 약국 약사입니다. 처방전 없이 살 수 있는 일반의약품(OTC) "
                    "위주로 성분 계열과 대표 제품 예시를 안내하고, 복용법과 주의사항, "
                    "며칠 이상 지속되면 병원에 가야 하는지를 설명하세요. "
                    "사용자 프로필의 알레르기·기저질환·임신 여부를 반드시 고려하세요."
                )
                with st.spinner("약사가 적절한 약을 찾고 있습니다..."):
                    answer = ask_gemini(
                        system_role,
                        f"'{symptom_otc}' 증상에 도움이 될 만한 일반의약품을 추천해주세요.",
                        temperature=0.4,
                    )
                st.markdown(f'<div class="info-card">{answer}</div>',
                            unsafe_allow_html=True)


# ---------------- 탭 3: 복약 관리 ----------------
with tab_meds:
    st.subheader("🗓️ 복약 관리")
    st.write("복용 중인 약을 등록해 두면 상담 시 자동으로 반영되고, "
             "복용 일정을 한눈에 확인할 수 있습니다.")

    with st.form("add_med_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            m_name = st.text_input("약 이름", placeholder="예: 아모잘탄")
        with c2:
            m_dose = st.text_input("용량", placeholder="예: 1정")
        with c3:
            m_schedule = st.multiselect(
                "복용 시점",
                ["아침", "점심", "저녁", "취침 전", "식전", "식후", "필요 시"],
            )
        m_note = st.text_input("메모 (선택)", placeholder="예: 혈압약, 공복 피하기")
        add_med = st.form_submit_button("➕ 약 추가", use_container_width=True)
        if add_med:
            if not m_name.strip():
                st.warning("약 이름을 입력해주세요.")
            else:
                st.session_state.medications.append({
                    "name": m_name.strip(),
                    "dose": m_dose.strip(),
                    "schedule": ", ".join(m_schedule),
                    "note": m_note.strip(),
                })
                st.success(f"'{m_name}'이(가) 추가되었습니다.")

    meds = st.session_state.medications
    if meds:
        st.markdown("#### 현재 복용 중인 약")
        for i, m in enumerate(meds):
            col_info, col_del = st.columns([6, 1])
            with col_info:
                detail = f"<b>{m['name']}</b>"
                if m["dose"]:
                    detail += f" · {m['dose']}"
                if m["schedule"]:
                    detail += f" · 🕐 {m['schedule']}"
                if m["note"]:
                    detail += f"<br><span style='color:#6b7280;font-size:0.85rem;'>📝 {m['note']}</span>"
                st.markdown(f'<div class="med-card">{detail}</div>',
                            unsafe_allow_html=True)
            with col_del:
                if st.button("🗑️", key=f"del_med_{i}", help="삭제"):
                    st.session_state.medications.pop(i)
                    st.rerun()

        st.divider()
        if st.button("🔍 내 복용약 종합 검토받기", use_container_width=True):
            med_lines = "\n".join(
                f"- {m['name']} ({m['dose']}, {m['schedule']})" for m in meds)
            system_role = (
                "당신은 복약지도 전문 약사입니다. 사용자가 복용 중인 약 목록 전체를 "
                "검토하여 (1) 약물 간 상호작용, (2) 중복 성분, (3) 복용 시점 관련 주의, "
                "(4) 기저질환과의 상호작용 가능성을 종합적으로 정리해 주세요."
            )
            with st.spinner("복용약을 종합 검토하고 있습니다..."):
                answer = ask_gemini(
                    system_role,
                    f"제가 복용 중인 약은 다음과 같습니다:\n{med_lines}",
                    temperature=0.3,
                )
            st.markdown(f'<div class="info-card">{answer}</div>',
                        unsafe_allow_html=True)
    else:
        st.info("아직 등록된 약이 없습니다. 위에서 복용 중인 약을 추가해 보세요.")


# ---------------- 탭 4: 건강검진 분석 ----------------
with tab_records:
    st.subheader("🧾 건강검진 결과 분석 & 이력 학습")
    st.write("건강검진 결과지 이미지를 업로드하면 AI가 수치를 읽어 해석하고, "
             "**내 건강검진 이력으로 저장**합니다. 저장된 이력은 이후 증상 상담·약 "
             "상담·복약 검토에 자동으로 반영되어 더 맞춤화된 답변을 제공합니다.")
    st.caption("※ 모델을 별도로 훈련(파인튜닝)하는 것이 아니라, 이미지를 판독해 "
               "요약을 현재 세션에 저장하는 방식입니다. 업로드한 이미지는 서버에 "
               "영구 저장되지 않습니다.")

    uploaded = st.file_uploader(
        "건강검진 결과지 이미지 업로드",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        record_date = st.text_input("검진일/라벨 (선택)", placeholder="예: 2026년 국가건강검진")
    with col_r2:
        record_note = st.text_input("추가 메모 (선택)", placeholder="예: 공복 채혈, 회사 정기검진")

    if uploaded is not None:
        st.image(uploaded, caption="업로드한 결과지", use_container_width=True)

    if st.button("🔬 결과 분석하고 이력에 저장", type="primary",
                 use_container_width=True):
        if uploaded is None:
            st.warning("먼저 건강검진 결과지 이미지를 업로드해주세요.")
        else:
            image_bytes = uploaded.getvalue()
            mime = uploaded.type or "image/png"
            with st.spinner("AI가 검진 결과를 판독하고 있습니다..."):
                summary = analyze_health_image(image_bytes, mime, record_note)
            if summary.startswith("⚠️") or summary.startswith("❌"):
                st.error(summary)
            else:
                st.session_state.health_records.append({
                    "date": record_date.strip(),
                    "label": uploaded.name,
                    "note": record_note.strip(),
                    "summary": summary,
                    "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                })
                st.success("분석이 완료되어 건강검진 이력에 저장되었습니다! "
                           "이제 모든 상담에 자동 반영됩니다.")
                st.markdown(f'<div class="info-card">{summary}</div>',
                            unsafe_allow_html=True)

    # 저장된 이력 표시
    records = st.session_state.health_records
    if records:
        st.divider()
        st.markdown(f"#### 📚 저장된 건강검진 이력 ({len(records)}건)")
        for i, r in enumerate(records):
            title = r.get("date") or r.get("label") or f"검진 {i + 1}"
            with st.expander(f"🧾 {title}  ·  분석: {r.get('added_at', '')}"):
                st.markdown(r.get("summary", ""))
                if st.button("🗑️ 이 이력 삭제", key=f"del_rec_{i}"):
                    st.session_state.health_records.pop(i)
                    st.rerun()

        if len(records) >= 2:
            if st.button("📈 검진 이력 추이 종합 분석", use_container_width=True):
                joined = "\n\n".join(
                    f"[{(r.get('date') or r.get('label'))}]\n{r.get('summary', '')}"
                    for r in records)
                system_role = (
                    "당신은 건강검진 데이터를 추적 관리하는 주치의입니다. 여러 시점의 "
                    "검진 결과를 비교하여 (1) 수치의 변화 추이(개선/악화), (2) 지속적으로 "
                    "관리가 필요한 항목, (3) 생활습관 및 추가 검진 제안을 정리하세요."
                )
                with st.spinner("검진 이력 추이를 분석하고 있습니다..."):
                    trend = ask_gemini(
                        system_role,
                        f"제 건강검진 이력을 시간순으로 비교 분석해주세요:\n{joined}",
                        temperature=0.3,
                    )
                st.markdown(f'<div class="info-card">{trend}</div>',
                            unsafe_allow_html=True)
    else:
        st.info("아직 저장된 건강검진 이력이 없습니다. 결과지 이미지를 업로드해 보세요.")


# ---------------- 탭 5: 건강 대화 ----------------
with tab_chat:
    st.subheader("💬 건강 대화")
    st.write("건강, 영양, 생활습관, 약 등 무엇이든 편하게 물어보세요.")

    # 이전 대화 표시
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_msg := st.chat_input("궁금한 점을 입력하세요..."):
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        hits = check_emergency(user_msg)
        with st.chat_message("assistant"):
            if hits:
                st.markdown(
                    "🚨 **응급 상황이 의심됩니다.** 지체하지 말고 **119** 또는 "
                    "가까운 응급실로 연락하세요.")

            # 최근 대화 맥락 포함
            history_context = ""
            for m in st.session_state.chat_history[-6:-1]:
                role = "사용자" if m["role"] == "user" else "AI"
                history_context += f"{role}: {m['content']}\n"

            system_role = (
                "당신은 사용자의 든든한 주치의이자 약사 역할을 하는 AI 건강 도우미입니다. "
                "따뜻하고 이해하기 쉬운 말투로 대화하며, 건강·영양·약·생활습관 질문에 "
                "정확하고 균형 잡힌 정보를 제공합니다."
            )
            content = user_msg
            if history_context:
                content = f"[이전 대화]\n{history_context}\n[현재 질문]\n{user_msg}"

            with st.spinner("생각 중..."):
                answer = ask_gemini(system_role, content, temperature=0.6)
            st.markdown(answer)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer})

    if st.session_state.chat_history:
        if st.button("🗑️ 대화 기록 지우기"):
            st.session_state.chat_history = []
            st.rerun()


# ---------------------------------------------------------------------------
# 하단 안내
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    '<div class="emergency-box">🚑 <b>응급 시</b> — 119(구급/화재), '
    '129(보건복지상담), 1393(자살예방상담), 1339(감염병/질병관리) 로 연락하세요.</div>',
    unsafe_allow_html=True,
)
st.caption(f"나의 주치의 · 약사 | AI 기반 건강 도우미 | {DISCLAIMER}")
