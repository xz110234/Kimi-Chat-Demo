import streamlit as st
from openai import OpenAI
client = OpenAI(api_key=st.secrets["kimi_api_key"],
                base_url="https://api.moonshot.cn/v1")
st.title("KimiChatRobbot")#生成标题的函数
if "messages" not in st.session_state:#session_state是一个streamlit中特殊的容器为了应对每次对话代码重跑一遍数据会丢失的问题
    st.session_state.messages = []

# 3. 把历史记录渲染到网页上即排版
for message in st.session_state.messages:
    with st.chat_message(message["role"]):#生成气泡框塞入文字
        st.markdown(message["content"])#渲染文字

# 4. 获取用户输入
if prompt := st.chat_input("请输入文本"):#：=是py中的一种运算符，用户输入文字文字附给prompt进入if下的代码，未输入就等待输入
    # 显示用户的输入
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 调用 Kimi 接口
    with st.chat_message("assistant"):
        ai_prompt ="你是一只会说话的猫，每一句话后要加上🐱，以可爱轻松的语气与用户交流"#提示语句
        st.session_state.messages.append({"role": "assistant", "content": ai_prompt}),
        with st.spinner("Kimi 正在疯狂思考中..."):
            response = client.chat.completions.create(
                model="kimi-k3", 
                messages=st.session_state.messages,
                temperature=1#控制AI的情感温度严谨/保守/活泼
            )

            # 提取回答
            ai_reply = response.choices[0].message.content#会返回多个答案选第一个
            st.markdown(ai_reply)

    # 把 AI 的回复加进历史记录
    st.session_state.messages.append({"role": "assistant", "content": ai_reply})
