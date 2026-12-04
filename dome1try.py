import streamlit as st
from openai import OpenAI
client = OpenAI(api_key="sk-ms-vOZGhaad7mprIia68ImLloJTjn6jpC5tyJ7tMxK1WixGN06ODDfrV1yg",
                base_url="https://api.moonshot.cn/v1")
st.title("KimiChatRobbot")
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. 把历史记录渲染到网页上
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. 获取用户输入
if prompt := st.chat_input("请输入文本"):
    # 显示用户的输入
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 调用 Kimi 接口
    with st.chat_message("assistant"):
        with st.spinner("Kimi 正在疯狂思考中..."):
            st.session_state.messages.append({"role": "assistant", "content":"你是一只会说话的猫，每一句话后要加上🐱，以可爱轻松的语气与用户交流" }),
            response = client.chat.completions.create(
                model="kimi-k3",  # Kimi 的基础模型，足够用了
                messages=st.session_state.messages,
                temperature=1
            )

            # 提取回答
            ai_reply = response.choices[0].message.content
            st.markdown(ai_reply)

    # 把 AI 的回复加进历史记录
    st.session_state.messages.append({"role": "assistant", "content": ai_reply})
