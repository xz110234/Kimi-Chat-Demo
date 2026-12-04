import streamlit as st
import pandas as pd
import random
from openai import OpenAI

# 1. 设置网页标题
st.title("📚 AI 智能英语单词背诵助手")
st.caption("基于 Streamlit 和 Kimi 大模型开发的教学互动系统")

# 2. 初始化 Kimi 客户端
client = OpenAI(
    api_key=st.secrets["kimi_api_key"], 
    base_url="https://api.moonshot.cn/v1"
)

# 3. 读取单词表（每次刷新页面会重新读取）
try:
    df = pd.read_csv("words.csv",quoting=3)
except FileNotFoundError:
    st.error("找不到 words.csv 文件，请检查是否已上传到 GitHub！")
    st.stop()

# 4. 用 session_state 记住当前测试的单词，防止一按按钮就变
if "current_word" not in st.session_state:
    st.session_state.current_word = df.sample(1).iloc[0] # 随机抽一个

word_info = st.session_state.current_word

# ================= 模块一：单词测试区 =================
st.subheader("📝 今日单词测验")
st.info(f"请说出下面单词的中文意思： **{word_info['English']}**")

# 用户输入答案
user_answer = st.text_input("你的答案：", key="answer_input")

col1, col2 = st.columns(2)
with col1:
    if st.button("提交答案", use_container_width=True):
        if word_info['Chinese'] in user_answer:
            st.success(f"🎉 回答正确！{word_info['English']} 的意思就是 {word_info['Chinese']}。太棒了！")
            st.balloons() # 撒花特效
        else:
            st.error(f"❌ 回答错误。正确答案是：{word_info['Chinese']}")

with col2:
    if st.button("换一个单词", use_container_width=True):
        st.session_state.current_word = df.sample(1).iloc[0]
        st.rerun() # 刷新页面，换下一个词

st.divider() # 分割线，把测试区和聊天区分开

# ================= 模块二：AI 老师互动区 =================
st.subheader("👩‍🏫 遇到不懂的？随时问 AI 老师")

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 渲染历史记录
for message in st.session_state.messages:
    if message["role"] == "system":
        continue
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 聊天输入框
if prompt := st.chat_input("例如：Apple 怎么造句？"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("老师正在思考..."):
            # 设定英语老师人设
            system_message = {"role": "system", "content": "你是一个耐心的英语老师。如果学生问你单词，请解释意思、词性并造句；如果学生发句子，请帮他分析语法。语气要鼓励学生。"}
            messages_to_send = [system_message] + st.session_state.messages
            
            response = client.chat.completions.create(
                model="kimi-k3",
                messages=messages_to_send,
                temperature=0.7
            )
            
            ai_reply = response.choices[0].message.content
            st.markdown(ai_reply)
            st.session_state.messages.append({"role": "assistant", "content": ai_reply})
