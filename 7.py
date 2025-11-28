#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit客服助手可视化界面
核心功能：
1. 聊天页面：基于ChatAssistantAPI的单轮对话，仿流式回复+结构化分析展示
2. 批量预测页面：支持CSV/JSONL文件导入、行范围筛选、批量预测与结果导出
3. 图表分析页面：基于预测结果的意图/情感/升级概率可视化分析
技术特点：
- 惰性加载模型（避免首页卡死）
- 会话状态管理（会话ID、消息历史）
- 仿流式回复展示（逐段输出）
- 多格式文件导入导出（CSV/JSONL）
- 交互式数据筛选与可视化
"""
import os
import sys
import time
import random
import string
import streamlit as st  # Web界面开发框架
import json
import io  # 内存文件操作（用于导出）
import pandas as pd  # 数据处理
import plotly.express as px  # 交互式可视化

# ==================== 项目路径配置 ====================
# 获取项目根目录（当前脚本的三级父目录）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 注入根目录到sys.path，支持跨模块导入（如step6的API）
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 导入核心API模块
from step6.code.api_chat import ChatAssistantAPI       # 聊天API（Qwen+结构化分析）
from step6.code.api_complaint import ComplaintPredictAPI  # 批量预测API

# ==================== 页面全局配置 ====================
st.set_page_config(page_title="🧠 本地 AI Chatbot", page_icon="🤖", layout="centered")

# ==================== 侧边栏配置 ====================
with st.sidebar:
    st.title('🧠 本地 AI Chatbot')  # 侧边栏标题
    st.subheader('对话参数')         # 对话参数子标题
    # 流式回复速度滑块（控制每段内容的间隔时间）
    stream_speed = st.slider('回复流式速度(秒/片)', min_value=0.02, max_value=0.5, value=0.08, step=0.02)
    # 是否显示结构化建议标题的复选框
    show_titles = st.checkbox('结构化建议标题(投诉/技术/办理/查询)', value=False)
    # 说明文本（提示API能力）
    st.caption('已接入 ChatAssistantAPI：Qwen 单轮客服话术 + 本轮结构化分析。')

# 侧边栏导航：切换功能页面（聊天/批量预测/图表分析）
nav = st.sidebar.radio('功能页面', ['聊天', '批量预测', '图表分析'], index=0)

# ==================== 默认批量数据加载（首次启动） ====================
DEFAULT_PATH = os.path.join(PROJECT_ROOT, 'step7', 'results', 'batch_predictions_streamlit.csv')
if 'default_df' not in st.session_state:  # 检查状态是否存在，避免重复加载
    try:
        st.session_state['default_df'] = pd.read_csv(DEFAULT_PATH)  # 加载默认CSV数据
    except Exception:
        st.session_state['default_df'] = None  # 加载失败则设为None

# ==================== 模型惰性加载（缓存资源） ====================
# 使用st.cache_resource缓存模型实例，避免重复初始化
@st.cache_resource(show_spinner=False)
def get_chat_api():
    """获取ChatAssistantAPI实例（缓存）"""
    return ChatAssistantAPI()

@st.cache_resource(show_spinner=False)
def get_complaint_api():
    """获取ComplaintPredictAPI实例（缓存）"""
    return ComplaintPredictAPI()

# ==================== 会话状态初始化 ====================
# 会话ID（随机生成，确保唯一）
if "session_id" not in st.session_state:
    st.session_state["session_id"] = "CHAT-" + ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
# 消息历史（初始包含助手欢迎语）
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "你好，我是本地客服助手，有什么可以帮我？"}]
# 聊天API实例（惰性加载）
if "api" not in st.session_state:
    st.session_state["api"] = None
# 批量预测API实例（惰性加载）
if "complaint_api" not in st.session_state:
    st.session_state["complaint_api"] = None

# ==================== 侧边栏会话工具 ====================
with st.sidebar:
    st.subheader('会话工具')  # 会话工具子标题
    # 会话ID输入框（显示当前会话ID）
    sid = st.text_input('会话ID', value=st.session_state["session_id"])
    # 新建会话/清空历史按钮布局
    colA, colB = st.columns(2)
    with colA:
        if st.button('新建会话ID'):
            # 生成新的随机会话ID
            st.session_state["session_id"] = "CHAT-" + ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
            st.success(f"已新建会话：{st.session_state['session_id']}")  # 提示成功
    with colB:
        def clear_chat_history():
            """清空聊天历史（重置为初始欢迎语）"""
            st.session_state["messages"] = [{"role": "assistant", "content": "你好，我是本地客服助手，有什么可以帮我？"}]
        st.button('清空对话历史', on_click=clear_chat_history)  # 绑定清空函数

# ==================== 聊天页面逻辑 ====================
if nav == '聊天':
    st.title("🤖 本地 AI 聊天助手")  # 页面标题
    st.caption("接入 ChatAssistantAPI：仅单轮回复，不模拟用户对话，不生成总结/问答列表/Markdown。")  # 功能说明

    # 展示历史消息
    for message in st.session_state["messages"]:
        # 按角色显示消息（用户/助手，带头像）
        with st.chat_message(message["role"], avatar=("🧑" if message["role"]=="user" else "🤖")):
            st.write(message["content"]) 

    # 生成本地模型回复（调用ChatAssistantAPI）
    def generate_local_response(prompt_input: str):
        """调用ChatAssistantAPI获取回复与结构化分析
        Args:
            prompt_input: 用户输入文本
        Returns:
            助手回复文本、结构化分析结果
        """
        # 惰性加载聊天模型（首次使用时加载）
        if st.session_state["api"] is None:
            with st.spinner("正在加载聊天模型…（首次加载需数十秒）"):
                st.session_state["api"] = get_chat_api()
        api: ChatAssistantAPI = st.session_state["api"]
        # 调用API获取结果
        res = api.chat(st.session_state["session_id"], text=prompt_input)
        reply = res.get("assistant_reply", "抱歉，我暂时无法回答这个问题。")  # 助手回复
        analysis = res.get("analysis", {})  # 结构化分析结果
        # 可选添加建议标题
        if show_titles and isinstance(reply, str) and reply.strip():
            if not reply.strip().startswith('建议与处理意见'):
                reply = "建议与处理意见\n" + reply
        return reply, analysis

    # 用户输入框
    prompt = st.chat_input(placeholder='请输入你的问题或描述…')
    if prompt:
        # 添加用户消息到历史
        st.session_state["messages"].append({"role": "user", "content": prompt})
        # 显示用户消息
        with st.chat_message("user", avatar="🧑"):
            st.write(prompt)

    # 生成助手回复（仿流式展示）
    if st.session_state["messages"][-1]["role"] != "assistant":  # 最后一条不是助手消息时生成
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):  # 加载中提示
                full_response, analysis = generate_local_response(prompt)
                placeholder = st.empty()  # 动态更新的占位符
                acc = ''  # 累积回复内容
                # 按换行分割回复内容（逐段展示）
                chunks = [s for s in full_response.split('\n') if s.strip()] if isinstance(full_response, str) else [str(full_response)]
                for chunk in chunks:
                    acc += (chunk + "\n")
                    placeholder.markdown(acc)  # 更新占位符内容
                    time.sleep(stream_speed)  # 控制流式速度
                placeholder.markdown(acc)  # 最终展示完整回复
            
            # 展示结构化预测结果（美观布局）
            st.subheader("本轮预测结果")
            # 提取分析结果
            intent_name = analysis.get('intent', {}).get('name', '未知')
            sentiment_name = analysis.get('sentiment', {}).get('name', '未知')
            esc_prob = analysis.get('escalation', {}).get('probability', None)
            percent = f"{round(esc_prob * 100, 1)}%" if isinstance(esc_prob, (int, float)) else "--"
            # 判断升级风险等级
            risk_level = (
                '高' if isinstance(esc_prob, (int, float)) and esc_prob >= 0.7
                else '中' if isinstance(esc_prob, (int, float)) and esc_prob >= 0.5
                else '低' if isinstance(esc_prob, (int, float)) else '未知'
            )
            # 三列布局展示指标
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(label="意图", value=intent_name)  # 意图指标
            with c2:
                st.metric(label="情感", value=sentiment_name)  # 情感指标
            with c3:
                st.metric(label="升级概率", value=percent)  # 升级概率指标
            # 升级风险提示（不同等级不同颜色）
            if isinstance(esc_prob, (int, float)):
                if esc_prob >= 0.7:
                    st.error(f"升级风险：{risk_level}（{percent}）")  # 高风险（红色）
                elif esc_prob >= 0.5:
                    st.warning(f"升级风险：{risk_level}（{percent}）")  # 中风险（黄色）
                else:
                    st.info(f"升级风险：{risk_level}（{percent}）")  # 低风险（蓝色）
            else:
                st.info("升级风险：未知")  # 未知风险
        
        # 添加助手回复到历史
        st.session_state["messages"].append({"role": "assistant", "content": full_response})

    # 页面提示
    st.caption("提示：已在消息下方显示本轮结构化分析。")

# ==================== 批量预测页面逻辑 ====================
elif nav == '批量预测':
    st.title('📦 批量数据预测')  # 页面标题
    st.caption('支持默认数据与文件上传；可选择起止行进行预测，并显示进度。')  # 功能说明

    # 展示默认数据预览
    default_df = st.session_state.get('default_df')
    if default_df is not None and not default_df.empty:
        st.subheader('默认数据预览')
        st.dataframe(default_df.head(20), use_container_width=True)  # 显示前20行
        total_rows = len(default_df)
        st.caption(f'默认数据行数：{total_rows}')  # 总行数提示
    else:
        st.info('默认数据未加载或为空。')  # 数据加载失败提示

    # 文件上传组件（支持CSV/JSONL）
    uploaded = st.file_uploader('上传文件 (.csv 或 .jsonl)', type=['csv','jsonl'], accept_multiple_files=False)

    # 数据源选择（默认数据/上传文件）
    source = st.radio('选择数据源', ['默认数据', '上传文件'], index=0)

    # 行范围选择（支持部分数据预测）
    start = st.number_input('起始行(>=1)', min_value=1, value=1)
    end = st.number_input('结束行(<=总行数)', min_value=start, value=(len(default_df) if default_df is not None else start))

    # 文本字段名输入（指定要分析的文本列）
    text_field = st.text_input('文本字段名', value='text')

    # 操作按钮布局
    col1, col2 = st.columns(2)
    with col1:
        run_btn = st.button('开始预测')  # 开始预测按钮
    with col2:
        clear_btn = st.button('清空结果')  # 清空结果按钮
    if clear_btn:
        # 清空批量预测结果状态
        st.session_state.pop('batch_rows', None)
        st.session_state.pop('batch_df', None)
        st.success('已清空批量预测结果')  # 清空成功提示

    # 加载上传文件数据
    def load_records_from_upload(file):
        """解析上传的CSV/JSONL文件为记录列表
        Args:
            file: 上传的文件对象
        Returns:
            字典格式的记录列表
        """
        name = file.name.lower()
        if name.endswith('.csv'):
            import csv as _csv
            s = io.StringIO(file.getvalue().decode('utf-8'))  # 内存文件读取
            reader = _csv.DictReader(s)
            return [row for row in reader]
        elif name.endswith('.jsonl'):
            records = []
            for line in file.getvalue().decode('utf-8').splitlines():
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))  # 逐行解析JSON
            return records
        return []

    # 开始预测逻辑
    if run_btn:
        # 选择数据源并加载数据
        if source == '默认数据':
            df_src = default_df
            if df_src is None or df_src.empty:
                st.error('默认数据不可用，请改用上传文件。')  # 数据不可用提示
            else:
                # 截取指定行范围的数据
                s_idx = max(0, int(start) - 1)  # 转换为0索引
                e_idx = min(len(df_src), int(end))
                df_part = df_src.iloc[s_idx:e_idx]
                records = df_part.to_dict(orient='records')  # 转换为字典列表
        else:
            if uploaded is None:
                st.error('请上传 .csv 或 .jsonl 文件')  # 未上传文件提示
            else:
                records = load_records_from_upload(uploaded)
                if not records:
                    st.error('文件内容为空或格式不正确')  # 文件格式错误提示
                # 截取指定行范围的数据
                s_idx = max(0, int(start) - 1)
                e_idx = min(len(records), int(end))
                records = records[s_idx:e_idx]
        
        # 执行预测
        if 'records' in locals() and records:
            # 惰性加载批量预测模型
            if st.session_state["complaint_api"] is None:
                with st.spinner("正在加载批量预测模型…（首次加载需数十秒）"):
                    st.session_state["complaint_api"] = get_complaint_api()
            complaint_api: ComplaintPredictAPI = st.session_state["complaint_api"]

            # 进度条初始化
            progress = st.progress(0, text='预测进度')
            rows_out = []
            total = len(records)
            # 逐行预测（带进度更新）
            for i, row in enumerate(records, start=1):
                try:
                    txt = str(row.get(text_field, ''))
                    analysis = complaint_api._predict_single(txt)  # 单条预测
                    solution = complaint_api._generate_solution(analysis)  # 生成解决方案
                    rows_out.append(complaint_api._flatten_record(row, analysis, solution))  # 扁平化记录
                except Exception as e:
                    # 预测失败时记录错误
                    row_copy = dict(row)
                    row_copy['predict_error'] = str(e)
                    rows_out.append(row_copy)
                # 更新进度条
                progress.progress(min(i/total, 1.0), text=f'预测进度：{i}/{total}')
            
            # 保存预测结果到状态
            st.session_state['batch_rows'] = rows_out
            st.session_state['batch_df'] = pd.DataFrame(rows_out)
            st.success(f'预测完成：{len(rows_out)} 条')  # 预测完成提示
        else:
            st.info('无可预测数据。')  # 无数据提示

    # 展示预测结果与导出
    df = st.session_state.get('batch_df')
    if df is not None and not df.empty:
        st.subheader('预测结果')
        st.dataframe(df, use_container_width=True)  # 展示结果表格
        
        # 导出CSV
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)  # 写入内存CSV
        st.download_button(
            label='下载结果 CSV',
            data=csv_buf.getvalue(),
            file_name='batch_predictions_with_solution.csv',
            mime='text/csv',
        )
        
        # 导出JSONL
        jsonl_buf = io.StringIO()
        for _, r in df.iterrows():
            jsonl_buf.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')  # 逐行写入JSON
        st.download_button(
            label='下载结果 JSONL',
            data=jsonl_buf.getvalue(),
            file_name='batch_predictions_with_solution.jsonl',
            mime='application/json',
        )

# ==================== 图表分析页面逻辑 ====================
elif nav == '图表分析':
    st.title('📊 图表分析')  # 页面标题
    st.caption('支持意图/情感/升级概率筛选；基于预测结果展示图表。')  # 功能说明

    df = st.session_state.get('batch_df')
    if df is None or df.empty:
        st.info('暂无数据。请先在“批量预测”页运行预测或使用默认数据。')  # 无数据提示
    else:
        # 获取唯一意图/情感列表（用于筛选）
        intents = sorted(df.get('intent_name', pd.Series([])).dropna().unique().tolist())
        sentiments = sorted(df.get('sentiment_name', pd.Series([])).dropna().unique().tolist())
        
        # 筛选条件布局（三列）
        cA, cB, cC = st.columns(3)
        with cA:
            sel_intents = st.multiselect('筛选意图', intents, default=intents)  # 意图筛选
        with cB:
            sel_sents = st.multiselect('筛选情感', sentiments, default=sentiments)  # 情感筛选
        with cC:
            thr = st.slider('升级概率下限', 0.0, 1.0, 0.0, 0.01)  # 升级概率筛选
        
        # 应用筛选条件
        fdf = df.copy()
        if sel_intents:
            fdf = fdf[fdf['intent_name'].isin(sel_intents)]
        if sel_sents:
            fdf = fdf[fdf['sentiment_name'].isin(sel_sents)]
        if 'escalation_prob' in fdf.columns:
            fdf = fdf[fdf['escalation_prob'].astype(float) >= thr]
        
        st.caption(f'筛选后样本数：{len(fdf)}')  # 筛选后样本数提示
        
        if not fdf.empty:
            # 情感分布（南丁格尔图）
            sent_counts = fdf.groupby('sentiment_name').size().reset_index(name='count')
            fig_polar = px.bar_polar(sent_counts, r='count', theta='sentiment_name', color='sentiment_name',
                                     template='plotly', title='情感分布（南丁格尔图）')
            st.plotly_chart(fig_polar, use_container_width=True)
            
            # 意图分布（饼图）
            intent_counts = fdf.groupby('intent_name').size().reset_index(name='count')
            fig_pie = px.pie(intent_counts, values='count', names='intent_name', hole=0.0,
                              title='意图分布（玫瑰饼图）')
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # 升级概率分布（直方图）
            if 'escalation_prob' in fdf.columns:
                fig_hist = px.histogram(fdf, x='escalation_prob', nbins=20, title='升级概率分布（柱状图）')
                st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info('筛选条件下无数据')  # 筛选后无数据提示