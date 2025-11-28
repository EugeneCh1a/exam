#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step1 数据处理与特征工程（CSV→清洗→分词→划分→导出）
核心流程：
1. 加载原始CSV数据，校验关键字段（text/intent/sentiment等）
2. 文本标准化：清理异常字符、合并空白、过滤无效内容
3. 标签泄露防护：移除直给意图词（如“查询”“投诉”），避免模型投机取巧
4. 分词与特征提取：优先Jieba分词，兼容正则分片；过滤停用词保留核心特征
5. 数据集划分：支持按会话分组（conv_id）的70/20/10划分，保证会话完整性
6. 类别均衡：对情感标签下采样，解决类别不平衡问题
7. 结果导出：生成train/val/test JSONL文件，附带数据分布统计
"""
import os
import json
import re
import random
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd

# Jieba分词兼容配置（优先使用，失败则降级为正则分片）
try:
    import jieba  # type: ignore
    USE_JIEBA = True
except Exception:
    USE_JIEBA = False

# ======================== 配置参数 ========================
# 停用词集合：保留情感强度词（很/挺/比较），过滤无意义功能词
STOPWORDS = {
    "的", "了", "和", "是", "我", "你", "他", "她", "它", "在", "有",
    "这", "那", "就", "都", "并", "与", "及", "也", "很", "挺", "比较",
}

# 路径配置
ALGO_IMPL_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # 算法根目录
DATASET_DIR = os.path.join(ALGO_IMPL_DIR, 'datasets')                         # 原始数据集目录
OUT_DIR = os.path.join(ALGO_IMPL_DIR, 'step1', 'results')                     # 处理结果输出目录

# 显式意图提示词：需清除以避免标签泄露（模型应学习语义而非直给词）
INTENT_WORDS = [
    '查询', '查一下', '查询一下', '请查询', '查询套餐', '查询账单', '查询明细',
    '投诉', '我要投诉', '马上投诉', '强烈投诉', '投诉处理太慢', '给个说法',
    '办理', '办理业务', '帮我办理', '开通', '申请', '变更', '续费', '退订', '取消', '升级', '降级', '提速', '降速', '停机', '复机', '安排', '生效',
    '转人工', '请转人工', '人工客服', '工单', '单号'
]

# ======================== 文本预处理工具函数 ========================
def _normalize_text(s: str) -> str:
    """
    文本标准化：清理异常字符、合并空白、过滤无效内容
    Args:
        s: 原始字符串（可能含NaN/特殊字符/多余空格）
    Returns:
        标准化文本：仅保留中英文字符、数字、常用中文标点，合并连续空白
    """
    if pd.isna(s):  # 处理空值
        return ''
    t = str(s).strip()  # 首尾去空格
    # 保留有效字符：中文/英文/数字/常用中文标点
    t = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9，、。！？；：”“‘’（）《》【】—…\s]", "", t)
    t = re.sub(r"\s+", " ", t)  # 合并连续空白为单个空格
    return t

def _clean_intent_words(t: str) -> str:
    """
    清除直给意图词：防止标签泄露，让模型学习真实语义而非关键词匹配
    Args:
        t: 标准化后的文本
    Returns:
        移除意图词并合并空白后的纯净文本
    """
    for w in INTENT_WORDS:
        t = t.replace(w, '')  # 逐个移除意图词
    return re.sub(r"\s+", " ", t).strip()  # 清理替换后产生的多余空白

def _segment(text: str) -> List[str]:
    """
    文本分词：优先Jieba精确分词，失败则降级为正则分片
    Args:
        text: 清洗后的纯净文本
    Returns:
        分词结果列表（过滤空字符串）
    """
    if USE_JIEBA:
        # Jieba精确分词，过滤空词元
        return [tok for tok in jieba.lcut(text) if tok.strip()]
    # 正则分片降级方案：按标点/空格分割，提取中英数字词元
    parts = re.split(r"[\s，、。！？；：,.!?]+", text)
    tokens: List[str] = []
    for p in parts:
        # 提取连续中文/英文/数字作为词元
        tokens.extend(re.findall(r"[\u4e00-\u9fa5]+|[A-Za-z0-9]+", p))
    return [tok for tok in tokens if tok]  # 过滤空词元

def _remove_stopwords(tokens: List[str]) -> List[str]:
    """
    停用词过滤：保留核心语义词与情感强度词，提升特征质量
    Args:
        tokens: 分词后的词元列表
    Returns:
        过滤停用词后的词元列表（保留“很/挺/比较”等情感词）
    """
    return [t for t in tokens if t not in STOPWORDS]

# ======================== 数据加载与预处理 ========================
def load_raw() -> pd.DataFrame:
    """
    加载原始CSV数据并完成全量预处理
    步骤：校验字段→文本标准化→清理意图词→去重→分词→去停用词
    Returns:
        预处理后的DataFrame：包含text（清洗文本）、tokens（特征词元）字段
    Raises:
        FileNotFoundError: 原始数据文件不存在
        KeyError: 数据缺少text关键字段
    """
    path = os.path.join(DATASET_DIR, 'train_data.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'原始数据文件不存在: {path}')
    df = pd.read_csv(path)
    
    # 校验关键字段
    if 'text' not in df.columns:
        raise KeyError('数据集必须包含text列（用户文本内容）')
    
    # 文本预处理流水线
    df['text'] = df['text'].astype(str).apply(_normalize_text)   # 标准化
    df['text'] = df['text'].apply(_clean_intent_words)           # 清除意图词
    df = df.drop_duplicates(subset=['text'])                    # 去重（避免重复样本）
    df['tokens'] = df['text'].apply(_segment).apply(_remove_stopwords)  # 分词+去停用词
    
    return df

# ======================== 数据集划分 ========================
def split_train_val_test(df: pd.DataFrame, ratios=(0.7, 0.2, 0.1), seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    数据集划分：支持按会话分组（conv_id）划分，保证同一会话样本不跨集
    Args:
        df: 预处理后的完整数据集
        ratios: 训练/验证/测试集比例（需和为1.0）
        seed: 随机种子（保证划分结果可复现）
    Returns:
        train_df, val_df, test_df：划分后的三个数据集副本
    Raises:
        ValueError: 比例和不为1.0
    """
    train_ratio, val_ratio, test_ratio = ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f'划分比例和必须为1.0（当前：{train_ratio+val_ratio+test_ratio}）')
    
    # 检查是否有会话ID（conv_id）：有则按会话分组划分，无则随机划分
    groups = df['conv_id'].astype(str).unique().tolist() if 'conv_id' in df.columns else None
    
    if not groups:
 # TODO 代码补全1，无会话分组：直接随机划分

        return train_df.copy(), val_df.copy(), test_df.copy()
    
# TODO 代码补全2，有会话分组：按会话划分

    
    # 分配会话到不同集合
    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train:n_train+n_val])
    test_groups = set(groups[n_train+n_val:])
    
    # 按会话筛选样本
    train_df = df[df['conv_id'].astype(str).isin(train_groups)].copy()
    val_df = df[df['conv_id'].astype(str).isin(val_groups)].copy()
    test_df = df[df['conv_id'].astype(str).isin(test_groups)].copy()
    
    return train_df, val_df, test_df

# ======================== 类别均衡（下采样） ========================
def balance_by_label(df: pd.DataFrame, label_col: str = 'sentiment', seed: int = 42) -> pd.DataFrame:
    """
    类别均衡：对指定标签列进行下采样，将各类别样本数降至最小类数量
    目的：解决类别不平衡问题，避免模型偏向多数类
    Args:
        df: 待均衡的数据集
        label_col: 需均衡的标签列名（默认sentiment情感标签）
        seed: 随机种子（保证采样结果可复现）
    Returns:
        下采样均衡后的数据集（打乱行顺序）
    """
    if label_col not in df.columns:
        return df.copy()  # 无标签列则原样返回
    
    # 按标签分组，计算最小类样本数
    dfg = df.groupby(label_col)
    min_cnt = int(dfg.size().min())  # 最小类样本数
    
    # 对每个类别下采样至最小类数量
    parts = []
    for _, grp in dfg:
        parts.append(grp.sample(n=min_cnt, random_state=seed, replace=False))
    
    # 合并并打乱顺序
    balanced_df = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced_df

# ======================== 结果导出 ========================
def export_jsonl(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
    """
    导出JSONL格式数据集+数据统计概览
    Args:
        train_df/val_df/test_df：划分后的三个数据集
    Returns:
        数据统计字典：包含样本数、标签分布、输出路径等信息
    """
    os.makedirs(OUT_DIR, exist_ok=True)  # 创建输出目录
    
    def _to_jsonl(d: pd.DataFrame, path: str):
        """辅助函数：将DataFrame写入JSONL文件"""
        with open(path, 'w', encoding='utf-8') as f:
            for _, r in d.iterrows():
                # 构造统一格式的样本（缺失字段填默认值-1）
                item = {
                    'conv_id': str(r.get('conv_id', '')),
                    'user_id': str(r.get('user_id', '')),
                    'text': str(r.get('text', '')),
                    'tokens': r.get('tokens', []),
                    'intent': int(r.get('intent', -1)) if pd.notna(r.get('intent', -1)) else -1,
                    'sentiment': int(r.get('sentiment', -1)) if pd.notna(r.get('sentiment', -1)) else -1,
                    'escalate': int(r.get('escalate', -1)) if pd.notna(r.get('escalate', -1)) else -1,
                }
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # 导出三个数据集
    train_path = os.path.join(OUT_DIR, 'promptclue_train.jsonl')
    val_path = os.path.join(OUT_DIR, 'promptclue_val.jsonl')
    test_path = os.path.join(OUT_DIR, 'promptclue_test.jsonl')
    _to_jsonl(train_df, train_path)
    _to_jsonl(val_df, val_path)
    _to_jsonl(test_df, test_path)
    
    def _dist(d: pd.DataFrame, col: str) -> Dict[str, int]:
        """辅助函数：计算标签列的分布统计"""
        if col not in d.columns:
            return {}
        s = d[col].dropna().astype(int)
        return s.value_counts().to_dict()
    
    # 生成数据统计概览
    summary = {
        'train_size': int(len(train_df)),
        'val_size': int(len(val_df)),
        'test_size': int(len(test_df)),
        'train_sentiment_dist': _dist(train_df, 'sentiment'),  # 情感标签分布
        'val_sentiment_dist': _dist(val_df, 'sentiment'),
        'test_sentiment_dist': _dist(test_df, 'sentiment'),
        'train_intent_dist': _dist(train_df, 'intent'),        # 意图标签分布
        'val_intent_dist': _dist(val_df, 'intent'),
        'test_intent_dist': _dist(test_df, 'intent'),
        'out_dir': OUT_DIR,
        'split_ratio': {'train': 0.7, 'val': 0.2, 'test': 0.1},
    }
    
    # 保存统计概览
    with open(os.path.join(OUT_DIR, 'dataset_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    return summary

# ======================== 主流程 ========================
def main():
    """
    Step1数据处理主流程：
    1. 加载原始数据并完成预处理（清洗/分词/去停用词）
    2. 筛选有效标签样本（去除intent/sentiment空值）
    3. 按70/20/10划分数据集（支持会话分组）
    4. 对情感标签下采样均衡
    5. 导出JSONL数据集+统计概览
    """
    print('=== Step1: 数据集预处理与划分（70/20/10） ===')
    
    # 加载并预处理原始数据
    df = load_raw()
    
    # 筛选有效样本（intent和sentiment标签非空）
    df = df[(df['sentiment'].notna()) & (df['intent'].notna())].copy()
    
    # 划分训练/验证/测试集
    train_df, val_df, test_df = split_train_val_test(df, ratios=(0.7, 0.2, 0.1), seed=42)
    
    # 情感标签下采样均衡
    train_df = balance_by_label(train_df, 'sentiment', seed=42)
    val_df = balance_by_label(val_df, 'sentiment', seed=42)
    
    # 导出结果并生成统计
    summary = export_jsonl(train_df, val_df, test_df)
    
    # 打印关键信息
    print(f"- 训练集: {summary['train_size']} 条 | 验证集: {summary['val_size']} 条 | 测试集: {summary['test_size']} 条")
    print(f"- 输出目录: {summary['out_dir']}")
    print('✓ Step1数据处理完成！')

if __name__ == '__main__':
    main()