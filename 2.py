#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step2 意图识别（四分类）— 本地权重 + 两阶段训练
核心流程：
1. 加载 Step1 数据（train/val），必要时回退到 CSV
2. 加载 `models/` 基座权重，构建 DeBERTaV2 分类模型
3. 阶段1：仅训练分类头（主干冻结），早停监控
4. 阶段2：渐进解冻最后 N 层继续训练
5. 评估与导出：最佳权重、分类报告与指标
"""
import os
import json
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader, WeightedRandomSampler
from torch.optim.swa_utils import AveragedModel
from transformers import AutoConfig, AutoTokenizer, DebertaV2Tokenizer, BertTokenizer, DebertaV2ForSequenceClassification
from tqdm import tqdm

# ======================== 全局配置参数 ========================
# 训练超参
WARMUP_EPOCHS =                # 预热轮次（未实际使用，预留）
LAMBDA_SUPCON =            # 监督对比损失权重
LAMBDA_INTENSITY =         # 情感强度辅助任务损失权重
LAMBDA_RDROP =              # R-Drop KL散度损失权重
LAMBDA_FOCAL =             # Focal Loss权重（缓解类别不平衡）
FOCAL_GAMMA =                # Focal Loss聚焦参数
TARGET_F1 = 0.80                # 目标宏F1值

# 数据与模型配置
LABEL_SMOOTHING =          # 标签平滑系数（防止过拟合）
EPOCHS_PHASE1 =                # 阶段1（仅分类头）训练轮次
EPOCHS_PHASE2 =                # 阶段2（解冻层）训练轮次
UNFREEZE_LAST_N =              # 阶段2解冻最后N层
MAX_LEN =                    # 文本最大长度
SEED =                        # 随机种子（保证复现）
BATCH_TRAIN =                 # 训练批次大小
BATCH_EVAL =                  # 评估批次大小
PATIENCE =                     # 早停耐心值
LR_PHASE1 =                 # 阶段1学习率
LR_PHASE2 =                 # 阶段2学习率
WD =                        # 权重衰减（防止过拟合）
ENABLE_AUGMENT = True           # 是否启用文本增强
AUGMENT_PROB =              # 每条样本增强概率
INTENSITY_SAMPLE_BOOST =     # 情感强度样本加权系数
EVAL_TTA =                     # 评估时测试时增强次数
SWA_START =                    # SWA（滑动平均）启动轮次

# 情感标签映射
SENTIMENT_NAMES = {0: '负面', 1: '中性', 2: '正面'}

# 简易情绪词典（用于弱标签生成与文本增强）
POS_WORDS = ['满意','很好','极好','点赞','顺畅','稳定','提升','优化','赞']          # 正面情感词
NEG_WORDS = ['不满','很差','投诉','抱怨','生气','崩溃','卡顿','掉线','失败','异常','无法','问题','错误']  # 负面情感词
NEG_TECH = ['卡顿','掉线','失败','异常','无法','崩溃']                              # 技术相关负面词
NEGATE_WORDS = ['不','没','无','未','别','无法']                                  # 否定词
INTENSIFY = ['非常','极其','特别','太','略微','有点','很']                         # 程度副词
POS_SYNONYMS = {  # 正面词同义词（用于增强）
    '满意': ['称心', '满足', '很满意'],
    '很好': ['挺好', '不错', '很棒'],
    '极好': ['优秀', '卓越'],
    '顺畅': ['流畅', '顺利'],
    '优化': ['改善', '升级'],
}
NEG_SYNONYMS = {  # 负面词同义词（用于增强）
    '很差': ['糟糕', '差劲'],
    '投诉': ['吐槽', '质疑'],
    '抱怨': ['不满', '吐槽'],
    '崩溃': ['炸掉', '挂掉'],
    '卡顿': ['延迟', '不流畅'],
    '掉线': ['断连', '失联'],
    '失败': ['未成功', '作废'],
    '异常': ['问题', '故障'],
}
INTENSIFY_CANDIDATES = ['十分', '极为', '格外', '超级', '倍感']  # 扩展程度副词

# ======================== 辅助类 ========================
class EMAHelper:
    """
    指数滑动平均（EMA）辅助器：维护模型参数的影子副本，提升评估稳定性
    原理：对模型参数做指数加权平均，抑制训练震荡，最终用EMA参数评估更鲁棒
    """
    def __init__(self, model, decay=0.999):
        """
        Args:
            model: 目标模型
            decay: 衰减系数（越接近1，EMA参数更新越平滑）
        """
        self.decay = decay
        self.shadow = {}  # 影子参数（EMA参数）
        self.backup = {}  # 备份原始参数（用于恢复）
        # 初始化影子参数为模型初始参数
        for name, param in model.state_dict().items():
            self.shadow[name] = param.clone().detach()

    def update(self, model):
        """训练步更新影子参数：shadow = decay*shadow + (1-decay)*current_param"""
        with torch.no_grad():
            for name, param in model.state_dict().items():
                self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.detach()

    def apply_to(self, model, backup: bool = False):
        """将影子参数应用到模型（评估前调用）
        Args:
            backup: 是否备份当前模型参数（用于评估后恢复训练）
        """
        if backup:
            self.backup = {name: param.clone().detach() for name, param in model.state_dict().items()}
        with torch.no_grad():
            for name, param in model.state_dict().items():
                if name in self.shadow:
                    param.copy_(self.shadow[name])

    def restore(self, model):
        """恢复模型原始参数（评估后调用，继续训练）"""
        if not self.backup:
            return
        with torch.no_grad():
            for name, param in model.state_dict().items():
                if name in self.backup:
                    param.copy_(self.backup[name])
        self.backup = {}

# ======================== 工具函数 ========================
def compute_intensity_label(text: str) -> int:
    """
    计算情感强度标签（弱/中/强 → 0/1/2）：基于词典的弱监督标签
    打分规则：命中正/负面词+1，程度副词+1，否定词-1，按阈值分强度
    """
    t = str(text)
    score = 0
    # 情感词加分
    for w in POS_WORDS:
        if w in t:
            score += 1
    for w in NEG_WORDS:
        if w in t:
            score += 1
    # 程度副词加分
    for w in INTENSIFY:
        if w in t:
            score += 1
    # 否定词减分
    for w in NEGATE_WORDS:
        if w in t:
            score -= 1
    # 阈值划分强度
    if score >= 2:
        return 2  # 强情感
    elif score == 1:
        return 1  # 中情感
    else:
        return 0  # 弱情感

def augment_text(text: str, label: int) -> str:
    """
    文本增强（同义替换/程度副词插入/否定词删除）：提升数据多样性，缓解过拟合
    Args:
        text: 原始文本
        label: 情感标签（0=负面，1=中性，2=正面）→ 决定增强策略
    Returns:
        增强后的文本（空则返回原文本）
    """
    t = str(text)
    if not t.strip():
        return t
    augmented = t
    # 步骤1：按标签选择同义词集，随机替换情感词（60%概率）
    replacements = POS_SYNONYMS if label == 2 else (NEG_SYNONYMS if label == 0 else {})
    changed = False
    for word, candidates in replacements.items():
        if word in augmented and candidates and random.random() < 0.6:
            augmented = augmented.replace(word, random.choice(candidates))
            changed = True
    # 步骤2：未替换则插入程度副词（50%概率）
    if not changed and random.random() < 0.5:
        intens = random.choice(INTENSIFY + INTENSIFY_CANDIDATES)
        if intens not in augmented:
            augmented = intens + augmented if random.random() < 0.5 else augmented + intens
            changed = True
    # 步骤3：随机删除否定词（30%概率）→ 弱化否定对情感的干扰
    if random.random() < 0.3:
        negate = random.choice(NEGATE_WORDS)
        if negate in augmented:
            augmented = augmented.replace(negate, '')
            changed = True
    return augmented if augmented.strip() else t

# ======================== 数据集类 ========================
class HFSentimentDataset(TorchDataset):
    """
    情感数据集（HuggingFace风格）：封装文本/标签/强度，支持文本增强
    输出：input_ids/attention_mask（模型输入）、labels（情感标签）、intensity（强度标签）
    """
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, augment: bool = False, augment_prob: float = 0.0):
        """
        Args:
            df: 包含text（文本）、sentiment（情感标签）的DataFrame
            tokenizer: Transformers分词器
            max_len: 文本最大长度
            augment: 是否启用增强
            augment_prob: 增强概率
        """
        self.texts = df['text'].astype(str).tolist()
        self.labels = df['sentiment'].astype(int).tolist()
        self.intensity = [compute_intensity_label(x) for x in self.texts]  # 预计算强度标签
        self.tok = tokenizer
        self.max_len = max_len
        self.augment = augment
        self.augment_prob = augment_prob

    def __len__(self):
        """返回样本数量"""
        return len(self.texts)

    def __getitem__(self, idx):
        """按索引返回编码后的样本（支持动态增强）"""
        text = self.texts[idx]
        # 随机增强
        if self.augment and random.random() < self.augment_prob:
            text = augment_text(text, self.labels[idx])
        # 分词编码（截断/补齐到max_len）
        enc = self.tok(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),  # 去除batch维度
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long),
            'intensity': torch.tensor(self.intensity[idx], dtype=torch.long)
        }

# ======================== 基础工具函数 ========================
def set_seed(seed: int):
    """固定随机种子：Python/NumPy/Torch/CUDA，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_tokenizer():
    """加载本地分词器（优先级：AutoTokenizer→DebertaV2→Bert）"""
    for fn in (
        lambda: AutoTokenizer.from_pretrained(MODELS_DIR, use_fast=False),
        lambda: DebertaV2Tokenizer.from_pretrained(MODELS_DIR),
        lambda: BertTokenizer.from_pretrained(MODELS_DIR),
    ):
        try:
            return fn()
        except Exception:
            continue
    raise RuntimeError('无法从本地models目录加载分词器，请检查路径或模型文件')

def load_v2() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载Step1预处理数据（JSONL格式），失败则回退CSV
    Returns:
        train/val/test DataFrame（含text和sentiment列）
    """
    STEP1_RESULTS = os.path.join(BASE_DIR, 'step1', 'results')
    train_path = os.path.join(STEP1_RESULTS, 'promptclue_train.jsonl')
    val_path = os.path.join(STEP1_RESULTS, 'promptclue_val.jsonl')
    test_path = os.path.join(STEP1_RESULTS, 'promptclue_test.jsonl')
    # 优先加载Step1预处理数据
    if os.path.exists(train_path) and os.path.exists(val_path):
        train = pd.read_json(train_path, lines=True)
        val = pd.read_json(val_path, lines=True)
        test = pd.read_json(test_path, lines=True) if os.path.exists(test_path) else val.copy()
        return train, val, test
    # 回退CSV：从train_data.csv拆分
    df = pd.read_csv(TRAIN_DATA_CSV)
    df = df[['text','sentiment']].dropna()  # 过滤空值
    train = df.sample(frac=0.8, random_state=42)  # 8:2拆分训练/验证
    val = df.drop(train.index)
    test = val.copy()
    return train, val, test

# ======================== 模型构建与训练函数 ========================
# TODO  代码补全1，构建三分类模型并加载预训练主干，附加强度与对比投影头
def build_model(config, device: str):
    """
    构建情感分类模型：加载Step2预训练权重（过滤分类头），附加辅助任务头
    Args:
        config: 模型配置（AutoConfig）
        device: 设备（cuda/cpu）
    Returns:
        带强度分类头+投影头的DebertaV2模型
    """



def unfreeze_last_layers(model, n: int):
    """
    解冻模型最后n层：用于两阶段训练的第二阶段，逐步释放主干参数微调
    Args:
        model: DebertaV2模型
        n: 解冻最后n层
    """
    enc = model.deberta.encoder  # 获取编码器
    total = len(enc.layer)       # 总层数
    start = max(total - n, 0)    # 解冻起始层
    for i in range(start, total):
        for p in enc.layer[i].parameters():
            p.requires_grad = True  # 解冻参数（允许更新）
    print(f"已解冻最后 {total-start} 层: 索引范围 [{start}..{total-1}]")

def focal_loss(logits, labels, class_weights=None, gamma: float = FOCAL_GAMMA):
    """
    Focal Loss：缓解类别不平衡，对难分样本（低置信度）加权
    Args:
        logits: 模型输出logits
        labels: 真实标签
        class_weights: 类别权重
        gamma: 聚焦参数（越大，难分样本权重越高）
    Returns:
        样本平均Focal Loss
    """
    # 基础CE Loss（带标签平滑）
    ce = F.cross_entropy(
        logits,
        labels,
        label_smoothing=LABEL_SMOOTHING,
        weight=class_weights,
        reduction='none'  # 保留每个样本的Loss
    )
    pt = torch.exp(-ce)  # 置信度：pt=e^(-CE) → 正确类别的预测概率
    loss = ((1.0 - pt) ** gamma) * ce  # Focal Loss核心：(1-pt)^γ * CE
    return loss.mean()

def compute_loss(logits, labels, class_weights=None):
    """
    主损失函数：CE Loss与Focal Loss加权组合
    Args:
        logits: 模型输出logits
        labels: 真实标签
        class_weights: 类别权重
    Returns:
        加权后的总损失
    """
    # 基础CE Loss（带标签平滑）
    base_ce = F.cross_entropy(
        logits,
        labels,
        label_smoothing=LABEL_SMOOTHING,
        weight=class_weights,
        reduction='mean'
    )
    # 仅用CE Loss（Focal权重为0）
    if LAMBDA_FOCAL <= 1e-6:
        return base_ce
    # 加权组合
    focal = focal_loss(logits, labels, class_weights)
    return (1.0 - LAMBDA_FOCAL) * base_ce + LAMBDA_FOCAL * focal

def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    监督对比损失（SupCon）：拉近同类样本嵌入，推远异类样本
    Args:
        emb: 样本嵌入（batch_size × hidden_dim）
        labels: 样本标签（batch_size）
        temperature: 温度系数（越小，对比越尖锐）
    Returns:
        标量对比损失
    """
    emb = F.normalize(emb, dim=-1)  # 嵌入归一化（L2归一化）
    sim = torch.matmul(emb, emb.T) / temperature  # 相似度矩阵（除以温度软化）
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float()  # 同类掩码（1=同类，0=异类）
    # 数值稳定：减去每行最大值
    logits_max, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - logits_max.detach()
    # 计算exp(logits)并排除自身（对角线置0）
    exp_logits = torch.exp(logits) * (1.0 - torch.eye(emb.size(0), device=emb.device))
    # 计算log概率：log(exp(logits) / sum(exp(logits)))
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
    # 同类样本的平均log概率（正样本对）
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
    loss = -mean_log_prob_pos.mean()  # 负号→最小化损失=最大化同类相似度
    return loss

def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, class_weights=None, lambda_supcon: float = LAMBDA_SUPCON, lambda_intensity: float = LAMBDA_INTENSITY, lambda_rdrop: float = LAMBDA_RDROP, ema: EMAHelper = None):
    """
    单轮训练：混合主任务+辅助任务损失，AMP加速，EMA更新
    Args:
        model: 训练模型
        loader: 训练DataLoader
        optimizer: 优化器
        scheduler: 学习率调度器
        scaler: AMP梯度缩放器（防止梯度下溢）
        device: 设备
        class_weights: 类别权重
        lambda_*: 各损失权重
        ema: EMA辅助器
    Returns:
        平均训练损失
    """
    model.train()  # 训练模式
    total_loss = 0.0
    for batch in tqdm(loader, desc='Train', ncols=100):
        # 加载批次数据（非阻塞传输到GPU）
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        intens = batch['intensity'].to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # 清空梯度（更高效）
        with torch.amp.autocast('cuda'):  # AMP混合精度训练
            # 第一次前向：主任务+辅助任务输出
            out1 = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            logits1 = out1.logits  # 情感分类logits
            hidden1 = out1.hidden_states[-1][:, 0, :]  # CLS token嵌入
            proj1 = model.proj_head(hidden1)  # 对比学习投影
            intens_logits1 = model.intensity_classifier(hidden1)  # 强度分类logits
            
            # 第二次前向：R-Drop（同一输入两次前向，约束输出一致性）
            out2 = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            logits2 = out2.logits
            hidden2 = out2.hidden_states[-1][:, 0, :]
            intens_logits2 = model.intensity_classifier(hidden2)
            
            # 计算各损失
            ce1 = compute_loss(logits1, labels, class_weights)  # 主任务损失1
            ce2 = compute_loss(logits2, labels, class_weights)  # 主任务损失2
            ce = 0.5 * (ce1 + ce2)  # R-Drop主损失平均
            
            ce_intens = 0.5 * (F.cross_entropy(intens_logits1, intens) + F.cross_entropy(intens_logits2, intens))  # 强度辅助损失
            scc = supcon_loss(proj1, labels)  # 监督对比损失
            # R-Drop KL散度（约束两次输出分布一致）
            p1 = F.log_softmax(logits1, dim=-1)
            p2 = F.log_softmax(logits2, dim=-1)
            kl = F.kl_div(p1, p2.exp(), reduction='batchmean') + F.kl_div(p2, p1.exp(), reduction='batchmean')
            
            # 总损失：加权组合所有损失
            loss = ce + lambda_intensity * ce_intens + lambda_supcon * scc + lambda_rdrop * kl
        
# TODO 代码补全2，反向传播+梯度裁剪（防止梯度爆炸）
        
    
    return total_loss / max(1, len(loader))  # 返回平均损失

def eval_logits(model, loader, device, use_ema: EMAHelper = None, tta: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    评估模型：输出logits、真实标签、强度标签（支持TTA增强）
    Args:
        model: 评估模型
        loader: 评估DataLoader
        device: 设备
        use_ema: 是否用EMA参数评估
        tta: 测试时增强次数（>1则多次前向平均）
    Returns:
        logits_all: 所有样本的logits（N×3）
        labels_all: 真实标签（N）
        intens_all: 强度标签（N）
    """
    prev_mode = model.training  # 保存模型模式
    # 应用EMA参数（评估用）
    if use_ema is not None:
        use_ema.apply_to(model, backup=True)
    model.eval()  # 评估模式
    logits_all, labels_all, intens_all = [], [], []
    
    with torch.no_grad():  # 禁用梯度计算
        for batch in tqdm(loader, desc='Eval', ncols=100):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            intens = batch['intensity'].to(device, non_blocking=True)
            
            if tta <= 1:
                # 无TTA：单次前向
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits
            else:
                # TTA：多次前向（训练模式，启用dropout），结果平均
                logits_sum = None
                for _ in range(tta):
                    model.train()
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits_sum = out.logits if logits_sum is None else logits_sum + out.logits
                model.eval()
                logits = logits_sum / tta  # 平均logits
            
            # 收集结果
            logits_all.append(logits.cpu().numpy())
            labels_all.append(labels.cpu().numpy())
            intens_all.append(intens.cpu().numpy())
    
    # 恢复模型原始参数/模式
    if use_ema is not None:
        use_ema.restore(model)
    model.train(prev_mode)
    
    # 拼接所有批次结果
    return np.concatenate(logits_all), np.concatenate(labels_all), np.concatenate(intens_all)

# ======================== 校准函数 ========================
def apply_thresholds(logits: np.ndarray, temps: List[float], bias: List[float], thresholds: List[float], intensities: np.ndarray = None) -> np.ndarray:
    """
    应用温度/偏置/阈值校准：调整logits后按规则预测标签
    Args:
        logits: 模型输出logits（N×3）
        temps: 类别温度系数（3个）→ 缩放logits
        bias: 类别偏置（3个）→ 平移logits
        thresholds: 类别阈值（3个）→ 过滤低置信度预测
        intensities: 情感强度标签（N）→ 强情感优先规则
    Returns:
        校准后的预测标签（N）
    """
    # 温度+偏置调整：adj = (logits + bias) / temps
    adj = (logits + np.array(bias)) / np.array(temps)
    # 转概率（softmax）
    exp = np.exp(adj - adj.max(axis=-1, keepdims=True))  # 数值稳定
    probs = exp / exp.sum(axis=-1, keepdims=True)
    
    thr = np.array(thresholds)
    picks = []
    for i, p in enumerate(probs):
        strong = False
        if intensities is not None:
            strong = (int(intensities[i]) == 2)  # 强情感标记
        
        mask = p >= thr  # 置信度≥阈值的类别掩码
        if strong:
            # 强情感规则：优先选负面/正面（跳过中性）
            np_mask = np.array([mask[0], False, mask[2]])
            if np_mask.any():
                idx = 0 if (np_mask[0] and (p[0] >= p[2])) else (2 if np_mask[2] else np.argmax(p))
                picks.append(idx)
                continue
        # 普通规则：选置信度最高且≥阈值的类别，否则选中性（1）或最大值
        if mask.any():
            idx = int(np.argmax(p * mask))
        else:
            idx = 1 if (np.argmax(p) != 1 and p[1] >= 0.33) else int(np.argmax(p))
        picks.append(idx)
    return np.array(picks)

def rl_calibrate(logits: np.ndarray, labels: np.ndarray, iters: int = 60, pop_size: int = 32, sigma: float = 0.05, lr: float = 0.12,
                 init_temps: List[float] = [1.0, 1.0, 1.0], init_bias: List[float] = [0.0, 0.0, 0.0],
                 init_thresholds: List[float] = [0.35, 0.35, 0.35], intensities: np.ndarray = None) -> Dict[str, Any]:
    """
    强化学习校准（NES风格）：优化温度/偏置/阈值以最大化宏F1
    原理：通过随机搜索生成参数候选，按F1打分更新参数，迭代优化
    Args:
        logits: 验证集logits
        labels: 验证集真实标签
        iters: 迭代次数
        pop_size: 每次迭代的候选数
        sigma: 噪声标准差
        lr: 学习率
        init_*: 初始参数
        intensities: 强度标签
    Returns:
        最优参数（temps/bias/thresholds）及对应F1
    """
    # 初始化参数：temps(3) + bias(3) + thresholds(3) → 9维
    theta = np.array(init_temps + init_bias + init_thresholds, dtype=np.float32)
    
    def clip_theta(th):
        """参数裁剪（防止越界）"""
        th[:3] = np.clip(th[:3], 0.7, 1.6)        # 温度范围
        th[3:6] = np.clip(th[3:6], -0.3, 0.3)     # 偏置范围
        th[6:] = np.clip(th[6:], 0.25, 0.55)      # 阈值范围
        return th
    
    theta = clip_theta(theta)
    # 迭代优化
    for _ in range(iters):
        # 生成噪声候选
        eps = np.random.randn(pop_size, theta.shape[0]).astype(np.float32)
        rewards = []
        for i in range(pop_size):
            # 候选参数 = 当前参数 + 噪声×sigma
            th_pos = clip_theta(theta + sigma * eps[i])
            temps = th_pos[:3].tolist()
            bias = th_pos[3:6].tolist()
            thr = th_pos[6:].tolist()
            # 计算候选参数的F1
            y_pred = apply_thresholds(logits, temps, bias, thr, intensities=intensities)
            rewards.append(f1_score(labels, y_pred, average='macro'))
        # 标准化奖励（稳定更新）
        rewards = np.array(rewards, dtype=np.float32)
        if rewards.std() > 1e-8:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        # 梯度估计：rewards加权噪声平均
        grad = (eps * rewards.reshape(-1, 1)).mean(axis=0)
        # 更新参数
        theta = clip_theta(theta + lr * grad)
    
    # 最优参数评估
    temps = theta[:3].tolist()
    bias = theta[3:6].tolist()
    thr = theta[6:].tolist()
    y_pred = apply_thresholds(logits, temps, bias, thr, intensities=intensities)
    f1m = f1_score(labels, y_pred, average='macro')
    return {'f1_macro': float(f1m), 'temps': temps, 'bias': bias, 'thresholds': thr}

def calibrate_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """
    网格搜索校准：遍历温度/偏置组合，选最优宏F1参数
    Args:
        logits: 验证集logits
        labels: 验证集真实标签
    Returns:
        最优温度/偏置及对应F1
    """
    temps_grid = [0.8, 1.0, 1.2, 1.4]    # 温度候选
    bias_grid = [-0.2, 0.0, 0.2]         # 偏置候选
    best = {'f1_macro': -1.0, 'temps': [1.0,1.0,1.0], 'bias': [0.0,0.0,0.0]}
    
    # 遍历所有组合
    for t0 in temps_grid:
        for t1 in temps_grid:
            for t2 in temps_grid:
                T = np.array([t0, t1, t2], dtype=np.float32)
                for b0 in bias_grid:
                    for b1 in bias_grid:
                        for b2 in bias_grid:
                            B = np.array([b0, b1, b2], dtype=np.float32)
                            # 温度+偏置调整
                            adj = (logits + B) / T
                            y_pred = np.argmax(adj, axis=-1)
                            f1m = f1_score(labels, y_pred, average='macro')
                            # 更新最优参数
                            if f1m > best['f1_macro']:
                                best = {'f1_macro': float(f1m), 'temps': T.tolist(), 'bias': B.tolist()}
    return best

# ======================== 主训练流程 ========================
def train_single(device: str, tokenizer, train_df, val_df) -> Dict[str, Any]:
    """
    单种子训练主流程：两阶段训练+EMA/SWA+校准
    Args:
        device: 设备
        tokenizer: 分词器
        train_df/val_df: 训练/验证DataFrame
    Returns:
        训练结果（F1/模型路径/校准参数）
    """
    set_seed(SEED)  # 固定种子
    
    # 1. 构建数据集
    train_ds = HFSentimentDataset(
        train_df,
        tokenizer,
        MAX_LEN,
        augment=ENABLE_AUGMENT,
        augment_prob=AUGMENT_PROB
    )
    val_ds = HFSentimentDataset(val_df, tokenizer, MAX_LEN)
    
    # 2. 构建加权采样器（缓解类别不平衡+强度加权）
    labels = train_df['sentiment'].astype(int).values
    cls, cnts = np.unique(labels, return_counts=True)
    prior = cnts / cnts.sum()  # 类别先验概率
    inv_sqrt = 1.0 / np.sqrt(prior + 1e-12)  # 类别权重（平方根反比）
    wmap = {int(c): inv_sqrt[i] for i, c in enumerate(cls)}
    sample_weights = np.array([wmap[int(y)] for y in labels], dtype=np.float32)
    # 强度加权：强情感样本权重更高
    train_intensity = train_df['text'].astype(str).apply(compute_intensity_label).astype(np.float32).values
    sample_weights = sample_weights * (1.0 + INTENSITY_SAMPLE_BOOST * train_intensity)
    sample_weights = sample_weights / np.mean(sample_weights)  # 归一化权重
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    
    # 3. 构建DataLoader
    train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_EVAL, shuffle=False, num_workers=0, pin_memory=True)
    
    # 4. 构建模型
    config = AutoConfig.from_pretrained(MODELS_DIR)
    model = build_model(config, device)
    model.to(device)
    
    # 5. 阶段1训练：仅训练分类头（主干冻结）
    for p in model.deberta.parameters():
        p.requires_grad = False  # 冻结主干
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_PHASE1, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(train_loader))  # 余弦退火调度
    scaler = torch.amp.GradScaler('cuda')  # AMP缩放器
    
    # 类别权重（用于损失计算）
    cw_vec = (1.0 / (prior + 1e-12))
    cw_vec = cw_vec / np.mean(cw_vec)
    class_weights = torch.tensor(cw_vec, dtype=torch.float32, device=device)
    
    # 训练监控
    best_f1 = -1.0
    best_state = None
    patience = 0
    ema = EMAHelper(model)  # 初始化EMA
    
    # 阶段1训练循环
    for epoch in range(EPOCHS_PHASE1):
        tl = train_one_epoch(model, train_loader, opt, sch, scaler, device, class_weights, ema=ema)
        # 评估
        logits, y_true, _ = eval_logits(model, val_loader, device, use_ema=ema, tta=EVAL_TTA)
        y_pred = np.argmax(logits, axis=-1)
        f1m = f1_score(y_true, y_pred, average='macro')
        print(f"[Phase1] Epoch {epoch+1}: train_loss={tl:.4f}, val_f1_macro={f1m:.4f}")
        # 保存最优模型
        if f1m > best_f1 + 1e-5:
            best_f1 = f1m
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                print('[Phase1] 早停触发')
                break
    
    # 6. 阶段2训练：解冻最后N层微调
    unfreeze_last_layers(model, UNFREEZE_LAST_N)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_PHASE2, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(train_loader))
    patience = 0
    ema2 = EMAHelper(model)
    swa_model = AveragedModel(model) if EPOCHS_PHASE2 >= max(SWA_START, 1) else None  # SWA模型
    
    # 阶段2训练循环
    for epoch in range(EPOCHS_PHASE2):
        tl = train_one_epoch(model, train_loader, opt, sch, scaler, device, class_weights, ema=ema2)
        # 评估
        logits, y_true, _ = eval_logits(model, val_loader, device, use_ema=ema2, tta=EVAL_TTA)
        y_pred = np.argmax(logits, axis=-1)
        f1m = f1_score(y_true, y_pred, average='macro')
        print(f"[Phase2] Epoch {epoch+1}: train_loss={tl:.4f}, val_f1_macro={f1m:.4f}")
        # SWA更新
        if swa_model is not None and (epoch + 1) >= SWA_START:
            swa_model.update_parameters(model)
        # 保存最优模型
        if f1m > best_f1 + 1e-5:
            best_f1 = f1m
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                print('[Phase2] 早停触发')
                break
    
    # 7. SWA模型评估（若启用）
    if swa_model is not None and swa_model.n_averaged > 0:
        model.load_state_dict(swa_model.state_dict(), strict=False)
        logits, y_true, _ = eval_logits(model, val_loader, device, tta=EVAL_TTA)
        y_pred = np.argmax(logits, axis=-1)
        f1m = f1_score(y_true, y_pred, average='macro')
        print(f"[Phase2][SWA] val_f1_macro={f1m:.4f}")
        if f1m > best_f1 + 1e-5:
            best_f1 = f1m
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    
    # 8. 加载最优模型
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # 9. 保存模型
    out_dir = os.path.join(RESULTS, 'final_single')
    out_dir = RESULTS  # 简化输出路径
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'pytorch_model.bin')
    torch.save(model.state_dict(), model_path)
    
# TODO 代码补全3，校准：网格搜索+强化学习优化
  

    
# TODO 代码补全4，输出评估结果
    

    
    # 训练结果提示
    if f1m >= TARGET_F1:
        print(f'宏F1={f1m:.4f} 已达到目标 ≥ {TARGET_F1:.2f}')
    else:
        print(f'宏F1={f1m:.4f} 未达到目标 {TARGET_F1:.2f}，建议提升训练轮次或增加seeds')
    print('✓ 单种子训练与校准完成。最终结果保存在:', out_dir)
    return {'f1_macro': float(f1m), 'model_path': model_path, 'calibration': calib}

# ======================== 入口函数 ========================
def main():
    """Step3单种子训练入口：设备检查→数据加载→训练→测试集评估"""
    print('=== Step3 SINGLE: 情感三分类（单种子训练 + 校准，GPU） ===')
    # 检查GPU
    if not torch.cuda.is_available():
        raise RuntimeError('未检测到GPU (cuda)。当前训练任务要求使用GPU')
    device = 'cuda'
    print('使用设备:', torch.cuda.get_device_name(0))
    
    # 加载分词器与数据
    tokenizer = get_tokenizer()
    train_df, val_df, test_df = load_v2()
    
    # 创建结果目录
    os.makedirs(RESULTS, exist_ok=True)
    
    # 训练
    info = train_single(device, tokenizer, train_df, val_df)
    print('最终宏F1:', info['f1_macro'])
    print('模型与校准参数输出目录:', RESULTS)
    
    # 测试集评估
    test_ds = HFSentimentDataset(test_df, tokenizer, MAX_LEN)
    test_loader = DataLoader(test_ds, batch_size=BATCH_EVAL, shuffle=False, num_workers=0, pin_memory=True)
    config = AutoConfig.from_pretrained(MODELS_DIR)
    model = build_model(config, device)
    state_dict = torch.load(info['model_path'], map_location=device)
    _ = model.load_state_dict(state_dict, strict=False)
    model.to(device)
    logits, y_true, y_intens = eval_logits(model, test_loader, device, use_ema=None, tta=EVAL_TTA)
    calib = info.get('calibration', {})
    temps = calib.get('temps', [1.0,1.0,1.0])
    bias = calib.get('bias', [0.0,0.0,0.0])
    thr = calib.get('thresholds', [0.33, 0.66])
    y_pred = apply_thresholds(logits, temps, bias, thr, intensities=y_intens)
    f1m = f1_score(y_true, y_pred, average='macro')
    report = classification_report(y_true, y_pred, target_names=[SENTIMENT_NAMES[i] for i in range(3)], digits=4)
    with open(os.path.join(RESULTS, 'classification_report_test.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print('测试集宏F1:', f1m)

# ======================== 路径常量（修复重复定义） ========================
ALGO = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
BASE_DIR = ALGO
STEP1_V2 = os.path.join(ALGO, 'step1', 'results')
STEP2_BEST = os.path.join(ALGO, 'step2', 'results', 'best_model', 'pytorch_model.bin')
RESULTS = os.path.join(ALGO, 'step3', 'results')
MODELS_DIR = os.path.join(ALGO, 'models')
TRAIN_DATA_CSV = os.path.join(ALGO, 'datasets', 'train_data.csv')

# DAPT（预训练）全局配置（预留）
DAPT_MAX_SAMPLES = 10000
DAPT_BATCH_SIZE = 8
DAPT_EPOCHS = 2
DAPT_LR = 3e-5
DAPT_MAX_LEN = 256
DAPT_ACCUM = 2

# ======================== MLM数据集（预训练用，预留） ========================
class MLMDataset(TorchDataset):
    """
    掩码语言模型（MLM）数据集：用于预训练阶段，生成掩码输入与标签
    """
    def __init__(self, texts: List[str], tokenizer, max_len: int, mlm_prob: float = 0.15):
        self.texts = texts
        self.tok = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob  # 掩码概率
        self.mask_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0  # [MASK] token ID
        self.vocab_size = tokenizer.vocab_size

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        """生成MLM样本：80%掩码，10%随机替换，10%保留"""
        enc = self.tok(self.texts[idx], truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        labels = input_ids.clone()  # 标签=原始input_ids（非掩码位置设为-100）
        
        # 生成掩码位置（非padding位置）
        prob = torch.rand(input_ids.shape)
        mask = (prob < self.mlm_prob) & (input_ids != 0)
        labels[~mask] = -100  # 非掩码位置标签无效
        
        # 处理掩码位置
        pos = torch.nonzero(mask, as_tuple=True)[0]
        if pos.numel() > 0:
            rand = torch.rand(pos.size(0))
            # 80% → [MASK]
            sel80 = rand < 0.8
            pos80 = pos[sel80]
            input_ids[pos80] = self.mask_id
            # 10% → 随机token
            sel10 = (rand >= 0.8) & (rand < 0.9)
            pos10 = pos[sel10]
            if pos10.numel() > 0:
                input_ids[pos10] = torch.randint(0, self.vocab_size, (pos10.numel(),), dtype=torch.long)
            # 10% → 保留原token（无需处理）
        
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}

# ======================== 执行入口 ========================
if __name__ == '__main__':
    main()