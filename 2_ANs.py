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
    config.num_labels = 3  # 情感三分类
    model = DebertaV2ForSequenceClassification(config)
    # 加载Step2预训练权重（仅加载主干，过滤分类头）
    if not os.path.exists(STEP2_BEST):
        raise FileNotFoundError(f'Step2最佳权重文件不存在：{STEP2_BEST}')
    state_dict = torch.load(STEP2_BEST, map_location=device)
    filtered = {k: v for k, v in state_dict.items() if not k.startswith('classifier.')}  # 过滤旧分类头
    model.load_state_dict(filtered, strict=False)  # 非严格加载（允许分类头不匹配）
    # 附加辅助任务头：情感强度分类头（3分类）+ 对比学习投影头（128维）
    model.intensity_classifier = nn.Linear(model.config.hidden_size, 3).to(device)
    model.proj_head = nn.Linear(model.config.hidden_size, 128).to(device)
    return model

    # TODO 代码补全2，反向传播+梯度裁剪（防止梯度爆炸）

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)  # 优化器更新
    scaler.update()  # AMP缩放器更新
    if scheduler is not None:
        scheduler.step()  # 学习率调度
    total_loss += float(loss.item())
    if ema is not None:
        ema.update(model)  # EMA参数更新


return total_loss / max(1, len(loader))  # 返回平均损失

# TODO 代码补全3，校准：网格搜索+强化学习优化


# TODO 代码补全4，输出评估结果、

# 10. 校准：网格搜索+强化学习优化
logits, y_true, y_intens = eval_logits(model, val_loader, device, tta=EVAL_TTA)
calib_grid = calibrate_logits(logits, y_true)  # 网格搜索初筛
calib_rl = rl_calibrate(  # 强化学习精调
    logits,
    y_true,
    iters=160,
    pop_size=64,
    sigma=0.05,
    lr=0.15,
    init_temps=calib_grid['temps'],
    init_bias=calib_grid['bias'],
    init_thresholds=[0.35, 0.35, 0.35],
    intensities=y_intens
)
calib = calib_rl  # 最终校准参数
y_pred = apply_thresholds(logits, calib['temps'], calib['bias'], calib['thresholds'], y_intens)
f1m = f1_score(y_true, y_pred, average='macro')

# 11. 输出评估结果
report = classification_report(y_true, y_pred, target_names=[SENTIMENT_NAMES[i] for i in range(3)], digits=4)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
# 保存metrics
with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump({'f1_macro': float(f1m), 'calibration': calib}, f, ensure_ascii=False, indent=2)
# 保存分类报告
with open(os.path.join(out_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
# 保存混淆矩阵
with open(os.path.join(out_dir, 'confusion_matrix.json'), 'w', encoding='utf-8') as f:
    json.dump({'labels': [SENTIMENT_NAMES[i] for i in range(3)], 'matrix': cm}, f, ensure_ascii=False, indent=2)