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
    
    # 设置随机种子保证可复现
    np.random.seed(seed)
    
    # 检查是否有会话ID（conv_id）：有则按会话分组划分，无则随机划分
    groups = df['conv_id'].astype(str).unique().tolist() if 'conv_id' in df.columns else None
    
    if not groups:
        # TODO 代码补全1，无会话分组：直接随机划分
        # 随机打乱数据
        shuffled_df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        
        # 计算各集合的样本数量
        n_total = len(shuffled_df)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        # 划分数据集
        train_df = shuffled_df.iloc[:n_train]
        val_df = shuffled_df.iloc[n_train:n_train + n_val]
        test_df = shuffled_df.iloc[n_train + n_val:]
        
        return train_df.copy(), val_df.copy(), test_df.copy()
    
    # TODO 代码补全2，有会话分组：按会话划分
    # 随机打乱会话组
    np.random.shuffle(groups)
    
    # 计算各集合的会话数量
    n_groups = len(groups)
    n_train = int(n_groups * train_ratio)
    n_val = int(n_groups * val_ratio)
    
    # 分配会话到不同集合
    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train:n_train+n_val])
    test_groups = set(groups[n_train+n_val:])
    
    # 按会话筛选样本
    train_df = df[df['conv_id'].astype(str).isin(train_groups)].copy()
    val_df = df[df['conv_id'].astype(str).isin(val_groups)].copy()
    test_df = df[df['conv_id'].astype(str).isin(test_groups)].copy()
    
    return train_df, val_df, test_df