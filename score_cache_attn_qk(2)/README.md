# Score-Cache Attention CUDA 扩展: QK Score Reuse（主线）

本目录对应当前主线 QK 复用内核，构建目标和 Python 入口为：

```python
score_cache_attn_qk_cpp.unified_forward(...)
```

- `setup.py` 的实际扩展名：`score_cache_attn_qk_cpp`
- pybind 导出定义：`csrc/bindings.cu`
- 运行时模型：`models/llama3/model_improved_qk.py`（独立实现，不再依赖 `model_improved.py`）

## 当前策略（与源码一致）

QK 主线 decode 的约束是：

- 只缓存并复用 `q_prev` 和 `score_prev`
- active path 不依赖 `O_prev / lse_prev`
- `score_prev` 只表示 `qk / sqrt(d)`（不缓存 softmax 级别状态）

对应实现入口：`csrc/score_cache_engine.cu::unified_forward`

## Prefill 路径（`seqlen > 1`）

1. 写入 `cache_k / cache_v`
2. 用 PyTorch SDPA 计算当前段输出
3. 取最后一个 token 的 `q_last`
4. 调用 `gqa_score_refresh.cuh` 刷新完整 prefix 的 `score_prev`
5. 更新 `cache_q_prev <- q_last`

说明：这里 `score_prev` 刷新是 exact `qk/sqrt(d)`。

## Decode 路径（`seqlen == 1`）

`start_pos > 0` 时：

1. `cosine_sim.cuh` 计算 `q_cur` 与 `q_prev` 的 group cosine，相似度输出 `sim[bsz, n_kv]`
2. 生成 `reuse_mask` 与 `full_mask`
3. 当 `full_group_count * 2 >= n_kv` 时，先走一次 full SDPA 得到 `O_out`（`use_full_sdpa=true`）
4. `reuse_mask` 对应 group 走 `score_reuse.cuh`：
   - 复用 `score_prev`
   - 分 tile 流水读取 `score_prev + cache_v`
   - 重算 `softmax(score_prev) @ V`
   - 追加新 token 的 `s_new`
5. `full_mask` 对应 group 调用 `gqa_score_refresh.cuh` 刷新 `score_prev`
6. 若 `use_full_sdpa=false`，再用 `selected SDPA` 仅回填 full group 对应 heads 的 `O_out`
7. 更新 `cache_q_prev <- q_cur`

特殊分支：

- 若 `perfect_threshold > 1.0`，直接走 full SDPA + 全量 `score_refresh`（不做复用路由）

`start_pos == 0` 时：

- 走 full SDPA + 全量 `score_refresh`

## 缓存复用机制（QK：`q_prev + score_prev`）

QK 路径只复用 logits 缓存，不复用 softmax 后状态：

- `q_prev`：用于路由，判断当前 step 的 `q_cur` 与上一 step 的相似组
- `score_prev`：保存上一 step 的 `qk/sqrt(d)`，布局为 `[bsz, n_kv, seq, n_rep]`
- `cache_v`：读取历史 V，与 `score_prev` 在 kernel 中重新做 softmax 聚合

`score_reuse.cuh` 在复用组上的计算流程：

1. 从 `score_prev` 取 prefix logits（历史 `qk/sqrt(d)`），并从 `cache_v` 取对应 V
2. 采用 tile 级 `cp.async` 双缓冲流水（score tile + V tile）
3. 每个 tile 先算 `tile_m/tile_l`，再做 tile 级 `sum(exp(score-tile_m) * V)`，最后与全局 running `(m_i, l_i, o_i)` 合并
4. 对本轮 `new kv` 计算 `s_new = q_cur · k_new / sqrt(d)` 与 `v_new`，追加到 running 状态
5. 把 `s_new` 写回 `score_prev[..., prefix_len, rep]`

因此 decode 复用阶段复用的是“上一步 QK 打分结果”，而 `softmax` 和 `softmax@V` 每步都会重算（与策略约束一致）。

## score_prev 当前数据布局

QK 主线当前是 grouped 布局（已和引擎对齐）：

- `cache_score_prev: [bsz, n_kv_heads, max_seq_len, n_rep]`
- 其中 `n_rep = n_heads / n_kv_heads`

这也是 `score_reuse.cuh` 与 `gqa_score_refresh.cuh` 的实际读写布局。

## 核心文件职责

| 文件 | 作用 |
|---|---|
| `csrc/bindings.cu` | pybind 导出 `unified_forward` |
| `csrc/score_cache_engine.cu` | 统一调度（KV 写入、路由、reuse/full 分流、cache 更新） |
| `csrc/cosine_sim.cuh` | group 级余弦相似度路由 |
| `csrc/score_reuse.cuh` | active reuse kernel（`score_prev + V` tile 流水） |
| `csrc/gqa_score_refresh.cuh` | active score 刷新 kernel（只维护 `score_prev`） |
| `csrc/gqa_decode.cuh` | 旧 exact kernel，当前主线未接入 |
| `csrc/perfect_merge.cuh` | 旧 merge kernel，当前主线未接入 |

## 统一接口签名

```python
score_cache_attn_qk_cpp.unified_forward(
    xq, xk, xv,
    cache_k, cache_v,
    cache_q_prev, cache_score_prev,
    ws_O,
    start_pos,
    perfect_threshold,
    sm_scale,
    mask=None,
)
```

关键约束（来自 `score_cache_engine.cu`）：

- `xq`: `[bsz, n_heads, seqlen, head_dim]`
- `xk/xv`: `[bsz, seqlen, n_kv, head_dim]`
- `cache_score_prev`: 4D，且形状匹配 `[bsz, n_kv, >=total_len, n_rep]`
- `head_dim` 仅支持 `64/128`
- `n_rep` 仅支持 `1..8`
- 输入必须是 CUDA tensor

## 编译安装（保留主线命令）

```bash
source /home/zhut/miniconda3/etc/profile.d/conda.sh
conda activate llama
cd /home/zhut/llama3/cuda-llama/score_cache_attn_qk
pip install -e . --no-build-isolation --force-reinstall -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 运行建议

```bash
source /home/zhut/miniconda3/etc/profile.d/conda.sh
conda activate llama
cd /home/zhut/llama3/cuda-llama
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH=$(pwd)
```

常用脚本：

- `models/llama3/scripts/run_textgen_speed_improved_qk.sh`
- `models/llama3/scripts/run_ruler_improved_qk.sh`

对照脚本：

- `models/llama3/scripts/run_textgen_speed_baseline.sh`
- `models/llama3/scripts/run_textgen_speed_baseline_no_spda.sh`
- `models/llama3/scripts/run_textgen_speed_improved_lse.sh`
