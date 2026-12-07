# 原始实验输出（gonogo/out/）

`gonogo_out/` 是代码仓库 `gonogo/out/` 的导出，目录结构保持原样。来源有两处：
- GPU 服务器上的 `gonogo/out/`（393 个文件），作为权威版本，逐个核对过 sha256。
- 只存在于本机的 13 个分析输出，例如 `confirm/paper_confirm.json`、`compute/`、`review/`、`judges/paper_numbers.*`，以及 DeepSeek 的 pointwise 运行 `baselines/pw_deepseek_e1.jsonl`。

导出由 `export_out.py` 完成。

## 论文用到的主要数据

| 内容 | 位置 |
|---|---|
| 校准集（自然 set，E1） | `e1_sets_qwen3-{8b,4b}.jsonl`（443 / 442 组）；listwise 调用 `e1_direct_*.jsonl`；候选及判分 `graded_qwen3-{8b,4b}.jsonl.gz` |
| duel（E6） | `e6_duels/e6_*.jsonl`；全部候选对的 duel 在 `e6_duels/e6_allcand_N8_*.jsonl` |
| 新题池（第二次预测检验） | `oos/`：`sets_qwen3-8b.jsonl` 共 480 组、328 道题，`direct_`、`duels_`、`think_`（推理文本已去，见下），候选 `graded_qwen3-8b.jsonl.gz`，`calibration.json`、`predictions.*`、`oos_results.json` |
| 七个评审 | `judges/`：校准、预测、`e1_*`/`oos_*` 的 listwise 调用和 duel，`frozen_phase1.sha256` |
| 基线 | `baselines/`：pointwise `pw_*`、PRM `prm_*`、ORM `orm_*`、置信度 `conf_*`、prefill |
| 融合后验的确认实验（queue 31） | `confirm/`：`sets_qwen3-8b.jsonl` 共 1,586 组，其中 1,585 组五个评审都打了分；`direct_*`、`duels_*`、`pw_*_fresh`、`prm_*_fresh`、`orm_*_fresh`；候选 `graded_qwen3-8b.jsonl.gz`；`frozen_params.json`、`frozen.sha256`、`confirm_results.json`、`paper_confirm.json` |
| 诊断（附录） | `e2_position_label/`、`e3_readout/`、`e3v2_readout/`、`e4_mask_position/`、`e5_decoy/`、`e7_label_answer/`、`anchor/`、`carrier/`、`headroom/`、`attn*_qwen3-*.pkl.gz`（注意力捕获） |

每个子目录都有对应的预注册计划（`*_plan.md`）和报告（`report_*.md`）。

## 和服务器原件的差别

以下改动每个文件都记在 `CHANGES.tsv`，同时列出原件和导出版的 sha256。

1. **推理文本已去掉。** 推理模式文件（文件名含 `think` 或以 `selT` 开头）中，超过 10,000 字符的字符串字段（`gen` 或 `text`，即完整推理过程）已从每条记录删除，其余字段保持不变。涉及 13 个文件。因此 `e34_checks.py` 里按推理长度做的那项检查和探索性的 `q24_features.py` 无法用这里的数据复现，正文的数字不受影响。
2. **绝对路径已换成占位符。** 涉及 `judges/frozen_phase1.sha256`、`confirm/frozen.sha256`、`setsel/train_sets.jsonl.excluded.json` 三个文件，路径换成 `<server-home>/`、`<repo>/`，文件中的 digest 不变。
3. **大于 10 MB 的文件以 `.gz` 存放**（gzip，mtime 0）。用 `gunzip -k` 解压。

## 未导出的文件

- **完全相同的重复文件。** `oos/`、`confirm/` 下的 `cands_{aime_old,math_train}_qwen3-8b.jsonl` 与对应的 `graded_*` 文件去掉判分字段后逐条相同。`graded_{aime_old,math_train}_qwen3-8b.jsonl` 拼接起来与 `graded_qwen3-8b.jsonl` 逐字节相同（`oos/` 按 math_train、aime_old 的顺序拼接，`confirm/` 同样），分析脚本读的是后者。
- **模型检查点和隐藏状态特征**（`setsel/**/ckpt*/`、`anchor/feats_*/`、`setsel/late/feats.npy`）：约 2.6 GB。
- **锁文件、完成标记和生成过程中的临时缓存**（`*.lock`、`*.done`、`*.tmp.gen.jsonl`、`*.jsonl.gen.jsonl`）。

## 校验与使用

```
cd data/gonogo_out
find . -name "*.gz" -exec gunzip -k {} +
sha256sum -c ../MANIFEST.sha256
```

`MANIFEST.sha256` 记录的是每个文件解压后内容的 sha256。分析脚本（`supplement/code/`）默认从 `gonogo/out/` 读数据，使用前把 `gonogo_out/` 的内容复制到那里。
