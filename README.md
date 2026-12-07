# ICML 2027 投稿：order-balanced duels 方法论文

正文 8 页，Impact Statement 在第 9 页，连附录共 47 页。论文已匿名（作者写作 Anonymous），但本仓库的所有者名不是匿名的。

## 编译

```
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

需要用到仓库根目录的 `icml2027.sty`、`icml2027.bst`、`algorithm.sty`、`algorithmic.sty`、`fancyhdr.sty` 和 `refs.bib`。`main.pdf` 是当前版本编译出来的结果。

## main.tex 是生成的，不要直接改

`method_rewrite/assemble.py` 负责拼出 `main.tex`，输入有四部分：

- `method_rewrite/main.before_method_2026-12-06.tex`：诊断版论文。旧正文的各节被挪进附录，没有删。
- `method_rewrite/new_front.tex`：摘要、引言、方法、实验、讨论、局限。
- `method_rewrite/new_app_*.tex`、`method_rewrite/moved_tab_ablation.tex`：附录。
- 表格行：由代码仓库里的 `gonogo/paper_*_tex.py` 打印，同样的脚本在 `supplement/code/` 里也有一份。

改论文时先改 `new_*.tex`，再运行 `python method_rewrite/assemble.py`，然后重新编译。脚本里写的是本机的绝对路径，`main.tex` 必须保持 CRLF。仓库的 `.gitattributes` 会按字节原样保存文件。

## 其他文件

- `figures/`：图，以及画图脚本 `make_figures.py`、`framework.py`、`carrier_data.py`。脚本从代码仓库读取实验结果。
- `data/`：原始实验输出（代码仓库的 `gonogo/out/`），包括各题池的 set、listwise 调用、duel、pointwise、PRM/ORM 分数和候选判分，以及导出脚本 `export_out.py`。导出了什么、改了什么，见 `data/README.md`。
- `supplement/`：给审稿人的匿名补充材料，包括预注册计划、冻结的校准文件和预测、实验与分析代码、报告，以及 `MANIFEST.sha256`。由 `method_rewrite/make_supplement.py` 生成，同时生成 `supplement.zip`，zip 不入库。
- 运行 `make_supplement.py` 需要 `method_rewrite/identifiers.local.txt`，每行一个禁止出现在补充材料里的个人标识。这个文件不入库，没有它脚本会报错。
