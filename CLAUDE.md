# Event-Segment：ECOSNet（TPAMI 2025）复现

> **给谁看**：在这个仓库里工作的 Claude 会话（本机或服务器上），以及我自己。新会话先读完这份文件再动手。
>
> **维护规则（用户要求）**：每到重要节点，就更新第 11 节"进展记录"和受影响的章节。重要节点包括：环境搭好、数据就位、改了代码、训练开始或结束、评测出结果、发现新问题。写绝对日期，只记结论、数字和下一步，不贴大段日志。

## 1. 项目是什么

- **论文**：Lin Zhu et al., *Continuous-Time Object Segmentation Using High Temporal Resolution Event Camera*, IEEE TPAMI 47(2):807–824, 2025, DOI 10.1109/TPAMI.2024.3477591。PDF 在 `D:\桌面-D\EOS\`。
- **任务**：半监督的事件流目标分割。给定初始时刻的物体 mask，在后续事件流的任意时刻分割出完整物体。
- **方法 ECOSNet**：
  - RTEE：三层 ResLSTM（ConvLSTM + 残差 + GroupNorm），分两路，seg 路（Query/Key）和 ref 路（Value，输入 voxel + mask）。
  - CSFM：长时匹配（多头注意力）+ 短时 DeformConv 对齐。
  - STM 式分割头（soft aggregation）。
  - Loss：bootstrapped CE + dice。
- **代码来源**：官方仓库 https://github.com/BIT-Vision/ECOS（HEAD `2474a35`，2025-01-08，基于 TransVOS）。本仓库的第一个提交 `0c969fa` 和它逐字节一致，之后的改动见第 7 节。
- **本仓库**：remote `origin` = github.com/wangyong334/Event-Segment，分支 `master`。

## 2. 目录与位置（本机，2026-12-07）

```
D:\桌面-D\Event-Segment\        ← git 仓库根目录，在这里工作（VSCode 打开这个目录）
├─ CLAUDE.md
├─ train.py  inference.py  evaluate.py  config.py
├─ configs/                      eos.yaml / davis.yaml / local_smoke.yaml，用 --cfg 传入
├─ models/  datasets/  utils/
├─ data/                 (git 忽略) 解压好的数据，见第 4 节
├─ checkpoints_official/ (git 忽略) 官方权重 ECOS_EOS.pth、ECOS_DAVIS_Event.pth，各 406 MB
├─ outputs/              (git 忽略) 推理和评测结果：official_DAVIS（完整）、official_EOS_partial_local（40 个里只有 37 个完整）
├─ logs/                 (git 忽略) train.py 的默认输出目录
└─ 工具说明/             (git 忽略) 服务器直连说明.md、pool/gpupool使用说明.md
D:\桌面-D\EOS\                  ← 原始下载：论文 PDF、EOS.gz（10.0 GB）、Event-DAVIS.gz（3.9 GB）
```

- 两个 `.gz` 是唯一的原件，**不要删除或覆盖**。它们已经完整解压过（tar 退出码 0），说明文件完整。
- 往服务器传数据时，传这两个 `.gz`（14 GB）再在服务器上解压，比传解压后的 47 GB 快得多。
- `C:\Users\admin\Desktop\事件流小目标检测\事件级-分割\EOS\` 是最初误建在 C 盘的旧副本，已经放弃，用户会自己删除。不要再用它。
- **磁盘**（2026-12-07 解压后）：D 盘剩约 24 GB（已用 96%）。`ecos` 环境建在 C 盘，占 4.7 GB。

## 3. 怎么用（命令都在仓库根目录运行）

```bash
# 本机环境：conda 环境 ecos（C:\Users\admin\.conda\envs\ecos），Python 3.11 + torch 2.11.0+cu128
conda activate C:\Users\admin\.conda\envs\ecos
# 新机器：先按 requirements.txt 顶部的说明装 torch，再 pip install -r requirements.txt

# 本机冒烟训练：8 帧 clip，20 步，约 1 分钟
python train.py --cfg configs/local_smoke.yaml --exp_name smoke

# 按论文配置训练（20 帧 clip，40k 步，要约 13.4 GiB 显存，在服务器 4090 上跑）
python train.py --cfg configs/eos.yaml --exp_name eos_paper        # 输出在 logs/eos_paper-时间/

# 推理 + 评测
python inference.py --cfg configs/eos.yaml --checkpoint checkpoints_official/ECOS_EOS.pth --results outputs/official_EOS
python evaluate.py --root data/EventData --results outputs/official_EOS
```

- `--gpu` 现在是可选参数。**不传就不改 `CUDA_VISIBLE_DEVICES`**，在 gpupool 里必须不传。单卡机器上也不用传。
- `--cfg` 会读取 YAML 文件，覆盖 `config.py` 里的默认值；YAML 里只能写 `config.py` 里已有的键。
- `inference.py --imset` 可以指定只跑哪些视频，默认是 `event_test.txt`。传绝对路径时，列表文件可以放在 `data/` 之外。
- `inference.py` 不会覆盖已有的视频结果目录（`os.mkdir` 会报错）。每次推理都写到一个新的 `--results` 目录。
- `evaluate.py` 会把结果写成 `<results>/eval_summary.json` 和 `eval_per_object.csv`。
- **本机只能跑冒烟训练和短序列推理。** EOS 测试集里最长的 00147（368 帧）在 8 GB 显卡上跑到第 221 帧就显存不足（第 9 节）。完整推理请在服务器上跑。

## 4. 数据集

**已解压到 `data/`**：只解压了 `event_5`、`event_label_format`、`data.json` 和划分文件。

| 数据集 | 目录 | 序列数 | 帧数 | 大小 |
|---|---|---|---|---|
| EOS（真实数据） | `data/EventData` | 167 | 21327 | 36 GB |
| Event-DAVIS（v2e 仿真） | `data/davis_event` | 90 | 6118 | 11 GB |

**压缩包里还有、但没有解压的子目录**（EOS / Event-DAVIS 大小）：

| 子目录 | 内容 | 大小 | 什么时候需要 |
|---|---|---|---|
| `event_ori` | 原始事件 | 19.2 / 10.6 GB | 固定事件数、滑窗实验（Table IV/VIII、Fig. 11–13） |
| `e2vid_images` | E2VID 重建图 | 0.9 / 0.3 GB | 两阶段 baseline |
| `rgb_image`、`event_image` | APS 帧、事件图 | 各 5.8 / 1.7 GB | 不需要 |

**格式**：

- voxel 是 `.npy`，float32，形状 (5, 260, 346)，非零像素很稀疏。
- 标注是调色板 PNG，像素值 0..N 是物体 id。
- `data.json` 记录每个序列各子目录的文件列表，以及 `event_len`、`event_num`、`object_num`。

**划分**：和论文一致。

- EOS：训练 127 个序列 / 16786 帧；测试 40 个序列 / 4541 帧，其中相机运动 20 个（`event_camera_test.txt`）、物体运动 20 个（`event_object_test.txt`）。每个序列 52–519 帧，测试集最长 368 帧。
- Event-DAVIS：训练 60 个，测试 30 个。

**解压命令**（Git Bash）：

```bash
cd /d/桌面-D/EOS && tar --force-local -xzf EOS.gz -C <目标> --wildcards \
  'EventData/*/event_5/*' 'EventData/*/event_label_format/*' 'EventData/*.txt' 'EventData/data.json'
```

- 要先 `cd` 到压缩包所在目录、用相对路径，并加 `--force-local`。否则 tar 会把 `c:/...` 当成远程主机。
- EOS 解压约 3 分钟，Event-DAVIS 约 1 分钟。

## 5. 论文的目标数字

- **Table II（EOS，voxel 输入）**，Ours 的 J&F / J / F：
  - Overall **0.724** / 0.718 / 0.729
  - 相机运动 0.784 / 0.772 / 0.797
  - 物体运动 0.624 / 0.629 / 0.618
  - 最强 baseline 是 XMem，0.651。
- **Table III（Event-DAVIS）**：Ours **0.468** / 0.432 / 0.504，38.2 FPS（3090Ti）。
- **Table V（RTEE 消融，J&F）**：ResNet50+BN 0.506 · ConvLSTM+GN 0.703 · ResLSTM+BN 0.665 · ResLSTM+GN 0.724。
- **Table VI（CSFM 消融）**：只用 Short 0.629 · 只用 Long 0.701 · Long（Q/K 共享权重）+Short 0.678 · Long+Short 0.724。
- **Table VII（推理参考帧）**：首帧 0.666 · 前一帧 0.581 · 首帧+前一帧 0.698 · 每 5 帧 0.724（代码默认用这个）。
- **Table XII（预训练）**：Event-DAVIS 预训练后在 EOS 上微调 0.725；Event-YouTube 预训练后微调 0.733。Event-YouTube 没有公开。
- **训练设置**：
  - 论文写的：lr 2e-4 按 poly 降到 2e-5，batch 1，40k iter，每个样本 20 帧 clip，输入 384×384，不用预训练，3090Ti。
  - issue #1 里作者说随机种子是 1024。
  - 官方权重里记录的是 iter=40000，EOS 训练了 63 个 epoch、Event-DAVIS 134 个 epoch，和代码按"每个 epoch = 视频数×5 步"算出来的一致。

## 6. 代码结构

| 文件 | 作用 |
|---|---|
| `config.py` | 全部默认超参（就是论文配置）；`update_config_from_file` 用来读 YAML 覆盖 |
| `models/lstm_backbone.py`、`models/submodules.py` | RTEE；`ConvLSTM` 里的 `hidden + input_` 就是 ResLSTM 的残差 |
| `models/transformer.py` | CSFM：`LongAttention` 和 `ShortDeform`（DeformConv 在 `models/pdc.py`） |
| `models/segmentation.py` | 分割头和 soft aggregation |
| `models/ECOSNet.py` | 训练时的循环前向；参考帧取 [0, 随机一帧, t-1] |
| `datasets/dataset.py` | `DataTrain` 和 `DataTest` |
| `utils/losses.py` | bootstrapped CE + dice |
| `utils/utils.py` | 学习率调度 `LR_Manage`、`VideoWriter` |
| `inference.py` | 每帧输出一张调色板 PNG，标签 k 对应首帧真值里按 id 从小到大排的第 k 个物体 |
| `evaluate.py` | 新增，见第 7 节 |

## 7. 对官方代码的改动（2026-12-07，未提交）

1. **`--gpu` 改成可选**（`train.py`、`inference.py`）。原来默认 `'8'`，而且总会设置 `CUDA_VISIBLE_DEVICES`，和 gpupool 冲突；单卡机器上还会因为看不到 GPU 而退回 CPU。
2. **兼容新版 torchvision**：`datasets/transform.py:165-166` 的 `fillcolor=` 改成 `fill=`。torchvision ≥0.13 已经去掉 `fillcolor`，不改的话训练读数据时报 TypeError。
3. **训练到 `TRAIN.ITER` 步就停止，并保存最后一步的权重**（`train.py:181`）；`LR_Manage` 的步数也加了上限（`utils/utils.py:48`）。
   - 原代码按整 epoch 循环，实际会跑到 63×635 = 40005 步。
   - 从第 40002 步起，poly 公式的底数为负，学习率变成复数，AdamW 报 `RuntimeError`（已实测），进程以非 0 退出。
4. **numpy 2 兼容**：`np.Inf` 改成 `np.inf`。
5. **删掉没用到的 `spikingjelly` 导入**（`train.py`）；修复 `inference.py` 中 `--checkpoint` 传目录时 `ckp_list` 写错的问题。
6. **新增 `--cfg` 参数和 `configs/*.yaml`**，复用 `config.py` 里原来就有、但没被调用的 `update_config_from_file`。
7. **重写 `requirements.txt`**：原来的版本是给 Python 3.7 固定的，在 Python 3.11 上装不上；现在只列代码实际用到的包。
8. **新增 `evaluate.py`**（仓库原本没有评测脚本，issue #2）：
   - 按 DAVIS 2017 半监督协议：去掉首帧和最后一帧；先算每个物体的平均值，再对所有物体求平均；
   - F 的容差是对角线长度的 0.008 倍（向上取整）；
   - 自动按 `event_*_test.txt` 分子集统计。
   - 已验证：真值当预测得 1.000；F 值和 scikit-image 参考实现在 384 个样例上完全一致。
   - 论文没说明是否去掉最后一帧；`--keep-last` 可以把最后一帧也算进去。
9. **新增 `.gitignore`**。
10. **`inference.py` 新增 `--imset`**，可以只跑部分视频。
11. **`inference.py` 每 20 帧调用一次 `torch.cuda.empty_cache()`**，原因见第 9 节。它只释放没用到的缓存块，不影响输出；**加上后还没有实测过**。

## 8. 仍然存在的差异（没有改，会影响能否对上论文数字）

- a. **推理时的"前一帧"其实是旧帧**：推理只保留每 5 帧一个参考（`inference.py:126-127`），短时分支取的是子序列的最后一个（`models/transformer.py:94`），所以最多是 4 帧以前的。训练时用的是真正的 t-1。
- b. **训练和推理的参考 mask 不同**：训练时参考帧用 GT mask（`models/ECOSNet.py:90`），推理时用预测的 mask。
- c. **同一个 clip 里每帧的仿射增强各不相同**：`datasets/dataset.py:96` 没有把 `ret` 传回去，导致每帧随机参数都不一样。另外论文提到裁剪，代码里没有。
- d. **bootstrapping 没到位**：`utils/losses.py:46` 的 bootstrapping 区间是 20000→70000（照搬 XMem），只训练 40k 步时，top-p 最终只到约 0.66。
- e. **门控卷积核大小不同**：ConvLSTM 的门控卷积是 3×3（`models/submodules.py:162`），论文写的是 1×1。
- f. **加载权重不报错**：`models/load_model.py:19,55` 用 `strict=False`，键名对不上也不会报错。官方权重已检查过，和代码完全匹配。
- g. **测试集只读首帧 mask**：`DataTest` 只读第 0 帧的 mask（`datasets/dataset.py:177`），评测时 GT 由 `evaluate.py` 另外读取。
- h. **推理吃内存**：推理会把整段视频读进内存，384² 下每帧约 9.4 MB；`inference.py:44` 固定用 4 个 worker。内存不够被杀（退出码 137）时，把 worker 调少。
- i. **论文里没写的设置**：AdamW 的 weight decay 0.07，以及 5% 的线性 warmup。
- j. **仓库里没有的部分**：大部分消融的变体（ResNet50、ConvLSTM、只用 Long/Short、共享 Q/K）要自己改代码；BN/GN 可以用 `MODEL.NORM` 切换。固定事件数实验、各个对比方法、Event-YouTube 预训练也都没有。

## 9. 环境与硬件

**本机**：Win11，RTX 5060 Laptop，8 GB 显存（sm_120），内存 31 GB。

- RTX 50 系必须用 CUDA 12.8 版的 torch（≥2.7）。README 里写的 Python 3.7 + torch 1.8 跑不了。
- **`ecos` 环境**：2026-12-07 新建，在 `C:\Users\admin\.conda\envs\ecos`。装了 Python 3.11、torch 2.11.0+cu128、torchvision 0.26、numpy 2.4.6、opencv、tensorboard、easydict、pyyaml、colorlog。
- `evsnn` 等其他环境不要往里装包。

**显存实测**（fp32，batch 1，384²，一次完整的前向+反向）：

| clip 帧数 | 峰值显存 | 每步耗时 | 说明 |
|---|---|---|---|
| 20（论文配置） | 13.4 GiB | 78 s | 超出显存，溢出到系统内存 |
| 12 | 8.1 GiB | 20 s | 同样溢出 |
| 8 | 5.4 GiB | 约 1.1–1.5 s | 能放进显存 |

所以本机只做冒烟训练，以及短序列的推理和评测。

**本机推理长序列会显存不足**（2026-12-07 诊断）：

- 现象：EOS 00147（368 帧，1 个物体）每次都在第 216–221 帧报 `torch.AcceleratorError: CUDA error: out of memory`，出错位置是 `models/transformer.py:75` 的 `q @ k`。
- 诊断：实际分配的显存只有 0.68 GiB，但 PyTorch 缓存池（reserved）涨到了 20.96 GiB，而且大致按帧数的平方增长（第 100 帧 4.6 GiB，第 200 帧 16.7 GiB）。
- 原因：
  - 推理时每 5 帧多一个参考帧，注意力张量的尺寸一直在变，旧的缓存块复用不了。
  - Windows 驱动允许把显存超额借到系统内存，所以 PyTorch 一直没有回收缓存，直到 CUDA 内部真正申请失败。
  - 设置 `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` 没有用。
- 处理：在 `inference.py` 里定期调用 `empty_cache()`（第 7 节第 11 项），没有实测。在服务器上跑长序列时也要留意这个问题。

**服务器**：4×4090，每张 24 GB。

- 本机上的用法写在 `工具说明/`（只在本机，不进 git）。服务器上的任务池说明在 `~/gpupool/gpupool使用说明.md`。
- **只有用户在当前对话里要求时才连接服务器**，并严格按说明里的规则做：数据放数据盘、用 gpupool 排队、改代码前先说明。
- 加任务时不要传 `--gpu`。按论文配置训练约需 13.4 GiB，可以考虑 `--need 16`。

## 10. 结果记录

| 日期 | 实验 | 数据集 | J&F | J | F | 相机运动 J&F | 物体运动 J&F | 说明 |
|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | 官方权重，本机 | Event-DAVIS 测试集（30 个序列，61 个物体） | **0.468** | **0.432** | **0.504** | – | – | **和论文 Table III 完全一致**；26.4 FPS（RTX 5060 Laptop）；`outputs/official_DAVIS` |
| 2026-12-07 | 官方权重，本机 | EOS 测试集 | 未完成 | | | | | 00147 显存不足，00157、00166 没跑；37 个完整结果在 `outputs/official_EOS_partial_local`。完整评测在服务器上做 |

- Event-DAVIS 和论文完全一致，说明三件事：官方权重和现在的代码匹配；推理代码可信；`evaluate.py` 的协议（去掉首尾帧、按物体平均）就是作者用的。

## 11. 进展记录

- **2026-12-07**
  - 读完论文和全部代码；本地代码和官方仓库一致；核对了数据集大小和划分，确认压缩包完整。
  - 实测显存：8 GB 跑不了 20 帧 clip。
  - 在 C 盘做了第一次冒烟测试（训练→保存→加载→推理），整理出问题清单。
  - 项目搬到 `D:\桌面-D\Event-Segment`，git 一起迁移，提交历史完整。
  - 新建 `ecos` 环境；把两个数据集需要的部分解压到 `data/`。
  - 下载了官方权重：和代码完全匹配，能用 `weights_only=True` 安全加载。
  - 完成第 7 节的代码改动，写了 `evaluate.py` 并验证。
  - 用修复后的代码在 `ecos` 环境冒烟训练：不传 `--gpu`、2 个 worker，正好在第 20 步停下并保存。
  - 官方权重在 Event-DAVIS 上评测，结果和 Table III 完全一致（0.468 / 0.432 / 0.504）。
  - EOS 本机推理长序列显存不足，诊断见第 9 节。用户决定本机停在这里，完整实验到服务器上做。
  - 所有改动提交在 `repro-setup` 分支，已推送到 GitHub。`master` 仍然是官方原始代码 `0c969fa`。

## 12. 下一步（服务器）

1. 拉代码：`git clone https://github.com/wangyong334/Event-Segment.git -b repro-setup`，放到数据盘上（见 `~/gpupool` 说明和本机的 `工具说明/`）。
2. 传数据：把 `D:\桌面-D\EOS\` 里的 `EOS.gz`、`Event-DAVIS.gz` 传上去，在仓库下按第 4 节的命令解压到 `data/`。服务器上用 GNU tar，不需要 `--force-local`。
3. 建环境：4090 用 cu12x 版的 torch 即可，按 `requirements.txt` 安装。
4. 先跑官方权重的 EOS 完整推理和评测，确认能对上 Table II 的 0.724（顺便验证 `empty_cache` 的改动）。
5. 用 gpupool 按论文配置训练：`python train.py --cfg configs/eos.yaml --exp_name eos_paper`，不传 `--gpu`，`--need 16`，40k 步。训练完再用 `inference.py` 和 `evaluate.py` 和论文对比。
6. Event-DAVIS 同样用 `configs/davis.yaml` 训练和评测。

## 13. 工作约定

- 不要在用户没要求时 commit 或 push。
- 不要在用户没要求时连服务器。
- `D:\桌面-D\EOS\` 里的压缩包和 `data/` 里的原始数据只读；需要改划分文件时，在副本上改。
- 实验输出放 `outputs/` 或 `logs/`，每个实验用不同的名字，不要覆盖旧结果。
