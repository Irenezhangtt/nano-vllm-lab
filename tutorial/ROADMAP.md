# 全项目逐关实现路线

这是后续教学和验收清单，不表示以下优化已经完成。当前只落实第 0/1 关的 Mac 准备和原版控制面练习。之后每次教学会交付该关的具体代码差异、运行命令和实际结果，不用一份通用原理说明代替实现。

## 0. 机器与版本

1. Mac 记录系统、Python 和本仓库 commit。
2. ROG 确认 GPU 完整型号、显存、驱动、Windows/WSL2。
3. 选择兼容的 Python/PyTorch/CUDA/Triton/FlashAttention 组合，在 WSL2 内安装。
4. 分别测试 torch CUDA、Triton 最小 kernel、FlashAttention，再加载模型；不靠 `nvidia-smi` 一条命令宣布环境成功。

产物：环境 JSON、依赖锁定、模型 revision。Mac 不执行 NVIDIA GPU 验收。

## 1. 理解原版控制面（Mac）

具体命令见 [第一课](01-mac-first-lesson.md)。阅读顺序：

1. `sampling_params.py`：输出长度、采样参数。
2. `engine/sequence.py`：token、cached tokens、scheduled tokens、block table。
3. `engine/block_manager.py`：分配、哈希、引用计数、回收。
4. `engine/scheduler.py`：等待队列、运行队列、Prefill 优先、抢占。
5. `engine/llm_engine.py`：Scheduler → ModelRunner → postprocess 调用链。

验收：CPU 测试通过，能够解释缓存命中 256 而不是 448 的原因。

## 2. 正确性基线和测量工具（ROG 为主）

1. 固定 Qwen3-0.6B 权重 revision，先跑未优化原版；先 Eager，后原版 Graph。
2. 在 `Sequence` 或独立追踪表记录 submit、每次输出 token、finish 时间。token 时间必须在 GPU 计算与采样完成后记录。
3. 拓展 `LLMEngine.add_request/step`，能够获得请求 ID、进度和每个新输出 token；不能只在最终返回时计算 TTFT。
4. 新建统一 benchmark：固定随机 seed、输入/输出长度、warmup、活跃请求上限、offered concurrency、原始 JSON、环境元数据。
5. 加入 GPU kernel 时间和完整 Step wall time 两种测量；区分 TTFT、逐 token ITL、逐请求平均 TPOT。
6. 与同权重 Hugging Face dense forward 对照 logits；原版不允许 temperature=0，需先实现可开关 argmax 采样用于确定性对照，不能悄悄传入无效参数。

验收：已知 token 数的样本统计正确；warmup 不混入正式数据；原版结果可重复。没有这个基线，不继续宣称优化加速。

## 3. 自定义 BF16 Paged GQA Decode（ROG）

1. 在 `layers/attention.py` 加入可选后端，保留 FlashAttention 作对照，不覆盖掉唯一参考实现。
2. 新建 Triton Decode kernel：输入 Q、K/V pool、block table、context lengths，输出 attention result。
3. 明确形状：Q `[batch, query_heads, head_dim]`；KV `[physical_blocks, page_size, kv_heads, head_dim]`。
4. 物理地址由 `table[row, position // page_size]` 和 `position % page_size` 决定；query head 映射到共享的 KV head。
5. 实现 online softmax 的 running max、sum、weighted value；对最后一个 tile、无效 head 和无效 lane 加 mask。
6. 测试页表打乱、跨页、长度 1/15/16/17/255/256/257、GQA 比例、非整 tile、多个 batch；和 dense/FlashAttention 比较误差。
7. 检查寄存器、num_warps、tile 大小和低 batch 占用率，测量后再调优。

验收：实际 GPU kernel 结果正确，才接入完整 Qwen3。自己写内核不自动比 FlashAttention 快；没有收益也保留实测结论。

## 4. 完整 Prefix Cache 优化（Mac 元数据 + ROG 张量）

1. 给配置加入显式 Prefix 开关，在关闭时真正禁止 lookup/publish，不通过改变 Prompt 伪装消融。
2. 统一 `Config`、`Sequence.block_size`、Manager 和 kernel 的 page size。目标采用 16（或经过验证的其他兼容值），使 448 为完整页的整数倍。
3. 适配 Prefill 后端的小页读取：不能只删掉原版 `% 256 == 0` 的断言。必要时先做 paged gather 到连续 KV 的正确性参考，测量临时显存，再优化。
4. 保留父哈希链、完整块不可变、引用计数、LRU；加入 prefix hit/eviction 计数与并发共享测试。
5. 命中整段 Prompt 时保留最后一个 token 的计算以获得 logits，不能只复用 KV 后凭空采样。
6. 构造 512-token 输入、448-token 共享前缀、不同后缀。warmup 只共享前缀，不复用正式请求完整 Prompt。

验收：命中计数准确为 448；无前缀/冷缓存/暖缓存生成结果一致（允许经过审查的浮点误差）；LRU 不淘汰仍被引用的块；比较暖缓存 TTFT P50/P95。

## 5. Graph-safe 自定义 Decode（ROG）

1. 先比较自定义 kernel 的 Eager/Graph，避免同时改变 backend 和 Graph 无法归因。
2. 为 Batch Bucket=1/2/4/8 建立固定输入、position、slot、length、block table 与输出缓冲区，记录 Graph 私有池占用。
3. 填充 lane 使用 `slot=-1`、`length=0`；warmup/capture 不覆盖真实 KV。kernel 内不能依赖 Python 读取张量值、`.item()` 或数据相关形状分配。
4. 每轮只更新静态缓冲区、replay，并在输出下次覆盖前消费采样结果。
5. 测试请求动态加入/结束、Bucket 填充、页表变化、Prefix 命中、长短上下文切换与 EOS。
6. 分别实现并说明 kernel 上下文上界为 1024 和 full 的方案；超出上界必须安全回退。不能把“超过 1024 关闭 Graph”的阈值开关冒充静态 kernel 优化。

验收：GPU Eager/Graph 正确性对照；Batch=8 下报告 TPOT P50/P95、吞吐与内存。Graph 只减少它覆盖范围内的 dispatch/launch 开销。

## 6. Decode 优先 + Chunked Prefill 混合 Step（Mac 状态测试 + ROG）

1. 为 `Scheduler` 增加独立调度策略开关，保留原版 Prefill 优先作为 baseline。
2. 将一个 Step 改为两个分组：先挑 Decode，再从剩余 token budget 挑 Prefill chunks；Decode 用 Graph，Prefill 用 Eager，分组串行。
3. 分开维护计算完成 token 数与采样 token 数；部分 Prefill 不产生输出，最后一个 Prompt chunk 才产生首 token。
4. 同时约束活跃请求数、token budget、chunk size；给等待的部分 Prefill 公平机会。
5. 明确 KV 准入与抢占策略，测试空间不足、运行请求被抢占、部分 Prefill 持有块、取消、EOS、重复释放与执行失败。不能保留引用后让所有请求同时等待新块而死锁。
6. 设计长 Prompt 在已有 Decode 过程中到达的负载；用上游策略、Decode-first 无 chunk、Decode-first 有 chunk 分开消融。

验收：每 Step Decode 优先、预算不超、无丢请求/重复 token/块泄漏；active batch≤8，offered concurrency=32/64/128 时记录 TTFT P99、token ITL P99、吞吐和长请求等待。

## 7. FP8 KV 全路径（Mac 参考 + ROG）

1. 给配置加入独立 KV dtype 和纯 KV budget；修改 `ModelRunner.allocate_kv_cache` 的数据与 scale 容量计算，不能把模型权重改成 FP8 代替 KV 优化。
2. K/V 使用 E4M3FN；分别按 layer/token/KV-head 保存 FP32 scale。保存 scale 的内存必须计入预算。
3. CPU/PyTorch 参考路径先验证 scale 下限、零向量、大值、量化/反量化误差。
4. Triton KV 写入 kernel 在 GPU 上计算 scale、量化并写入目标物理 slot；无效 lane 不写入任何数据或 scale。
5. Decode kernel 按页表读取 FP8 与对应 scale，在内部反量化后参与注意力，不把完整上下文还原并写回显存。
6. 修改 Prefill 读取 FP8 历史前缀的路径，保证包含 cached prefix 和当前 chunk 的因果语义；不能只让 Decode 支持 FP8。
7. 重新验收 Prefix、Graph、混合调度与 FP8 的组合；Graph 中的 scale 地址也必须稳定。
8. 跑真实文本质量检查（logits/困惑度/任务输出），再比较同一纯 KV 预算下可容纳的 token 和无共享请求数。

公式：BF16 每 token = `2×layers×kv_heads×head_dim×2`；FP8 每 token = `2×layers×kv_heads×(head_dim+4)`。dim=128 时容量比例约 1.94，但这不是吞吐加速比。

验收：Qwen3 BF16/FP8 误差与质量报告、2048-token 输入的容量边界、TTFT P95、吞吐。图片中的 8896/17248 容量口径需要核对，不能改错字节公式去匹配。

## 8. 服务和最终消融

1. 在原 `LLMEngine` 外增加单 owner 的异步服务层；同一 GPU Engine 不能被多个请求线程同时无锁驱动。
2. 实现 completions/chat、SSE、队列上限、断开取消、错误清理、health、指标。
3. 客户端 TTFT 包含网络与流式解码，和引擎内部 TTFT 分开；文本 chunk 不等于 token，不能把 chunk gap 标为 TPOT。
4. 对各优化分别关闭/开启，每组至少三次，保存每次原始 JSON、命令、commit、模型 revision、环境、内存与功耗/温度条件。
5. 完成全部开关组合中的关键正确性检查，再形成优化前后报告。

最终矩阵至少包括：Prefix off/on；同 backend Eager/Graph；原版调度/混合调度；chunk size；Static1024/full；同预算 BF16/FP8；完整配置。所有实测数字从原始结果生成，不手填图片数字。

## 完成的定义

某项标记为“完成”必须同时具备：可审查代码、正确性检查、目标硬件成功运行和对应消融记录。只有 Python 测试通过，不能把 GPU 内核标成完成；只有理论容量比例，不能把质量与吞吐优化标成完成。
