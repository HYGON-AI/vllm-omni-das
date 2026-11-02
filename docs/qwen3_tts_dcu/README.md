# Qwen3-TTS DCU bw151 配置指南

本文档说明 Qwen3-TTS 在 DCU `bw151` 上的推荐部署配置，包括不同模型对应的
YAML 文件、推荐环境变量和启动命令。以下路径以 vLLM-Omni 0.21 仓库为准。

## 优化递进关系

本文档中的 0.21 Qwen3-TTS 优化是递进关系，后一个阶段默认包含前一个阶段的能力：

```text
0.21 baseline
  -> 0.21 bw151 YAML
  -> 0.21 bw151 YAML + HIP top-k sampler
  -> 0.21 bw151 YAML + HIP top-k sampler + stream-only 阶梯 chunk
```

各阶段含义如下：

| 阶段 | 含义 |
|---|---|
| `0.21 bw151 YAML` | 在 0.21 基础上使用 DCU bw151 分场景 YAML。 |
| `0.21 + HIP sampler` | 在 `0.21 bw151 YAML` 基础上开启 HIP top-k sampler。 |
| `0.21 + stream chunk` | 在 `0.21 bw151 YAML + HIP sampler` 基础上增加 stream-only 阶梯式 chunk。 |

其中 `stream-only 阶梯 chunk` 只对 stream 请求生效；non-stream 请求继续走
`codec_chunk_frames=150` 的大 chunk 路径。因此最终推荐配置不是单独只开
stream chunk，而是 `bw151 YAML + HIP sampler + stream-only 阶梯 chunk` 的组合。

## 配置文件位置

本文档中的命令示例使用以下变量表示安装目录和模型目录。实际部署时请按客户环境替换：

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS
```

场景级 YAML 位于：

```text
${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/
```

高并发双卡配置位于：

```text
${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_high_concurrency.yaml
```

`bw151` 场景级 YAML 是单卡配置；`qwen3_tts_high_concurrency.yaml` 用于
Stage0/Stage1 拆到两张卡的高并发场景，两者不是同一测试口径。

## 模型与 YAML 对应关系

| 场景 | 模型路径 | YAML |
|---|---|---|
| `0.6B Base` | `${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-0.6B-Base` | `qwen3_tts_0_6b_base.yaml` |
| `1.7B Base` | `${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-Base` | `qwen3_tts_1_7b_base.yaml` |
| `0.6B CustomVoice` | `${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `qwen3_tts_0_6b_customvoice.yaml` |
| `1.7B CustomVoice` | `${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `qwen3_tts_1_7b_customvoice.yaml` |
| `1.7B VoiceDesign` | `${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `qwen3_tts_1_7b_voicedesign.yaml` |

这些 YAML 使用共同的 Code2Wav/stream 配置：

```text
codec_chunk_frames=150
codec_left_context_frames=72
initial_codec_chunk_frames=1
codec_chunk_schedule_frames=[2, 8, 32, 150]
decode_enable_tf32=true
subtalker_sampling_params.do_sample=true
```

Base 场景不设置 `distributed_executor_backend`；CustomVoice 和 VoiceDesign 场景在
两个 stage 上设置 `distributed_executor_backend=mp`。

## 推荐环境变量

所有场景均建议开启 HIP top-k sampler：

```bash
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
```

当前推荐的 TorchInductor 环境变量如下：

| 场景 | 环境变量 |
|---|---|
| `0.6B Base` | `TORCHINDUCTOR_MAX_AUTOTUNE=1` |
| `1.7B Base` | `TORCHINDUCTOR_MAX_AUTOTUNE=1` |
| `0.6B CustomVoice` | `TORCHINDUCTOR_MAX_AUTOTUNE=1` |
| `1.7B CustomVoice` | `TORCHINDUCTOR_MAX_AUTOTUNE=1` + `TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1` |
| `1.7B VoiceDesign` | `TORCHINDUCTOR_MAX_AUTOTUNE=1` |

## 常规单卡 bw151 启动方式

常规低并发和客户标准 benchmark 使用场景级 `bw151` YAML。每次启动一个模型服务，
stream 和 non-stream 请求共用同一个 server。

启动前先进入仓库目录，并按需要选择一张 DCU：

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1
```

`1.7B CustomVoice` 额外增加：

```bash
export TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1
```

启动命令模板：

```bash
vllm-omni serve <MODEL_PATH> \
  --deploy-config <YAML_PATH> \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

各场景完整启动命令如下。

### 0.6B Base

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-0.6B-Base" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/qwen3_tts_0_6b_base.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

### 1.7B Base

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-Base" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/qwen3_tts_1_7b_base.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

### 0.6B CustomVoice

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-0.6B-CustomVoice" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/qwen3_tts_0_6b_customvoice.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

### 1.7B CustomVoice

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1
export TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-CustomVoice" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/qwen3_tts_1_7b_customvoice.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

### 1.7B VoiceDesign

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1
export TORCHINDUCTOR_MAX_AUTOTUNE=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-VoiceDesign" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_dcu/bw151/qwen3_tts_1_7b_voicedesign.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

服务启动后可用健康检查确认：

```bash
curl http://127.0.0.1:8001/health
```

正常返回 HTTP 200 后，再启动 benchmark/client 请求。

## stream 与 non-stream

stream 和 non-stream 使用同一份 YAML，不需要拆成两套配置。

服务层会把 OpenAI request 中的 `request.stream` 传入 Qwen3-TTS stage processor。
stage processor 中 `is_stream_request` 的默认值为 `True`，用于兼容未携带
`stream` 标记的旧请求；如果请求显式为 non-stream，则会设置为 `False`。

当 `is_stream_request=True` 时，启用阶梯式 chunk：

```text
initial_codec_chunk_frames=1
codec_chunk_schedule_frames=[2, 8, 32, 150]
```

当 `is_stream_request=False` 时，代码会禁用小首包和阶梯式 chunk，回到稳定的
`codec_chunk_frames=150` 路径，避免 non-stream E2E 被 stream 首包策略影响。

## 高并发 YAML

`qwen3_tts_high_concurrency.yaml` 用于高并发双卡场景。该配置把 Stage0 talker 和
Stage1 Code2Wav 分到不同 GPU，适合持续高并发吞吐测试。它和单卡 `bw151` YAML
不是同一性能口径，性能数据需要分开记录。

高并发 YAML 内部使用 `devices: "0"` 和 `devices: "1"`。实际使用哪两张物理 DCU，
由 `HIP_VISIBLE_DEVICES` 决定。例如 `HIP_VISIBLE_DEVICES=7,5` 表示 YAML 中的
逻辑 `0/1` 分别对应物理卡 `7/5`。

启动示例：`1.7B Base` 双卡高并发

```bash
export VLLM_OMNI_HOME=/path/to/vllm-omni-0.21
export QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS

cd "${VLLM_OMNI_HOME}"

export HIP_VISIBLE_DEVICES=7,5
export QWEN3_TTS_USE_HIP_TOPK_SAMPLER=1

vllm-omni serve "${QWEN3_TTS_MODEL_ROOT}/Qwen3-TTS-12Hz-1.7B-Base" \
  --deploy-config "${VLLM_OMNI_HOME}/vllm_omni/deploy/qwen3_tts_high_concurrency.yaml" \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --omni
```

服务启动后同样使用：

```bash
curl http://127.0.0.1:8001/health
```

高并发配置更适合持续高并发吞吐测试；如果目标是普通单卡 `bw151` 口径，请使用上面的
场景级 YAML。
