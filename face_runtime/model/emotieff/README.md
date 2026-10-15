# EmotiEffLib expression model

- Model: `enet_b2_7.onnx`
- Source: https://github.com/sb-ai-lab/EmotiEffLib/tree/main/models/affectnet_emotions/onnx
- Library/model family: EmotiEffLib (formerly HSEmotion)
- License: Apache-2.0
- SHA256: `7863032D8C0C0BC259AA0DD7B8EBF6B607AF454E7A0EA82BE2B37767914ECD0F`
- Input: RGB float32 `[N, 3, 260, 260]`, ImageNet normalization
- Output order: Anger, Disgust, Fear, Happiness, Neutral, Sadness, Surprise

The runtime keeps these English labels and probabilities internally. The
face-only room `expression` field and preview use Chinese semantic values:
愤怒、厌恶、恐惧、高兴、中性、悲伤、惊讶.
