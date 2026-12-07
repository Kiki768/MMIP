# MMIP HW9：AI Agent

從零實作 ReAct AI Agent，分三個作業逐步擴充能力。所有程式碼與執行結果都在 [`main.ipynb`](main.ipynb)。

| 作業 | 主題 | 內容 |
|---|---|---|
| 作業一 | LLM AI Agent | 5 個 Function、2 個任務 × 2 種問法的 ReAct 測試、2 個 LLM × 3 種 Prompting 的比較 |
| 作業二 | 多模態 AI Agent | 11 個 Function（影像處理、Image Stitching、上網取圖、TTS、STT）、Cache、語音對話 |
| 作業三 | 更全能的 AI Agent | 2 個 Agent Skills、自行撰寫程式碼機制、以 Claude Code 測試 Skills、展開 ReAct 決策 |

## 使用的模型

全部在本機執行，不需要 API key：

- 主要 LLM：`Qwen/Qwen2.5-7B-Instruct`
- 第二個 LLM（作業一進階）：`Qwen/Qwen2.5-1.5B-Instruct`
- 語音轉文字：`openai/whisper-small`；文字轉語音：Google TTS（`gTTS`）

執行環境：Python 3.12、NVIDIA Tesla V100 32GB。7B 模型以 float16 載入，約需 16 GB 顯示記憶體。

## 資料夾結構

```
HW9/
├── main.ipynb              # 主要繳交檔（已執行，含所有輸出）
├── requirements.txt
├── skills/                 # 作業三的 Agent Skills
│   ├── photo-restoration/  #   老照片修復：SKILL.md + scripts/restore.py
│   └── image-collage/      #   圖片拼貼：SKILL.md + scripts/collage.py
└── workspace/              # Agent 的工作區
    ├── images/             #   下載的照片與各任務的處理結果
    ├── audio/              #   語音對話的 TTS 音檔
    └── generated_code/     #   Agent（agent_code_*.py）與 Claude Code（claude_vintage.py）自行撰寫的程式
```

## 執行方式

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

依序執行所有儲存格即可。第一次執行會從 Hugging Face 下載模型；作業二的取圖與天氣查詢需要網路。
