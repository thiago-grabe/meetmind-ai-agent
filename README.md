# MeetMind AI Agent

An agentic reinforcement learning system that predicts successful conference meeting outcomes using SFT, agent trajectory generation, and Direct Preference Optimization (DPO).

## What It Does

This project builds an intelligent agent that:
1. Predicts the likelihood of successful meetings at a tech conference
2. Uses tools to gather contextual information about meeting participants
3. Generates reasoning traces that demonstrate agentic behavior
4. Gets aligned with human preferences through DPO training

The simulation models a conference networking assistant that helps organizers optimize networking by predicting which meetings will be productive based on participant profiles, timing, and context.

## Quick Start

```bash
# 1. Verify your environment
python test_setup.py

# 2. Train SFT model (Phase 1)
python starter_sft.py

# 3. Generate agent traces (Phase 2)
python starter_agentic_traces.py

# 4. Run DPO training (Phase 3)
python starter_agentic_rlft.py
```

## Requirements

### System Requirements
- Python 3.9+
- 16GB RAM minimum (32GB recommended)
- 20GB free disk space
- GPU with 8GB+ VRAM recommended (CPU works but slow)

### Dependencies

```bash
pip install torch>=2.0.0 transformers>=4.30.0 peft>=0.4.0 trl>=0.7.0 \
    datasets>=2.12.0 pandas>=1.5.0 numpy>=1.24.0 npcpy

# Optional: GPU acceleration
pip install accelerate bitsandbytes
```

### External Services

1. **HuggingFace**: Accept the [Gemma model license](https://huggingface.co/google/gemma-3-270m-it), then run `huggingface-cli login`

2. **Ollama**: Install from [ollama.com](https://ollama.com), then pull required models:
   ```bash
   ollama pull qwen3:0.6b
   ollama pull qwen3:1.7b
   ```

## Project Structure

```
meetmind-ai-agent/
├── data/
│   └── sft_training_data.csv    # Training data (2000 examples)
├── models/
│   └── sft_prediction_model_gemma_270m/  # SFT checkpoints
├── data_classes.py              # Domain objects & utilities
├── starter_sft.py               # Phase 1: SFT training
├── starter_agentic_traces.py    # Phase 2: Agent trace generation
├── starter_agentic_rlft.py      # Phase 3: DPO training
└── test_setup.py                # Environment verification
```

## Three-Phase Training Pipeline

### Phase 1: Supervised Fine-Tuning (SFT)
Trains a Gemma-270m model to predict meeting success probabilities using LoRA adapters.

**Input**: Meeting scenarios with participant descriptions
**Output**: `{"probability": 0.XX, "reason": "word"}`

### Phase 2: Agent Trace Generation
Runs 7 distinct agent personas through meeting scenarios, each using tools to gather information before making predictions.

**Tools available**:
- `predict_meeting_success_tool` - Uses the SFT model
- `extract_common_interests_and_topics` - Finds shared interests
- `assess_time_slot_fit_and_energy` - Evaluates timing fit
- `predict_follow_up_potential` - Predicts relationship potential

**Output**: CSV files with agent decisions, reasoning, and reward scores

### Phase 3: Direct Preference Optimization (DPO)
Creates preference pairs from high/low reward traces and trains a model to prefer better reasoning patterns.

**Output**: Aligned model adapter at `qwen3-dpo-adapter-v1/`

## Success Criteria

| Phase | Target |
|-------|--------|
| SFT | >65% accuracy, valid probability outputs |
| Traces | 50+ traces, 2-5 tools per trace, >60% accuracy |
| DPO | >70% accuracy, improved reasoning quality |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Out of Memory | Reduce `per_device_train_batch_size` to 1, increase `gradient_accumulation_steps` |
| SFT loss not decreasing | Increase learning rate to 3e-5, check data formatting |
| Agent makes random tool calls | Review system prompts, add stopping conditions |
| DPO training unstable | Increase `beta` to 0.3-0.5, decrease learning rate |

## Built With

- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Transformers](https://huggingface.co/transformers) - Pre-trained models
- [PEFT](https://huggingface.co/docs/peft) - Parameter-efficient fine-tuning
- [TRL](https://huggingface.co/docs/trl) - Transformer reinforcement learning
- [npcpy](https://github.com/anthropics/npcpy) - Agent framework
- [Ollama](https://ollama.com) - Local LLM inference
