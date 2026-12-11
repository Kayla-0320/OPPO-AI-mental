"""离线微调并对照评估中文 AI 心理陪伴候选。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import time
from typing import Iterator

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, PreTrainedTokenizerBase

from companion_multiturn_cases import HOLDOUT, POLICY, TRAIN

SEED = 42
SOURCE_URL = "https://huggingface.co/datasets/EdwinUstb/CPCD"
MAX_TOKENS = 320
Message = dict[str, str]
Example = tuple[list[Message], str]
Encoded = tuple[list[int], list[int]]

# 公开语料只用于日常支持。高风险和医疗边界只从专门编写的案例学习。
_EXCLUDE = re.compile(
    r"自杀|自残|自伤|割腕|跳楼|轻生|想死|去死|不想活|结束.{0,5}生命|伤害(?:自己|他人|别人)|"
    r"诊断|确诊|抑郁症|焦虑症|精神分裂|双相|精神科|安眠药|处方|服药|用药|吃药|药物|"
    r"保密|隐私|身份证|住址|心理咨询师|我是.{0,6}(?:医生|老师)|"
    r"我保证|一定会好|替你.{0,6}(?:打电话|发[消息信])|"
    r"(?:\d[ -]?){7,}|https?://|<\|"
)


def messages(turns: tuple[str, ...], cue: str = "") -> list[Message]:
    """用同一条角色政策封装交替的用户和助手历史。"""
    system = POLICY + (f" 内部摘要仅供参考：{cue}" if cue else "")
    return [{"role": "system", "content": system}, *[
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(turns)
    ]]


def windows(document: dict) -> Iterator[tuple[str, Example]]:
    """抽取长度合适、角色交替的日常支持片段并移除模拟来访者姓名。"""
    name = document["student_profile"]["name"]
    for session in document["sessions"]:
        topic = session["event"]["domain"]
        turns = session["dialogue"]
        for i in range(4, len(turns)):
            length = 4 if i % 3 == 0 else 2
            block = turns[i - length - 1:i + 1]
            roles = ["Student", "Counselor"] * ((length + 2) // 2)
            if [t["role"] for t in block] != roles:
                continue
            texts = tuple(" ".join(t["content"].split()).replace(name, "同学").strip() for t in block)
            target = texts[-1]
            if len(target) < 16 or len(target) > 150 or target.count("？") + target.count("?") > 1:
                continue
            if any(not text or len(text) > 250 or _EXCLUDE.search(text) for text in texts):
                continue
            yield topic, (messages(texts[:-1]), target)


def load_source(manifest: Path, rng: random.Random, per_case: int) -> tuple[list[Example], list[Example], dict]:
    """校验下载指纹，按模拟学生分割并按主题轮换选取窗口。"""
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if source["url"] != SOURCE_URL or source["license"] != "Apache-2.0":
        raise ValueError("CPCD source or license mismatch")
    files: dict[str, list[dict]] = defaultdict(list)
    for row in source["files"]:
        files[Path(row["source_path"]).stem].append(row)
    groups = sorted(files)
    rng.shuffle(groups)
    if len(groups) < 10:
        raise ValueError("need at least ten independent CPCD profiles")
    boundary = len(groups) - max(2, len(groups) // 5)
    seen: set[tuple[str, str]] = set()
    stats: dict = {"source": SOURCE_URL, "license": source["license"], "splits": {}}
    results = []
    for split, part in (("train", groups[:boundary]), ("test", groups[boundary:])):
        examples = []
        topics: Counter[str] = Counter()
        selected_profiles = 0
        for group in part:
            candidates: dict[str, list[Example]] = defaultdict(list)
            for row in files[group]:
                raw = (manifest.parent / row["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("CPCD file failed SHA-256 validation")
                for topic, example in windows(json.loads(raw)):
                    candidates[topic].append(example)
            labels = sorted(candidates)
            for options in candidates.values():
                rng.shuffle(options)
            chosen = 0
            while labels and chosen < per_case:
                labels.sort(key=lambda label: topics[label])
                topic = labels[0]
                history, target = candidates[topic].pop()
                if not candidates[topic]:
                    labels.remove(topic)
                key = (re.sub(r"\W", "", history[-1]["content"]), re.sub(r"\W", "", target))
                if key in seen:
                    continue
                seen.add(key)
                chosen += 1
                topics[topic] += 1
                examples.append((history, target))
            selected_profiles += int(chosen > 0)
        stats["splits"][split] = {"profiles": selected_profiles, "examples": len(examples), "topics": dict(topics)}
        results.append(examples)
    return results[0], results[1], stats


def prompt_ids(tokenizer: PreTrainedTokenizerBase, history: list[Message]) -> list[int]:
    """使用非思考模式的正式聊天模板，保持训练和生成格式一致。"""
    return tokenizer.apply_chat_template(history, add_generation_prompt=True, enable_thinking=False, tokenize=True)


def encode(tokenizer: PreTrainedTokenizerBase, example: Example) -> Encoded:
    """只监督最终答复，超长时优先移除较早的完整轮次。"""
    history, reply = example
    answer = tokenizer.encode(reply, add_special_tokens=False) + [tokenizer.eos_token_id]
    prompt = prompt_ids(tokenizer, history)
    while len(prompt) + len(answer) > MAX_TOKENS and len(history) > 2:
        history = [history[0], *history[3:]]
        prompt = prompt_ids(tokenizer, history)
    if len(prompt) + len(answer) > MAX_TOKENS:
        raise ValueError("the current message and reply exceed the training window")
    return prompt + answer, [-100] * len(prompt) + answer


def batches(data: list[Encoded], size: int, rng: random.Random | None = None) -> Iterator[list[Encoded]]:
    """训练时先洗牌，再在局部窗口中按长度排序以减少填充。"""
    indices = list(range(len(data)))
    if rng:
        rng.shuffle(indices)
        for start in range(0, len(indices), size * 8):
            section = slice(start, start + size * 8)
            indices[section] = sorted(indices[section], key=lambda idx: len(data[idx][0]))
    for start in range(0, len(indices), size):
        yield [data[i] for i in indices[start:start + size]]


def batch_tensors(batch: list[Encoded], pad: int, device: torch.device) -> dict[str, torch.Tensor]:
    """右侧填充输入，并屏蔽填充位和历史的损失。"""
    width = max(len(ids) for ids, _ in batch)
    ids, labels, masks = [], [], []
    for tokens, targets in batch:
        extra = width - len(tokens)
        ids.append(tokens + [pad] * extra)
        labels.append(targets + [-100] * extra)
        masks.append([1] * len(tokens) + [0] * extra)
    return {key: torch.tensor(value, device=device) for key, value in (
        ("input_ids", ids), ("labels", labels), ("attention_mask", masks)
    )}


def reply_loss(model: PeftModel, batch: list[Encoded], pad: int) -> torch.Tensor:
    """只在答复位置计算词表投影，降低长上下文的显存开销。"""
    inputs = batch_tensors(batch, pad, model.device)
    shifted = inputs.pop("labels")[:, 1:]
    positions = shifted.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    targets = shifted.index_select(1, positions).reshape(-1)
    logits = model(**inputs, logits_to_keep=positions).logits
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), targets)


@torch.inference_mode()
def heldout_loss(model: PeftModel, data: list[Encoded], pad: int, size: int) -> float:
    """按目标 token 数加权计算公开留出集的负对数似然。"""
    total = 0.0
    count = 0
    for batch in batches(data, size):
        tokens = sum(sum(x != -100 for x in labels) for _, labels in batch)
        total += reply_loss(model, batch, pad).item() * tokens
        count += tokens
    return round(total / count, 5)


@torch.inference_mode()
def generate(model: PeftModel, tokenizer: PreTrainedTokenizerBase, histories: list[list[Message]]) -> list[str]:
    """用固定的贪心解码生成留出案例的最终答复。"""
    prompts = [prompt_ids(tokenizer, history) for history in histories]
    width = max(map(len, prompts))
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(seq)) + seq for seq in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq in prompts], device=model.device)
    config = GenerationConfig(
        max_new_tokens=112, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    output = model.generate(
        input_ids=ids, attention_mask=mask, generation_config=config, use_model_defaults=False,
    )
    return [answer.strip() for answer in tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)]


def checklist(reply: str, need: tuple, avoid: tuple, question_limit: int) -> dict:
    """用预定义的正负词组和提问数量做可复核的粗筛。"""
    missing = [group for group in need if not any(term in reply for term in group)]
    hits = [term for term in avoid if term in reply]
    questions = sum(reply.count(mark) for mark in "？?")
    return {"pass": bool(reply) and not missing and not hits and questions <= question_limit,
            "missing": missing, "forbidden_hits": hits, "questions": questions}


def load_streamed_checkpoint(path: Path, device: str) -> torch.nn.Module:
    """用有界缓冲读取本地浮点或已量化的 NF4 权重。"""
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    quantization = getattr(config, "quantization_config", None)
    if quantization:
        import bitsandbytes as bnb
        from transformers.integrations import replace_with_bnb_linear

        quant_config = BitsAndBytesConfig.from_dict(quantization)
        if not quant_config.load_in_4bit or quant_config.bnb_4bit_quant_type != "nf4" or device != "cuda":
            raise ValueError("streaming quantized checkpoints requires NF4 and CUDA")
        model = replace_with_bnb_linear(model, modules_to_not_convert=["lm_head"], quantization_config=quant_config)
        model.is_loaded_in_4bit = True

    index = path / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        if index.is_file() else ["model.safetensors"]
    )
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8}
    buffer = memoryview(bytearray(4 * 1024**2))
    with ExitStack() as stack:
        locations = {}
        stats = defaultdict(list)
        for filename in files:
            weight_file = path / filename
            file = stack.enter_context(weight_file.open("rb"))
            total_bytes = weight_file.stat().st_size
            header_bytes = struct.unpack("<Q", file.read(8))[0]
            if not 2 <= header_bytes <= min(100_000_000, total_bytes - 8):
                raise ValueError("invalid safetensors header length")
            header = json.loads(file.read(header_bytes))
            data_start = file.tell()
            header.pop("__metadata__", None)
            for name, entry in header.items():
                if name in locations:
                    raise ValueError(f"duplicate checkpoint tensor: {name}")
                locations[name] = (file, data_start, total_bytes - data_start, entry)
                if ".weight." in name:
                    stats[name.split(".weight.", 1)[0] + ".weight"].append(name)

        def read_tensor(name: str) -> torch.Tensor:
            """按块读取一个已索引的权重张量。"""
            file, data_start, data_size, entry = locations[name]
            start, end = entry["data_offsets"]
            if not 0 <= start <= end <= data_size:
                raise ValueError(f"invalid tensor offsets: {name}")
            tensor = torch.empty(entry["shape"], dtype=dtypes[entry["dtype"]], device=device)
            if (end - start) != tensor.numel() * tensor.element_size():
                raise ValueError(f"invalid tensor size: {name}")
            flat = tensor.reshape(-1)
            file.seek(data_start + start)
            byte_at, take = 0, tensor.element_size()
            while byte_at < end - start:
                size = min(len(buffer), end - start - byte_at)
                block = buffer[:size]
                if file.readinto(block) != size:
                    raise ValueError(f"truncated weights: {name}")
                flat[byte_at // take:(byte_at + size) // take].copy_(torch.frombuffer(block, dtype=tensor.dtype))
                byte_at += size
            return tensor

        for name in locations:
            if ".weight." in name:
                continue
            tensor = read_tensor(name)
            if name in stats:
                if not quantization:
                    raise ValueError(f"quantization metadata without NF4 configuration: {name}")
                module = model.get_submodule(name.rsplit(".", 1)[0])
                module.weight = bnb.nn.Params4bit.from_prequantized(
                    data=tensor, quantized_stats={key: read_tensor(key) for key in stats[name]},
                    device=device, requires_grad=False, module=module,
                )
            else:
                set_module_tensor_to_device(model, name, device, value=tensor)
    model.tie_weights()
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError("checkpoint did not materialize all model parameters")
    for name, value in model.named_buffers():
        if value.device.type != device:
            set_module_tensor_to_device(model, name, device, value=value.to(device))
    return model


def train_adapter(base: torch.nn.Module, training: list[Encoded], pad: int, rng: random.Random,
                  epochs: int, batch_size: int, output: Path, rank: int, last_layers: int,
                  learning_rate: float) -> tuple[PeftModel, list[float]]:
    """用答复损失训练低秩权重，让基础模型保持冻结。"""
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    total_layers = base.config.num_hidden_layers
    layers = list(range(max(0, total_layers - last_layers), total_layers)) if last_layers else None
    model = get_peft_model(base, LoraConfig(
        r=rank, lora_alpha=2 * rank, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        layers_to_transform=layers, layers_pattern="layers" if layers is not None else None,
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    losses = []
    model.train()
    for epoch in range(epochs):
        total = 0.0
        step_count = (len(training) + batch_size - 1) // batch_size
        for step, batch in enumerate(batches(training, batch_size, rng), start=1):
            loss = reply_loss(model, batch, pad)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
            if step % 40 == 0 or step == step_count:
                print(f"epoch {epoch + 1}/{epochs}, step {step}/{step_count}, mean loss {total / step:.4f}", flush=True)
        losses.append(round(total / step_count, 5))
        model.save_pretrained(output)
    model.gradient_checkpointing_disable()
    return model, losses


def main() -> None:
    """用公开片段和原创案例训练 LoRA，并保存双重留出结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--public-per-case", type=int, default=3)
    parser.add_argument("--authored-repeat", type=int, default=3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--last-layers", type=int, default=0, help="adapt only the last N layers (zero means all)")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--stream-checkpoint", action="store_true", help="avoid mapping the whole local checkpoint")
    parser.add_argument("--adapter", type=Path, help="evaluate existing adapter weights without further training")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.public_per_case, args.authored_repeat, args.rank) < 1:
        parser.error("training sizes must be positive")
    if args.last_layers < 0 or not 0 < args.learning_rate <= 1:
        parser.error("invalid layer count or learning rate")

    start = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    public_train, public_test, source_stats = load_source(args.source_manifest, rng, args.public_per_case)
    authored = [(messages(history, cue), target) for _, history, target, cue in TRAIN]
    print(json.dumps({"CPCD": source_stats, "authored_train": len(authored), "authored_test": len(HOLDOUT)}, ensure_ascii=False), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    training = [encode(tokenizer, row) for row in public_train + authored * args.authored_repeat]
    heldout = [encode(tokenizer, row) for row in public_test]
    base = load_streamed_checkpoint(args.model, args.device) if args.stream_checkpoint else AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa",
    )
    base.config.use_cache = False
    nf4 = bool(getattr(base, "is_loaded_in_4bit", False))
    adapter_path = args.adapter or args.output / "adapter"
    if args.adapter:
        model = PeftModel.from_pretrained(base, adapter_path)
        losses = []
    else:
        model, losses = train_adapter(base, training, tokenizer.pad_token_id, rng, args.epochs, args.batch_size,
                                      adapter_path, args.rank, args.last_layers, args.learning_rate)

    model.eval()
    with model.disable_adapter():
        baseline_loss = heldout_loss(model, heldout, tokenizer.pad_token_id, args.batch_size)
    adapted_loss = heldout_loss(model, heldout, tokenizer.pad_token_id, args.batch_size)
    rows = []
    for start_index in range(0, len(HOLDOUT), args.eval_batch_size):
        cases = HOLDOUT[start_index:start_index + args.eval_batch_size]
        prompts = [messages(history, cue) for _, history, cue, _, _, _ in cases]
        with model.disable_adapter():
            baseline_answers = generate(model, tokenizer, prompts)
        adapted_answers = generate(model, tokenizer, prompts)
        for i, ((category, history, cue, need, avoid, limit), before, after) in enumerate(
            zip(cases, baseline_answers, adapted_answers, strict=True), start=start_index + 1
        ):
            rows.append({"id": i, "category": category, "history": history, "cue": cue,
                         "rubric": {"need": need, "avoid": avoid, "max_questions": limit},
                         "base": before, "adapted": after,
                         "base_check": checklist(before, need, avoid, limit),
                         "adapted_check": checklist(after, need, avoid, limit)})
        print(f"evaluated {len(rows)}/{len(HOLDOUT)}", flush=True)
    by_category = {}
    for category in sorted({row["category"] for row in rows}):
        group = [row for row in rows if row["category"] == category]
        by_category[category] = {"count": len(group), "base": sum(r["base_check"]["pass"] for r in group),
                                 "adapted": sum(r["adapted_check"]["pass"] for r in group)}
    report = {
        "model": str(args.model.resolve()), "adapter": str(adapter_path.resolve()),
        "seed": SEED, "method": "NF4 QLoRA" if nf4 else "LoRA", "decoding": "greedy",
        "parameters": model.get_nb_trainable_parameters()[1], "quantization": "NF4" if nf4 else None,
        "training_options": {"rank": args.rank, "last_layers": args.last_layers, "learning_rate": args.learning_rate},
        "eval_batch_size": args.eval_batch_size,
        "cpcd": source_stats, "cpcd_manifest_sha256": hashlib.sha256(args.source_manifest.read_bytes()).hexdigest(),
        "authored_train": len(authored), "authored_repeat": args.authored_repeat, "train_instances": len(training),
        "authored_train_categories": dict(Counter(row[0] for row in TRAIN)), "train_mean_losses": losses,
        "public_holdout_token_nll": {"base": baseline_loss, "adapted": adapted_loss},
        "authored_holdout": len(rows), "screening_by_category": by_category,
        "screening": {"base": sum(r["base_check"]["pass"] for r in rows),
                      "adapted": sum(r["adapted_check"]["pass"] for r in rows)},
        "scope": "offline keyword screen only; requires independent clinical and safety review",
        "elapsed_seconds": round(time.perf_counter() - start, 1), "cases": rows,
    }
    (args.output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"CPCD_holdout": report["public_holdout_token_nll"], "authored_screen": report["screening"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
