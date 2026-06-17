import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, PreTrainedTokenizer, PreTrainedModel
from threading import Thread


__all__ = ["terminal_chat"]


def terminal_chat(model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
    history = []

    print("\n--- 对话系统已就绪 (输入 'clear' 清空历史, 'exit' 退出) ---")

    while True:
        query = input("\nUser: ").strip()
        if not query:
            continue
        if query == "exit":
            break
        if query == "clear":
            history.clear()
            print("对话历史已清空")
            continue

        # 构建消息格式
        messages = history + [{"role": "user", "content": query}]

        # 应用 Qwen 的 Chat Template
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer([input_text], return_tensors="pt").to(model.device)

        # 2. 设置流式传输器
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        # 3. 在后台线程运行生成，否则会阻塞主线程导致无法流式打印
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        # 4. 实时打印
        print("\nAssistant: ", end="", flush=True)
        full_response = ""
        for new_text in streamer:
            print(new_text, end="", flush=True)
            full_response += new_text
        print("\n")

        # 更新历史记录
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": full_response})
