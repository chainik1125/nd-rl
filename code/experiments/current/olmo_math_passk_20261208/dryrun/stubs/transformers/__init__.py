"""FAKE transformers for the dry run: AutoTokenizer only.

One token = one character (ord); the chat template is the rendering of olmo_thinker for one user
turn (default system turn + user turn + "<|im_start|>assistant\n<think>")."""

import os

__version__ = "0.0.0+fake"


class _Tok:
    pad_token_id = None

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        chat_template=None,
    ):
        assert (
            len(messages) == 1
            and messages[0]["role"] == "user"
            and add_generation_prompt
            and chat_template
        )
        s = (
            "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n"
            + messages[0]["content"]
            + "<|im_end|>\n<|im_start|>assistant\n<think>"
        )
        return [ord(c) for c in s] if tokenize else s

    def decode(self, ids, skip_special_tokens=False, **kw):
        return "".join(map(chr, ids))


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path, **kw):
        if not os.path.isfile(os.path.join(path, "tokenizer.json")):
            raise FileNotFoundError(f"fake transformers: no tokenizer.json in {path}")
        return _Tok()
