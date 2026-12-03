"""Prepare deterministic PG-19 continuations and UltraChat assistant turns."""

from collections import Counter
import hashlib
from itertools import product
import random
import re

from data.dataset_manifest import example, supervision


def stable_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ordered_batches(rows, seed, batch_size=64):
    batch = []
    rng = random.Random(seed)
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            rng.shuffle(batch)
            yield from batch
            batch = []
    rng.shuffle(batch)
    yield from batch


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def book_id(book):
    source = str(book.get("book_id") or book.get("url") or book.get("id") or "")
    if not source:
        raise ValueError("PG-19 record lacks a stable book ID")
    match = re.search(r"(?:/ebooks/|/files/|pg)(\d+)(?:\D|$)", source, re.IGNORECASE)
    return f"gutenberg:{int(match[1])}" if match else source


def book_windows(tokenizer, tokens, cells, remaining, maximum):
    offset = 0
    for _ in range(maximum):
        for context, size in cells:
            if not remaining[context, size]:
                continue
            for start in range(offset, min(offset + 32, len(tokens) - context - size + 1)):
                boundary = start + context
                end = boundary + size
                prompt = decode(tokenizer, tokens[start:boundary])
                text = decode(tokenizer, tokens[boundary:end])
                if (tokenizer.encode(prompt, add_special_tokens=False) != tokens[start:boundary]
                        or tokenizer.encode(prompt + text, add_special_tokens=False) != tokens[start:end]):
                    continue
                yield start, prompt, text, context, tokens[boundary:end]
                offset = end
                break
            else:
                continue
            break
        else:
            return


def pg19_rows(tokenizer, source, settings, counts, limit):
    cells = [(context, response) for context, response in
             product(settings["context_lengths"], settings["response_lengths"])
             if context + response <= limit]
    if not cells or set(settings["context_lengths"]) != {cell[0] for cell in cells}:
        raise ValueError("Every requested PG-19 context length needs a feasible continuation")
    seed = settings["seed"]
    for split, count in counts.items():
        if not count:
            continue
        # Interleave context lengths before restacking the continuation lengths.
        cells = sorted(cells, key=lambda cell: (cell[1], cell[0]))
        remaining = Counter(cells[index % len(cells)] for index in range(count))
        seen = set()
        for book in ordered_batches(source(split), seed, batch_size=16):
            group = book_id(book)
            if group in seen:
                continue
            seen.add(group)
            tokens = tokenizer.encode(book["text"], add_special_tokens=False)
            for start, prompt, reference, context, response in book_windows(
                    tokenizer, tokens, cells, remaining, settings["max_examples_per_book"]):
                yield example(
                    "pg19", split, group, f"pg19-{stable_hash(group)[:20]}-{start}-{context}-{len(response)}",
                    "continuation", prompt, reference, context, response, seed, "raw_text",
                    source_split=split, book_token_start=start,
                    book_token_boundary=start + context, book_token_end=start + context + len(response),
                    generation_budget=settings["generation_budget"],
                )
                remaining[context, len(response)] -= 1
            if not any(remaining.values()):
                break
        if any(remaining.values()):
            raise ValueError(f"PG-19 {split} lacks enough eligible windows: {dict(+remaining)}")


def conversation_key(conversation):
    messages = conversation.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return None
    first_index = int(messages[0].get("role") == "system")
    if len(messages) <= first_index or not isinstance(messages[first_index], dict):
        return None
    first = messages[first_index].get("content")
    if not isinstance(first, str) or not first.strip():
        return None
    return stable_hash(" ".join(first.casefold().split()))


def assistant_turns(tokenizer, conversation, limit, context_ranges, response_caps):
    messages = conversation["messages"]
    body_start = int(messages[0].get("role") == "system")
    roles = ("user", "assistant")
    if (len(messages) <= body_start or (len(messages) - body_start) % 2
            or any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
                   or not m["content"].strip() for m in messages)
            or any(m.get("role") != roles[i % 2] for i, m in enumerate(messages[body_start:]))):
        return
    if any(token in m["content"] for token in tokenizer.all_special_tokens for m in messages):
        return
    special_ids = set(tokenizer.all_special_ids)
    for turn in range(body_start + 1, len(messages), 2):
        reference = messages[turn]["content"]
        try:
            prompt = tokenizer.apply_chat_template(messages[:turn], tokenize=False, add_generation_prompt=True)
            context_ids = tokenizer.encode(prompt, add_special_tokens=False)
            context = len(context_ids)
            bucket = next((i for i, (lo, hi) in enumerate(context_ranges) if lo <= context <= hi), None)
            if bucket is None:
                continue
            response = supervision(tokenizer, prompt, reference, context_ids)
        except ValueError:
            continue
        cap = next((cap for cap in response_caps if len(response) <= cap), None)
        if (cap is not None and context + len(response) <= limit
                and not special_ids.intersection(response)):
            yield bucket, turn, prompt, reference, context, response, cap


def ultrachat_rows(tokenizer, source, settings, counts, limit):
    seed = settings["seed"]
    evaluation = {"validation": set(), "test": set()}
    heldout = set()
    heldout_ids = set()
    for index, conversation in enumerate(source("test_sft")):
        key = conversation_key(conversation)
        original = conversation.get("prompt_id")
        if key is not None and key not in heldout and original not in heldout_ids:
            split = ("validation", "test")[int(stable_hash(f"{seed}:{key}"), 16) % 2]
            evaluation[split].add(index)
        if key is not None:
            heldout.add(key)
        if original:
            heldout_ids.add(original)
    for split, count in counts.items():
        if not count:
            continue
        train = split == "train"
        upstream = "train_sft" if train else "test_sft"
        candidates = source(upstream)
        if not train:
            candidates = (row for index, row in enumerate(candidates) if index in evaluation[split])
        bucket_count = len(settings["context_ranges"])
        remaining = Counter(i % bucket_count for i in range(count))
        seen = set()
        seen_ids = set()
        for conversation in ordered_batches(candidates, seed, batch_size=256):
            group = conversation_key(conversation)
            original = conversation.get("prompt_id")
            if (group is None or group in seen or original in seen_ids
                    or (train and (group in heldout or original in heldout_ids))):
                continue
            options = [turn for turn in assistant_turns(
                tokenizer, conversation, limit, settings["context_ranges"], settings["response_caps"],
            ) if remaining[turn[0]]]
            if not options:
                continue
            bucket, turn, prompt, reference, context, response, cap = min(
                options, key=lambda candidate: (-remaining[candidate[0]], candidate[1]),
            )
            seen.add(group)
            if original:
                seen_ids.add(original)
            yield example(
                "ultrachat", split, group, f"ultrachat-{group[:24]}-{turn}",
                "conversation", prompt, reference, context, response, seed, "chat_formatted",
                source_id=original or group, source_split=upstream, assistant_message_index=turn,
                context_bucket=settings["context_ranges"][bucket], response_cap=cap,
                generation_budget=settings["generation_budget"],
            )
            remaining[bucket] -= 1
            if not any(remaining.values()):
                break
        if any(remaining.values()):
            raise ValueError(f"UltraChat {split} lacks enough eligible conversations by input bucket: {dict(+remaining)}")
