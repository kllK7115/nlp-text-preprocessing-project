# NLP Text Preprocessing Project

**Project by Khalid**

A runnable Python project demonstrating Arabic normalization, task-aware text substitution, and vocabulary fitting without train/test leakage.

## What happens to unseen words?

Fit the word vocabulary on three training documents. Reserve ID **0** for unknown words. Encode the five test tokens with the frozen vocabulary:

| Test token | Word ID | Out of vocabulary |
| --- | ---: | --- |
| new | 0 | Yes |
| models | 5 | No |
| process | 0 | Yes |
| multilingual | 0 | Yes |
| text | 9 | No |

Three of five test tokens are out of vocabulary. Adding them before evaluation would hide that failure by using information from the test set. A small character-based byte-pair encoding (BPE) demonstration learns merges from the same training text. It can represent a new word such as `textdata` with known pieces. Characters missing from training still use `<UNK>` in this implementation.

## Preprocessing depends on the task

- **Routing:** Preserve and extract order IDs using a regular expression.
- **Privacy export:** Replace matching email addresses and order IDs with placeholders in a generated support message. This narrow demonstration is not a general-purpose redaction system.
- **Arabic matching:** Normalize selected alef and ya variants, remove diacritics and tatweel, and collapse whitespace. Preserve the original text when the spelling or diacritics carry meaning.

## Run the project

Python 3 is sufficient. No third-party libraries are required.

```bash
python preprocess.py
```

The script writes [results/demonstration.json](results/demonstration.json). The word IDs were reproduced from the visible examples in the supplied PDF. The normalization, substitution, and BPE demos are new implementations because the relevant notebook cells were collapsed in the PDF.

[Subword units and byte-pair encoding](https://aclanthology.org/P16-1162/)
