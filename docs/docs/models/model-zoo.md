---
sidebar_position: 1
---

# Model Zoo
Model Zoo is a collection of pre-trained, state-of-the-art models.

## Local Configuration 
Marie uses several constant variables as default, and these can be leveraged in your local dev environment as well. For ease of use it is important to set up an environment variable called ```MARIE_DEFAULT_MOUNT``` which marie looks for to set the the python variable ```marie.constants.__default_mount_point__```. This will be the path to your local model_zoo and configs. If not set, your root directory will be concidered the  ```__default_mount_point__```.
```shell
export MARIE_DEFAULT_MOUNT=path/to/parent/directory/of/models_and_configs
```
Once you have this variable you can marie can utilize the marie constants explored in other sections.

```python
from marie.constants import __model_path__, __config_dir__
```

## TrOCR tokenizer assets

Extraction and classification workers that use TrOCR require two GPT-2 files in
`model_zoo/assets/gpt2/` under the Marie mount. Provision them alongside the
checkpoint before starting the worker. Workers already using the deployment
wrapper can reuse their existing files.

| Download | Save as | SHA-256 |
| --- | --- | --- |
| [vocab.json](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/vocab.json) | `encoder.json` | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |
| [merges.txt](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/merges.txt) | `vocab.bpe` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
