# raw

## mc4_validation/

Validation split of mC4, as referenced by
[vocabtrimmer/mc4_validation](https://huggingface.co/datasets/vocabtrimmer/mc4_validation).
That repo only ships a loading script; the shards themselves come from
`allenai/c4` (`multilingual/`, revision `1ddc917116b730e1859edef32896ec5c16be51d0`).

| dir | shards | approx. size (gz) |
|---|---:|---:|
| `en/` | 128 | ~4.0 GB |
| `zh/` | 2 | ~71 MB |

Format: gzip JSON lines, one document per line with keys `text`, `timestamp`, `url`.
License: ODC-BY (inherits from allenai/c4 / mC4).

Re-download (idempotent, resumes partial files):

```bash
src/tools/download_mc4_validation.sh data/raw/mc4_validation en:128 zh:2
```
