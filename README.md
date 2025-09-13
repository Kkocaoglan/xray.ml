# xray-ml

## Hızlı Başlangıç (Colab, 1 hücre)
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/<senin-kullanici>/xray-ml.git /content/xray-ml
%cd /content/xray-ml
!bash scripts/quickstart_colab.sh          # sadece kurulum
# !bash scripts/quickstart_colab.sh --pretrain   # opsiyonel: MURA pretrain


