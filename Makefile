.PHONY: setup-gpu setup-cpu run check train

setup-gpu:
	python -m pip install -r requirements.txt
	bash scripts/install_torch_gpu.sh auto

setup-cpu:
	python -m pip install -r requirements.txt
	bash scripts/install_torch_gpu.sh cpu

check:
	python - <<'PY'
import torch, torchvision, platform
print("torch", torch.__version__, "tv", torchvision.__version__, "py", platform.python_version(), "cuda?", torch.cuda.is_available())
PY

run:
	MODEL_PATH=models/mura_d121_img320_auc0762_f1_val0748_20250913.pt python app.py

# train hedefi fine-tuning scripti eklenince güncellenecek
train:
	python train_ft.py


