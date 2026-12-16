# FloodVision CUDA build
#   make cuda   -> build/floodvision_cuda  (needs nvcc + NVIDIA GPU to run)
#   make cpu    -> build/floodvision_cpu   (CPU reference only, any machine)
#   make run    -> dashboard on http://localhost:8000
#   make bench  -> scaling benchmark (results/benchmark.csv + chart)
#   make test   -> correctness tests

NVCC ?= nvcc
# Common lab GPUs: GTX 10xx sm_61, RTX 20xx/T4 sm_75, RTX 30xx sm_86, RTX 40xx sm_89.
# Override if needed, e.g.  make cuda ARCH=sm_86
ARCH ?= sm_75

all: cpu

build:
	mkdir -p build

cuda: build
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) cuda/floodvision.cu -o build/floodvision_cuda
	@echo "Built build/floodvision_cuda (arch $(ARCH))"

cpu: build
	g++ -O3 -std=c++17 -Wall -Wextra -x c++ cuda/floodvision.cu -o build/floodvision_cpu
	@echo "Built build/floodvision_cpu"

run:
	python3 backend/server.py --port 8000

bench:
	python3 tools/benchmark.py

train:
	python3 tools/generate_dataset.py
	python3 tools/train_model.py

test:
	python3 -m pytest tests/ -q || python3 tests/test_pipeline.py

clean:
	rm -rf build
