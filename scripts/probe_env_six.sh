#!/bin/bash
free -g | head -2
echo ---
tmux ls 2>/dev/null
echo ---
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo ---
/mnt/data/yangsensen/envs/yangsensen/bin/python -c "import importlib.util; print('pyg', bool(importlib.util.find_spec('torch_geometric')))"
