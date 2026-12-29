#!/usr/bin/env bash
# Downloads Unitree's G1 model and pretrained walking policy (BSD-3-Clause).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=third_party/unitree_rl_gym
[ -d "$DIR" ] || git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_rl_gym.git "$DIR"
git -C "$DIR" sparse-checkout set deploy/pre_train/g1 resources/robots/g1_description
git -C "$DIR" checkout -q 276801e46c5d433564f24658bac64f254b7d2d4b
echo "G1 assets ready in $DIR"
