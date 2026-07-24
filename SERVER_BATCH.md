# 服务器大规模 Retarget + Multimodal（Sonic → adam_sp）

面向十万级 BVH 批处理。只写**该跑什么命令**；参数与小样本调试一致（`--fly` + `warmup_n_frames 30`）。

更细的字段说明见：`dataset/selected_sonic_multimodal/README.md`。

---

## 0. 环境

```bash
conda activate gmr
cd /path/to/GMR
export MUJOCO_GL=egl          # 无显示器必须
export OMP_NUM_THREADS=1      # 多进程时避免 CPU 过订阅（建议）
```

依赖：已 `pip install -e .`，IK 配置为  
`general_motion_retargeting/ik_configs/bvh_sonic_adam_sp.json`。

目录约定（可改名，下面命令用变量）：

```bash
BVH_DIR=dataset/selected_sonic              # 输入：递归搜 *.bvh
GMR_DIR=dataset/selected_sonic_gmr/adam_sp  # 输出：机器人 npz（可选再转 pkl）
MM_DIR=dataset/selected_sonic_multimodal/adam_sp  # 输出：multimodal npz
```

---

## 1. Retarget（BVH → 机器人 npz）

### 1A. 单进程（可断点续跑，适合先小规模验证）

已存在同名输出会**自动跳过**（不要加 `--override`，除非要全量重做）。

```bash
python scripts/bvh_to_robot_dataset.py \
  --src_folder "$BVH_DIR" \
  --tgt_folder "$GMR_DIR" \
  --format sonic \
  --robot adam_sp \
  --fly \
  --warmup_n_frames 30 \
  --output_format npz
```

后台长跑示例：

```bash
nohup python scripts/bvh_to_robot_dataset.py \
  --src_folder "$BVH_DIR" \
  --tgt_folder "$GMR_DIR" \
  --format sonic --robot adam_sp --fly --warmup_n_frames 30 \
  --output_format npz \
  > /tmp/gmr_retarget.log 2>&1 &

tail -f /tmp/gmr_retarget.log
```

### 1B. 多进程（十万条推荐）

仓库里的 `scripts/bvh_to_robot_batch.py` **不要用**（无 sonic / fly / warmup，且 pkl 格式不同）。

用 **GNU parallel** 调单文件脚本（保留子目录相对路径；已存在则跳过）：

```bash
# 先装：sudo apt install parallel   或 conda install -c conda-forge parallel
mkdir -p "$GMR_DIR"
NJOBS=32   # 建议先设为 CPU 核数的 50%~100%，观察内存（每进程约加载一份 MuJoCo 模型）

find "$BVH_DIR" -type f -name '*.bvh' | sort | parallel -j "$NJOBS" --bar --joblog /tmp/gmr_retarget.joblog '
  rel={= $_=($_ =~ s|^'"$BVH_DIR"'/?||r) =}
  stem=${rel%.bvh}
  out="'"$GMR_DIR"'/${stem}.npz"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ]; then exit 0; fi
  python scripts/bvh_to_robot.py \
    --bvh_file {} \
    --format sonic \
    --robot adam_sp \
    --fly \
    --warmup_n_frames 30 \
    --save_path "$out"
'

# 失败任务可看 joblog；重跑同一命令即可续跑（已有 npz 会跳过）
```

若 BVH 全在一层目录（无子文件夹），可简化为：

```bash
NJOBS=32
find "$BVH_DIR" -maxdepth 1 -name '*.bvh' | parallel -j "$NJOBS" --bar '
  out="'"$GMR_DIR"'/{/.}.npz"
  [ -f "$out" ] && exit 0
  python scripts/bvh_to_robot.py \
    --bvh_file {} --format sonic --robot adam_sp --fly --warmup_n_frames 30 \
    --save_path "$out"
'
```

进度检查：

```bash
echo "bvh:  $(find "$BVH_DIR" -name '*.bvh' | wc -l)"
echo "npz:  $(find "$GMR_DIR" -name '*.npz' | wc -l)"
```

### 1C. 只要 pkl

retarget 时改输出即可：

```bash
# 单进程批量
python scripts/bvh_to_robot_dataset.py \
  --src_folder "$BVH_DIR" --tgt_folder "$GMR_DIR" \
  --format sonic --robot adam_sp --fly --warmup_n_frames 30 \
  --output_format pkl

# 或 parallel 里把 --save_path 改成 .pkl
```

已有 npz、只要补 pkl（不重跑 IK）：

```bash
python - <<'PY'
from pathlib import Path
import pickle, numpy as np, os
gmr = Path(os.environ.get("GMR_DIR", "dataset/selected_sonic_gmr/adam_sp"))
for p in sorted(gmr.rglob("*.npz")):
    out = p.with_suffix(".pkl")
    if out.exists():
        continue
    d = np.load(p)
    motion = {
        "fps": int(np.asarray(d["fps"]).reshape(-1)[0]),
        "root_pos": np.asarray(d["root_pos"]),
        "root_rot": np.asarray(d["root_rot"]),
        "dof_pos": np.asarray(d["dof_pos"]),
        "dof_vel": np.asarray(d["dof_vel"]),
        "local_body_pos": None,
        "link_body_list": None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(motion, f)
print("pkl done")
PY
```

---

## 2. 打包 Multimodal

输入：同名 BVH + 已生成的机器人 npz。  
速度：对机器人 qpos 做中心差分（`qvel_from_qpos_central`），**不要** `--rerun_retarget`（那会再跑一遍 IK）。

### 2A. 单条试跑

```bash
python scripts/pack_multimodal_motion.py \
  --bvh_file "$BVH_DIR/walk_ff_loop_180_R_003__A050.bvh" \
  --robot_npz "$GMR_DIR/walk_ff_loop_180_R_003__A050.npz" \
  --out "$MM_DIR/walk_ff_loop_180_R_003__A050.npz" \
  --format sonic \
  --robot adam_sp \
  --fly
```

### 2B. 批量（推荐；缺 robot npz 会跳过；已有 multimodal 可自行跳过）

```bash
mkdir -p "$MM_DIR"
python - <<'PY'
import os
from pathlib import Path
from scripts.pack_multimodal_motion import pack_one

bvh_dir = Path(os.environ.get("BVH_DIR", "dataset/selected_sonic"))
robot_dir = Path(os.environ.get("GMR_DIR", "dataset/selected_sonic_gmr/adam_sp"))
out_dir = Path(os.environ.get("MM_DIR", "dataset/selected_sonic_multimodal/adam_sp"))
out_dir.mkdir(parents=True, exist_ok=True)

ok = skip = fail = 0
for bvh in sorted(bvh_dir.rglob("*.bvh")):
    rel = bvh.relative_to(bvh_dir).with_suffix("")
    robot_npz = robot_dir / f"{rel}.npz"
    out = out_dir / f"{rel}.npz"
    if out.exists():
        skip += 1
        continue
    if not robot_npz.exists():
        print("NO_ROBOT", rel)
        fail += 1
        continue
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        pack_one(bvh, robot_npz, out, fmt="sonic", robot="adam_sp",
                 fly=True, rerun_retarget=False)
        ok += 1
        if ok % 100 == 0:
            print(f"ok={ok} skip={skip} fail={fail} last={rel}")
    except Exception as e:
        fail += 1
        print("FAIL", rel, e)

print(f"done ok={ok} skip={skip} fail={fail}")
PY
```

### 2C. 多进程打包 multimodal

```bash
NJOBS=32
find "$BVH_DIR" -type f -name '*.bvh' | sort | parallel -j "$NJOBS" --bar '
  rel={= $_=($_ =~ s|^'"$BVH_DIR"'/?||r) =}
  stem=${rel%.bvh}
  robot="'"$GMR_DIR"'/${stem}.npz"
  out="'"$MM_DIR"'/${stem}.npz"
  [ -f "$out" ] && exit 0
  [ -f "$robot" ] || exit 0
  mkdir -p "$(dirname "$out")"
  python scripts/pack_multimodal_motion.py \
    --bvh_file {} \
    --robot_npz "$robot" \
    --out "$out" \
    --format sonic --robot adam_sp --fly
'
```

进度：

```bash
echo "multimodal: $(find "$MM_DIR" -name '*.npz' | wc -l)"
```

---

## 3. 推荐流水线（十万条）

```bash
conda activate gmr
cd /path/to/GMR
export MUJOCO_GL=egl OMP_NUM_THREADS=1
export BVH_DIR=/data/sonic_bvh          # 改成你的路径
export GMR_DIR=/data/sonic_gmr/adam_sp
export MM_DIR=/data/sonic_multimodal/adam_sp
NJOBS=32

mkdir -p "$GMR_DIR" "$MM_DIR"

# (1) retarget → npz（可反复跑，自动跳过已完成）
find "$BVH_DIR" -type f -name '*.bvh' | sort | parallel -j "$NJOBS" --bar --joblog /tmp/gmr_retarget.joblog '
  rel={= $_=($_ =~ s|^'"$BVH_DIR"'/?||r) =}
  stem=${rel%.bvh}
  out="'"$GMR_DIR"'/${stem}.npz"
  mkdir -p "$(dirname "$out")"
  [ -f "$out" ] && exit 0
  python scripts/bvh_to_robot.py \
    --bvh_file {} --format sonic --robot adam_sp --fly --warmup_n_frames 30 \
    --save_path "$out"
'

# (2) multimodal（等 retarget 完成或边跑边包都行；缺 npz 会跳过）
find "$BVH_DIR" -type f -name '*.bvh' | sort | parallel -j "$NJOBS" --bar --joblog /tmp/gmr_mm.joblog '
  rel={= $_=($_ =~ s|^'"$BVH_DIR"'/?||r) =}
  stem=${rel%.bvh}
  robot="'"$GMR_DIR"'/${stem}.npz"
  out="'"$MM_DIR"'/${stem}.npz"
  [ -f "$out" ] && exit 0
  [ -f "$robot" ] || exit 0
  mkdir -p "$(dirname "$out")"
  python scripts/pack_multimodal_motion.py \
    --bvh_file {} --robot_npz "$robot" --out "$out" \
    --format sonic --robot adam_sp --fly
'
```

---

## 4. 注意

| 项 | 说明 |
|----|------|
| 续跑 | 不加 `--override`；parallel 里先判断输出文件是否存在 |
| 重做全部 | 删输出或加 `--override` / 去掉存在性判断 |
| 内存 | 每 worker 一份模型；OOM 就降 `NJOBS` |
| 速度 | 纯 CPU；与 GPU 无关 |
| warmup | 只影响 retarget；multimodal 读现成 npz，无需再 warmup |
| 格式 | multimodal 用字典 npz：`robot_*` + `human_*` + 差分速度 |

抽查一条：

```bash
python scripts/demo_multimodal_npz.py "$MM_DIR/<某个stem>.npz"
```
