# 源码方式构建 BSA vendor 包

当预编 OPP 与目标 CANN/arch 不匹配时，从源码打补丁、重建自定义 BSA 核。

## 前置
- CANN 9.1.0（`source /usr/local/Ascend/cann-9.1.0/set_env.sh`）
- ops-transformer 源码树（`attention/block_sparse_attention/`）
- 目标 SOC：A3=`ascend910_93`，A2=`ascend910b`

## 步骤

```bash
# 0) 取源码（基线 = chenhan825/ops-transformer-BSA64 @ b11ec6977，原厂 attention/block_sparse_attention/）
git clone <ops-transformer-BSA64> && cd ops-transformer-BSA64

# 1) 打两个源码补丁
git apply mindiesd_head_major_task_order.patch     # head-major 任务分配
git apply mindiesd_bsa64_gather_fix.patch          # 64 块 tiling 放行 + QK L1 offset 修复

# 2) 构建（示例：A2 + head64）
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH       # 保证 python3 可用且含 packaging 等
bash build.sh --pkg --soc=ascend910b --ops=block_sparse_attention \
     --vendor_name=bsa64head -j16 -O3
# 产物：build_out/cann-ops-transformer-bsa64head_linux-aarch64.run

# 3) 解出自解压包里的 vendor
.../cann-ops-transformer-bsa64head_linux-aarch64.run --noexec --extract=/tmp/bsa64head_a2

# 4) 安装（同预编方式）
bash install_custom_bsa_e2e.sh \
     /tmp/bsa64head_a2/packages/vendors/bsa64head_transformer
```

> A3 版把 `--soc=ascend910b` 换成 `--soc=ascend910_93`。head128 只打
> `mindiesd_head_major_task_order.patch`（块大小仍 128），产物 vendor 名可用 `bsahead128`。

## 备注（构建排障）
- `python3` 必须是带 `packaging` 的解释器（CANN set_env 后可能被覆盖），必要时 `export PATH=/usr/local/python3.12.13/bin:$PATH`。
- 若第三方依赖（abseil/protobuf）下载被代理 TLS 拦截，`curl -k` 手动下载到 `third_party/` 对应目录。

## 交付对应
- 本归档 `prebuilt_A3_head64/bsa64head_64.tar.gz`(A3,64)、`prebuilt_A3_head128/bsa_headmajor_128.tar.gz`(A3,128)、
  `prebuilt_A2_head64/bsa64head_64_a2.tar.gz`(A2,64) 即由上述流程构建打包。
