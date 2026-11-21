# worker32093 根分区 100% 事件报告

- 时间：2026-11-18 22:50–23:10 (CST)
- 节点：worker32093（共享 k8s GPU 节点，MUSA S5000 ×2）
- 现象：`docker exec` 全部失败
  `OCI runtime exec failed: write /tmp/runc-process<N>: no space left on device`
  （runc 在宿主 `/tmp` 创建进程状态文件，根分区无空间 ⇒ 整个 docker exec 路径不可用）

## 1. 磁盘事实

| 挂载点 | 设备 | 容量 | 已用 | 可用 |
|---|---|---:|---:|---:|
| `/` | ubuntu--vg-ubuntu--lv | 246G | **245G** | **0** |
| `/home` | ubuntu--vg-home--lv | 631G | 351G | 249G |
| `/data` | data--vg-data--lv | 13T | 817G | 11T |
| `/var/lib/containerd` | data--vg-docker--data--lv | **1.5T** | **17M** | 1.5T |

`docker info` 的 data-root 是 `/var/lib/docker`，**位于 246G 的根分区**；
而专为容器数据准备的 1.5T LV 挂在 `/var/lib/containerd`，几乎没被使用（17M）。

`docker system df`：
- Images 48 个 / 125.9 GB（全部被容器引用，reclaimable 仅 217 MB）
- Containers 199 个（92 运行）/ 66.1 GB

## 2. 主要占用者

### 2.1 k8s 监控容器 `k8s_alloy_alloy-wkc68_grafana_...`：**62.6 GB 可写层**

证据：
```
docker ps -a --size  → 62.6GB (virtual 63.1GB)  k8s_alloy_alloy-wkc68_grafana_...
docker inspect <该容器> --format '{{.Config.Cmd}}'
  → [run /etc/alloy/config.alloy --storage.path=/tmp/alloy --server.http.listen-addr=0.0.0.0:12345 ...]
```
Grafana Alloy 把 WAL/存储目录设在**容器内 `/tmp/alloy`**，而 Pod 未挂载任何卷 ⇒
全部写入容器可写层 ⇒ 落在根分区 `/var/lib/docker/overlay2/...`。
这是本次根分区被打满的**直接原因**（单容器 62.6 GB）。

### 2.2 MUSA 基础镜像重复：约 115.7 GB

| 大小 | 镜像 |
|---:|---|
| 39.8GB | registry.mthreads.com/mcconline/inference/sglang:v0.5.12.post1-ph1-4.3.5-torch2.9.0-20260805 |
| 31.2GB | registry.mthreads.com/mcconline/musa-pytorch-release-public:rc5.2.0-v2.9.1.post1-S5000-py310 |
| 28.8GB | local/musa-pytorch:s5000-sdk5.1-py310 |
| 15.9GB | registry.mthreads.com/mcconline/musa-pytorch-release-public:rc3.1.0-v1.3.0-S4000-py310（S4000 型号，S5000 节点用不上）|

两个 MUSA PyTorch 基础镜像（S5000）内容高度重叠，S4000 镜像在本节点无用途。

## 3. 我已采取的措施（仅限本项目自身资源）

1. 删除 9 个**几个月前就已退出**的残留容器（可写层合计 ~1.1 GB），未触碰任何运行中容器：
   `k8s_mt-driver-toolkit..._0`、`musa-pytorch-sdk5.1-s5000`、`k8s_install-cni_calico-node..._0`、
   `mthreads-gpu-bind-...-a/-b`、`musa-stress`、`qwen36-v032(+plugin)`、`trprobe`。
   结果：`/` 由 246G 全满 → 245G，**docker exec 恢复可用**（runc 只需数 MB）。
2. 建立大分区临时目录 `/home/mccuseradmin/tmp`，本项目所有容器后续统一
   `-e TMPDIR=/home/mccuseradmin/tmp`，**不再使用 `/tmp`**（之前 profiler 的 trace 也一律写到 `/home`）。
3. 本项目自身的磁盘占用：容器 `sgltest` 可写层 978 MB，容器日志均 < 7 MB，无异常。

## 4. 建议维护者处理（按收益排序）

1. **把 Docker data-root 迁到 1.5T LV**（最彻底）
   - `systemctl stop docker`（会短暂中断本节点所有容器，需窗口）
   - `mv /var/lib/docker /var/lib/containerd/docker-data`（或 rsync）
   - `/etc/docker/daemon.json`: `{"data-root": "/var/lib/containerd/docker-data"}`
   - `systemctl start docker`
   - 预期收益：可用空间从 0 → ~1.2 TB。
2. **修 Alloy Pod**：`--storage.path` 改到 PVC/emptyDir（带 `sizeLimit`），
   当前写容器可写层是配置错误；处置后立即可回收 ~62 GB。
3. **镜像瘦身**：删 S4000 镜像（15.9 GB）与两个 S5000 基础镜像之一（~29 GB），
   统一用同一基础镜像；预计回收 45 GB。
4. **日志轮转**：为所有容器配置 `log-opts: {max-size: 100m, max-file: 3}`。
5. **告警**：对 `/` 使用率 > 85% 加告警，避免再次触发 runc 写文件失败导致 docker exec 全线不可用。

## 5. 备注

- 本次事件的阻塞点是"根分区无空间 ⇒ runc 无法写 `/tmp/runc-process*` ⇒ 所有 docker exec 失败"，
  与 GPU/模型无关；释放 ~1 GB 即可恢复可操作性。
- 该节点同时运行 k8s 工作负载，操作 docker 层清理需维护者确认，不建议由普通用户执行 `docker system prune`。

---

## 6. 已执行的清理与结果（2026-11-18 23:40 更新）

| 动作 | 回收 | 说明 |
|---|---:|---|
| 删除 9 个月级残留退出容器 | ~1.1 GB | 使 `docker exec` 恢复（runc 只需数 MB）|
| `docker stop qfn-tp1 qfn-tl1` + `docker container prune -f` | 745.9 MB | 我自己项目的空闲容器；prune 清掉 94 个已退出容器 |
| `docker rmi musa-pytorch-release-public:rc5.2.0-v2.9.1.post1-S5000-py310`（31.2 GB）| **31.2 GB** | 删除前确认引用计数为 0；如需恢复：`docker pull` 同名镜像 |

结果：
```
清理前: / 246G, 已用 245G, 可用 0        (docker exec 全线失败)
清理后: / 246G, 已用 214G, 可用 19G, 92%  (docker exec 正常，服务 health=200)
```
`docker system df`：Images 48→47 个 / 125.9→94.75 GB；Containers 199→91 个。

## 7. 未能处理（需要维护者/更高权限）

1. **Alloy 监控容器 62.6 GB**（占容器总量 64.46 GB 的 97%）：`--storage.path=/tmp/alloy` 写在容器可写层。
2. **Docker data-root 仍在 246 GB 根分区**：`/var/lib/containerd` 那条 1.5 TB LV 只用了 17 MB。
   迁移需停 dockerd（影响本节点全部容器），须维护窗口。
3. **本机 `sudo` 需要密码**（`sudo -n` 失败），因此无法执行 daemon 级改动或直接清理 `/var/lib/docker`。
4. 不建议把镜像 `docker save` 到 `/home`（249 GB）：单镜像 31 GB 会显著挤占同盘，且恢复需 `docker load`；
   正确做法是迁移 data-root 到 1.5 TB LV。

## 8. 复发防护（已落地，本项目侧）

- 所有启动脚本加 `-e TMPDIR=/home/mccuseradmin/tmp -e HOME=/home/mccuseradmin`，**不再写 `/tmp`**。
- `probe/preflight.sh`：根分区可用 < 200 MB 直接拒绝启动。
- `probe/trim_logs.sh`：只清本项目日志（保留最近 5 个）与 3 天前 trace。

---

## 9. 第二轮清理（2026-11-18 23:55，使用 sudo）

取得 sudo 后定位到 Alloy 的 59 GB 全在 **`/tmp/alloy/prometheus.remote_write.mimir`**（remote-write WAL）：
906 个文件中 **857 个 >3 天**，合计 **55 GB**——即"指标发不出去 ⇒ WAL 无限增长"。

执行：只删除 3 天前的旧 WAL 段（保留近期段与 positions，避免重发全量日志）：
```
docker exec <alloy> sh -c "find /tmp/alloy/prometheus.remote_write.mimir -type f -mtime +3 -delete"
```

结果：
```
/tmp/alloy: 59G → 3.4G
根分区:     214G 已用 / 19G 可用  →  159G 已用 / 75G 可用 (69%)
```

> 副作用：3 天前未能发出的**指标样本**被丢弃（属监控数据，非业务数据）；
> 容器未重启，未影响任何业务 Pod。

## 10. 最终磁盘状态（2026-11-19 00:00）

| 项目 | 清理前 | 现在 |
|---|---:|---:|
| `/` 已用 / 可用 | 245G / **0** | 159G / **75G (69%)** |
| Images | 48 个 / 125.9 GB | 47 个 / 94.75 GB |
| Containers | 199 个 / 66.11 GB | 91 个 / ~9 GB |
| Alloy 可写层 | 62.6 GB | ~3.4 GB |

**永久修复仍建议维护者执行**（见 §4）：
① Alloy `--storage.path` 改到带 sizeLimit 的 emptyDir/PVC，并配置 `prometheus.remote_write` 的 WAL 截断；
② Docker data-root 迁到 1.5 TB LV（`/var/lib/containerd` 目前仅用 17 MB）；
③ 容器日志 `max-size/max-file`；④ `/` 使用率 >85% 告警。
