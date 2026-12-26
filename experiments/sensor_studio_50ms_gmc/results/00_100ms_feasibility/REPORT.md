# Sensor Studio master 全局运动补偿实验

> 本文件是 100 ms 可行性阶段的历史记录，只用于说明方法来源；最终方案固定采用
> 50 ms，不采用 100 ms。仓库只保留本报告和抽帧图，历史 MP4 与 HDF5 未提交。

## 结论

在保留长窗口事件密度、不做时间抽稀或极性删减的前提下，全局运动补偿能够明显改善事件成像：

- 100 ms 窗口过滤后共保留 4,791,713 条事件，补偿后有 4,754,894 条仍位于传感器视场内，保留率 99.23%；其余 0.77% 仅因几何运动出画而被丢弃。
- 事件域重聚焦指标：93 帧中位对比度提升 1.318×，中位梯度能量提升 2.047×，95 分位分别达到 1.587× 和 2.935×。
- 最终由 SD 卡 `events_to_video_openeb.py` 编码后的 RGB 视频验证：非白/着色像素数减少 12.27%，单位着色像素承载的事件数增加 14.38%，整帧梯度能量增加 15.67%，拉普拉斯能量中位提升 20.15%。这说明相同事件量被集中到了更少的真实边缘像素上。
- 93 个有事件帧中，86 帧使用全局仿射轨迹，5 帧降级为全局平移，2 帧保持恒等；没有使用 CIS、IMU 或外部光流。

因此本素材上达到了“长窗口保持密度，同时把跨时间事件重新压回同一批边缘”的核心诉求。最快运动和强透视变化处仍有少量残差，原因是单帧只允许一个空间上全局的仿射模型，不能表示独立运动层或明显非仿射透视变化。

## 输入与预处理

- 输入：`/media/astri/SD-FAT32/2026-12-27_01-15-14/dvs/master.raw`
- 格式：EVT21，320×320，7,793,740 条事件，时间范围 0.000048–9.290047 s。
- 为规避本机 OpenEB Python RAW 读取器段错误，先用 OpenEB 的 `metavision_file_to_dat` 无损解码为 DAT，再读取 DAT。
- hot mask：`sensor_studio_v3_trailtest/hot_pixel_masks/master_2629600159_dark_mask.npz` 中的 `mask_20hz`，共 1,087 个像素。
- 3×3 规则与 Sensor Studio 预览一致：每个 20 ms 预览子窗内，先排除 hot mask，再只保留具有至少一个 8 邻域活跃像素的位置；该位置上的全部原始事件均保留。
- 100 ms 输出帧由 5 个 20 ms 子窗分别执行预览过滤后合并。过滤净保留 4,791,713 条事件，占原始事件 61.48%。其中 hot mask 像素本身直接匹配 1,701,892 条原事件；其余减少来自 3×3 孤立像素规则。

## 全局运动补偿

每个 100 ms 窗口独立处理：

1. 用 ON/OFF 极性构造带符号事件图；
2. 通过粗到细的全局平移网格获得稳定初始化；
3. 以对比度最大化为目标，用 Powell 优化一个全图仿射运动轨迹；
4. 仿射矩阵的四个空间系数和两个平移系数均允许随时间线性、二次变化，以覆盖窗口内的加速和转向；
5. 将每个事件从其原始时间位置映射到窗口中点；
6. 只保留仍位于 320×320 视场内的补偿事件，原始极性和时间戳不变；
7. 若全局仿射轨迹没有显著优于平移，则退化为平移；弱运动窗口保持恒等。

估计目标使用高斯平滑后的带符号重聚焦事件图方差。参数带幅度和退化保护，并惩罚高阶项以降低逐帧过拟合。空间上每帧仍只有一个全局仿射模型。

## 定量结果

### 事件域

| 指标 | 数值 |
|---|---:|
| 有事件帧数 | 93 |
| 过滤后事件总数 | 4,791,713 |
| 补偿后视场内事件总数 | 4,754,894 |
| 视场内保留率 | 99.23% |
| 对比度提升中位数 | 1.318× |
| 对比度提升 95 分位 | 1.587× |
| 梯度能量提升中位数 | 2.047× |
| 梯度能量提升 95 分位 | 2.935× |
| 最大几何位移 | 30.83 px |

### 最终编码视频

| 指标 | 原始过滤累积 | 全局补偿 | 补偿/原始 |
|---|---:|---:|---:|
| 平均着色像素 | 47,590.8 | 40,945.1 | 0.8603× |
| 每着色像素平均事件数 | 1.0276 | 1.1856 | 1.1538× |
| 平均梯度能量 | 11,488.3 | 13,496.8 | 1.1747× |
| 平均拉普拉斯能量 | 217,436 | 265,465 | 1.2209× |

着色像素和事件密度的逐帧比均值分别为 0.8773× 和 1.1438×；表中保留按全序列均值计算的比值。梯度与拉普拉斯的结论采用更保守的逐帧中位数，分别为 1.1567× 和 1.2015×。详细值见 `video_validation.json`。

## 输出文件

- `compare_raw_vs_gmc_100ms.mp4`：左原始过滤累积、右全局补偿，640×320、10 fps、93 帧、9.30 s。
- `master_filtered_100ms_gmc.mp4`：主检查视频，320×320、10 fps、93 帧、9.30 s。
- `master_filtered_100ms_raw.mp4`：同密度、同窗口长度的过滤后原始累积基线。
- `master_filtered_100ms_gmc.h5`：补偿事件流，OpenEB `/CD/events` 布局，`geometry=320x320`，4,754,894 条事件。
- `master_filtered_100ms_raw.h5`：过滤后的原始事件流，4,791,713 条事件。
- `compare_contact_sheet.png`：并排视频抽帧总览。
- `motion_metrics.csv`：逐帧事件数、模型、对比度/梯度增益、出画比例和 12 个仿射轨迹参数。
- `summary.json`：运行参数和全序列汇总。
- `video_validation.json`：最终编码视频的独立图像指标。

## 复现命令

```bash
cd /home/astri/gmc_2026-12-27_01-15-14

/home/astri/myenv/bin/python run_global_compensation.py \
  --dat data/master_cd.dat \
  --hot-mask /home/astri/sensor_studio_v3_trailtest/hot_pixel_masks/master_2629600159_dark_mask.npz \
  --output-dir outputs/final_100ms \
  --window-ms 100 --preview-ms 20 \
  --search-radius 64 --coarse-step 8 --max-fev 1200

/home/astri/myenv/bin/python \
  /media/astri/SD-FAT32/dsec_tools/events_to_video_openeb.py \
  outputs/final_100ms/master_filtered_100ms_raw.h5 \
  outputs/final_100ms/master_filtered_100ms_raw.mp4 \
  -dt_ms 100 --fps 10 --crf 18 --overwrite

/home/astri/myenv/bin/python \
  /media/astri/SD-FAT32/dsec_tools/events_to_video_openeb.py \
  outputs/final_100ms/master_filtered_100ms_gmc.h5 \
  outputs/final_100ms/master_filtered_100ms_gmc.mp4 \
  -dt_ms 100 --fps 10 --crf 18 --overwrite
```
